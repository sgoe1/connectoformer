#!/usr/bin/env python3
"""Train the Morphology Encoder for connectivity prediction.

Smoke test (synthetic data, CPU, ~1 min):
  python scripts/train_morpho_encoder.py \
      --config configs/smoke_config.py \
      --output_dir /tmp/morpho_smoke

FlyWire (real data):
  python scripts/train_morpho_encoder.py \
      --config configs/base_config.py \
      --output_dir results/morpho_encoder
"""

import argparse
import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Ensure project root is on sys.path.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from connectoformer.config import MorphoEncoderConfig
from connectoformer.model import MorphologyTransformer
from connectoformer.trainer import MorphoEncoderTrainer
from connectoformer.data_loading import (
    build_config, prepare_experiment, save_resolved_run_configs,
)


def parse_set_overrides(set_args: list) -> dict:
    """Parse --set KEY=VALUE arguments into a dict."""
    overrides = {}
    for item in set_args:
        if "=" not in item:
            raise ValueError(f"--set argument must be KEY=VALUE, got: {item!r}")
        key, value = item.split("=", 1)
        overrides[key.strip()] = value.strip()
    return overrides


def load_sweep_arm(sweep_config_path: str, arm_index: int) -> tuple:
    """Load a sweep config file and return (sweep_name, arm_name, overrides_dict).

    Args:
        sweep_config_path: path to a Python file defining SWEEP list.
        arm_index: 0-based index into the SWEEP list.

    Returns:
        (sweep_name, arm_name, overrides_dict).
    """
    spec = importlib.util.spec_from_file_location("sweep_config", sweep_config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sweep = getattr(mod, "SWEEP", None)
    if sweep is None:
        raise ValueError(f"Sweep config {sweep_config_path} has no SWEEP list")
    if arm_index < 0 or arm_index >= len(sweep):
        raise ValueError(
            f"Arm index {arm_index} out of range [0, {len(sweep) - 1}]"
        )

    sweep_name = getattr(mod, "SWEEP_NAME", "sweep")
    arm = sweep[arm_index]
    return sweep_name, arm["name"], dict(arm.get("overrides", arm.get("args", {})))


def _init_baseline_wandb(cfg):
    """Start a W&B run for a baseline, or return None if W&B is off/unavailable."""
    if not cfg.wandb_project:
        return None
    try:
        import wandb
        return wandb.init(
            project=cfg.wandb_project,
            entity=cfg.wandb_entity or None,
            name=cfg.wandb_run_name or f"baseline_{cfg.baseline_mode}",
            group=cfg.wandb_group or None,
            config={k: v for k, v in cfg.__dict__.items()
                    if not k.startswith("_")},
        )
    except Exception as exc:  # wandb missing, offline, or not logged in
        print(f"  W&B disabled for this run ({exc.__class__.__name__}: {exc})")
        return None


def apply_overrides(cfg: MorphoEncoderConfig, overrides: dict, file_vals: dict):
    """Apply overrides dict to cfg and file_vals."""
    # Data-source keys live in file_vals, not in the config dataclass.
    # Values from --set arrive as strings and must be coerced like fields.
    _SPECIAL_KEYS = {"USE_REAL_DATA": bool, "N_NEURONS": int, "N_NEUROBLASTS": int}

    for key in list(overrides):
        upper = key.upper()
        if upper in _SPECIAL_KEYS:
            value = overrides.pop(key)
            if isinstance(value, str):
                if _SPECIAL_KEYS[upper] is bool:
                    value = value.strip().lower() in ("true", "1", "yes")
                else:
                    value = int(value)
            file_vals[upper] = value

    field_types = {
        name: f.type for name, f in MorphoEncoderConfig.__dataclass_fields__.items()
    }

    for key, value in overrides.items():
        field_name = key.lower() if key.lower() in field_types else key
        if field_name not in field_types:
            raise ValueError(f"Unknown config field: {key!r}")
        expected_type = field_types[field_name]
        if isinstance(value, str):
            if expected_type is bool:
                value = value.lower() in ("true", "1", "yes")
            elif expected_type is int:
                value = int(value)
            elif expected_type is float:
                value = float(value)
        setattr(cfg, field_name, value)

    # Re-trigger __post_init__ to recompute derived fields (e.g. conditioning_dim).
    cfg.__post_init__()


def embeddings_for_umap(encoded) -> np.ndarray:
    """(M, D) numpy embeddings from ``MorphoEncoderTrainer._encode_all()``.

    ``_encode_all`` returns a tensor for pooled models, ``(conn_repr, hidden,
    mask)`` for hybrid cross-attention models (the pooled connectivity
    representation is used) and ``(hidden, mask)`` for cross-attention-only
    models (masked mean over tokens). Multi-slot representations are
    flattened.
    """
    if isinstance(encoded, tuple) and len(encoded) == 3:
        emb = encoded[0]
    elif isinstance(encoded, tuple):
        hidden, mask = encoded
        w = mask.unsqueeze(-1).float()
        emb = (hidden.float() * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
    else:
        emb = encoded
    return emb.reshape(emb.shape[0], -1).float().cpu().numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Shared stratified metric keys for baseline wandb logging.
# Must match the keys returned by evaluate_all_stratified() and the
# Transformer trainer's _NP_SUMMARY_KEYS to ensure consistent logging.
_BASELINE_STRAT_KEYS = {
    # Distance-stratified.
    "dist_q1_auroc", "dist_q2_auroc", "dist_q3_auroc", "dist_q4_auroc",
    "dist_q1_ap", "dist_q2_ap", "dist_q3_ap", "dist_q4_ap",
    # Cross-NB.
    "cross_nb_auroc", "cross_nb_ap",
    # Hard negatives.
    "hard_neg_auroc", "hard_neg_ap",
    "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
    "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
    "skeleton_hard_neg_auroc", "skeleton_hard_neg_ap",
    # Synapse count.
    "syn_count_spearman",
    "syn_bin_1_1_auroc", "syn_bin_2_4_auroc", "syn_bin_5_9_auroc",
    "syn_bin_10_19_auroc", "syn_bin_20_inf_auroc",
    # Retrieval.
    "retrieval_p@10_syn1", "retrieval_p@10_syn5", "retrieval_p@10_syn10",
    "retrieval_p@50_syn1", "retrieval_p@50_syn5", "retrieval_p@50_syn10",
    # Calibration.
    "brier_score", "ece",
    # Synapse count regression.
    "syn_count_r2",
    # Connectivity type.
    "reciprocal_auroc",
    # Other.
    "weak_conn_auroc", "directed_auroc", "auroc", "ap",
}


def _log_baseline_stratified(results: dict, log_dict: dict) -> None:
    """Add stratified eval metrics from results dict to wandb log_dict."""
    for k, v in results.items():
        if k.startswith("test_") and k[5:] in _BASELINE_STRAT_KEYS:
            log_dict[f"eval/stratified/{k[5:]}"] = v
    # Compute np_mean_auroc from neuropil keys if available.
    np_aurocs = [v for k, v in results.items()
                 if k.startswith("test_np_") and k.endswith("_auroc")
                 and isinstance(v, (int, float)) and v > 0]
    if np_aurocs:
        import numpy as np
        log_dict["eval/stratified/np_mean_auroc"] = float(np.mean(np_aurocs))


def main():
    parser = argparse.ArgumentParser(description="Train Morphology Encoder")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to base config file")
    parser.add_argument("--sweep_config", type=str, default=None,
                        help="Path to sweep config file")
    parser.add_argument("--arm", type=int, default=None,
                        help="Sweep arm index (0-based)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override config fields (e.g. --set lr=1e-3 epochs=500)")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest.pt in output_dir if it exists")

    args = parser.parse_args()

    # Validate sweep args.
    if (args.sweep_config is None) != (args.arm is None):
        parser.error("--sweep_config and --arm must be used together")

    cfg, file_vals = build_config(args.config)

    # Apply sweep arm overrides (layer 2).
    arm_name = None
    if args.sweep_config is not None:
        sweep_name, arm_name, arm_overrides = load_sweep_arm(args.sweep_config, args.arm)
        apply_overrides(cfg, arm_overrides, file_vals)
        cfg.wandb_group = sweep_name
        cfg.wandb_run_name = arm_name
        print(f"Sweep arm {args.arm}: {arm_name} (group={cfg.wandb_group})")

    # Apply CLI --set overrides (layer 1, highest precedence).
    if args.set:
        cli_overrides = parse_set_overrides(args.set)
        apply_overrides(cfg, cli_overrides, file_vals)

    # Output directory.
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{arm_name}" if arm_name else "_morpho_encoder"
        output_dir = str(Path(f"results/{timestamp}{suffix}"))
    else:
        output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    save_resolved_run_configs(
        output_dir=output_dir,
        cfg=cfg,
        file_vals=file_vals,
        metadata={
            "base_config_path": args.config,
            "sweep_config_path": args.sweep_config,
            "arm_index": args.arm,
            "arm_name": arm_name,
            "resume_requested": bool(args.resume),
        },
    )

    # Seed.
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    # Device.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # --- Data (model-agnostic: same pipeline for baselines and Transformer) ---
    use_real_data = file_vals.get("USE_REAL_DATA", False)
    data = prepare_experiment(
        cfg, file_vals, output_dir=output_dir,
    )
    dataset = data["dataset"]
    conn_target = data["conn_target"]
    cfg.n_neuroblasts = data["n_neuroblasts"]

    # --- Baseline early-exit ---
    if cfg.baseline_mode:
        from connectoformer.baselines import (
            evaluate_hemilineage_baseline,
            evaluate_soma_proximity_baseline,
            evaluate_arbor_overlap_baseline,
            load_or_build_arbor_overlap_csr,
            make_arbor_overlap_scorer,
            train_mlp_baseline,
        )

        os.makedirs(output_dir, exist_ok=True)

        _MLP_MODES = ("mlp_hemi", "mlp_soma", "mlp_global", "mlp_morpho", "mlp_morpho_global",
                      "mlp_morpho_nospatial", "mlp_token_stats", "mlp_token_stats_no_cond",
                      "mlp_token_stats_soma", "mlp_token_stats_morpho")

        # Load weak connections for stratified eval (shared by all baselines).
        weak_pairs = None
        if use_real_data:
            try:
                from connectoformer.loaders import load_weak_connections
                rid_set = set(conn_target.neuron_ids)
                weak_rids = load_weak_connections(neuron_ids=rid_set)
                rid_to_idx = {rid: i for i, rid in enumerate(conn_target.neuron_ids)}
                pos_set = conn_target._pos_set
                weak_idx_pairs = []
                for pre_rid, post_rid in weak_rids:
                    i, j = rid_to_idx.get(pre_rid), rid_to_idx.get(post_rid)
                    if i is not None and j is not None and i != j:
                        pair = (min(i, j), max(i, j))
                        if pair not in pos_set:
                            weak_idx_pairs.append(pair)
                if weak_idx_pairs:
                    weak_pairs = weak_idx_pairs
                    print(f"  Weak connections for baseline eval: {len(weak_idx_pairs):,} pairs")
            except Exception as e:
                print(f"  NOTE: Weak connections not loaded ({e})")

        # Pre-compute numpy arrays for stratified eval.
        soma_np = dataset.soma_positions.cpu().numpy()
        nb_np = dataset.neuroblast_ids.cpu().numpy()
        arbor_overlap_scorer_fn = None

        if use_real_data:
            from connectoformer.paths import FLYWIRE_DATA_DIR
            swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
            cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
            R = cfg.arbor_overlap_resolution
            overlap_cache_path = (
                os.path.join(cache_dir, f"arbor_overlap_R{R}.pt")
                if cache_dir else None
            )
            overlap_csr = load_or_build_arbor_overlap_csr(
                neuron_ids=data.get("neuron_ids", []),
                swc_dir=swc_dir,
                soma_positions_raw=data.get("soma_positions_raw", dataset.soma_positions),
                grid_resolution=R,
                cache_path=overlap_cache_path,
                n_workers=4,
            )
            arbor_overlap_scorer_fn = make_arbor_overlap_scorer(overlap_csr)

        # Morpho features already loaded by prepare_experiment() if needed.

        if cfg.baseline_mode == "hemilineage":
            results = evaluate_hemilineage_baseline(
                conn_target=conn_target,
                neuroblast_ids=dataset.neuroblast_ids,
                n_pos=cfg.eval_n_pos,
                n_neg=cfg.eval_n_neg,
                device=device,
                soma_positions=soma_np,
                weak_pairs=weak_pairs,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                random_seed=cfg.random_seed,
            )
        elif cfg.baseline_mode == "soma_proximity":
            results = evaluate_soma_proximity_baseline(
                conn_target=conn_target,
                soma_positions=dataset.soma_positions,
                n_pos=cfg.eval_n_pos,
                n_neg=cfg.eval_n_neg,
                device=device,
                neuroblast_ids=nb_np,
                weak_pairs=weak_pairs,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                random_seed=cfg.random_seed,
            )
        elif cfg.baseline_mode == "arbor_overlap":
            if use_real_data:
                swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
                cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
            else:
                swc_dir = cfg.swc_dir or ""
                cache_dir = output_dir
            results = evaluate_arbor_overlap_baseline(
                conn_target=conn_target,
                neuron_ids=data.get("neuron_ids", []),
                swc_dir=swc_dir,
                soma_positions_raw=data.get("soma_positions_raw", dataset.soma_positions),
                grid_resolution=R,
                cache_path=os.path.join(cache_dir, f"arbor_overlap_R{R}.pt") if cache_dir else None,
                n_pos=cfg.eval_n_pos,
                n_neg=cfg.eval_n_neg,
                device=device,
                neuroblast_ids=nb_np,
                weak_pairs=weak_pairs,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                random_seed=cfg.random_seed,
            )
        elif cfg.baseline_mode in _MLP_MODES:
            # Initialize wandb early so MLP training can log per-epoch.
            wandb_run = _init_baseline_wandb(cfg)

            results = train_mlp_baseline(
                dataset=dataset,
                conn_target=conn_target,
                mode=cfg.baseline_mode,
                device=device,
                n_pos=cfg.n_pos_pairs,
                n_neg=cfg.n_neg_pairs,
                eval_n_pos=cfg.eval_n_pos,
                eval_n_neg=cfg.eval_n_neg,
                embedding_dim=cfg.embedding_dim,
                scorer_hidden_dim=cfg.scorer_hidden_dim,
                epochs=cfg.epochs,
                eval_every=cfg.eval_every,
                log_every=cfg.log_every,
                soma_positions=soma_np,
                neuroblast_ids=nb_np,
                weak_pairs=weak_pairs,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                random_seed=cfg.random_seed,
                neuron_subset_size=cfg.conn_subset_size,
                varlen_max_k=cfg.varlen_max_k,
                checkpoint_path=os.path.join(output_dir, "best.pt"),
                cfg=cfg,
            )

            if wandb_run is not None:
                log_dict = {
                    "epoch": results["epochs_trained"],
                    "eval/train_auroc": results["train_auroc"],
                    "eval/test_auroc": results["test_auroc"],
                    "eval/test_ap": results.get("test_ap", 0),
                    "eval/best_test_auroc": results["best_test_auroc"],
                    "eval/best_metric": results.get("best_metric",
                                                     results["best_test_auroc"]),
                    "eval/best_metric_source": results.get("best_metric_source",
                                                            "test_auroc"),
                    "eval/epoch_at_best": results.get("epoch_at_best",
                                                       results["epochs_trained"]),
                    "n_params": results["n_params"],
                }
                if results.get("best_val_auroc", 0.0) > 0:
                    log_dict["eval/val_auroc"] = results["best_val_auroc"]
                    log_dict["eval/val_ap"] = results.get("best_val_ap", 0.0)
                _log_baseline_stratified(results, log_dict)
                wandb_run.log(log_dict)
                wandb_run.finish()
        else:
            raise ValueError(f"Unknown baseline_mode: {cfg.baseline_mode!r}")

        print(f"\nBaseline: {cfg.baseline_mode}")
        print(f"  Train AUROC: {results['train_auroc']:.4f}")
        print(f"  Test  AUROC: {results['test_auroc']:.4f}")
        if "best_test_auroc" in results:
            print(f"  Best test:   {results['best_test_auroc']:.4f}")
            print(f"  Params:      {results['n_params']:,}")

        # Print stratified metrics if present.
        _STRAT_DISPLAY = [
            ("test_dist_q1_auroc", "dist_q1"), ("test_dist_q2_auroc", "dist_q2"),
            ("test_dist_q3_auroc", "dist_q3"), ("test_dist_q4_auroc", "dist_q4"),
            ("test_cross_nb_auroc", "cross_nb"), ("test_hard_neg_auroc", "hard_neg"),
            ("test_overlap_hard_neg_auroc", "ovlp_hard"),
            ("test_syn_count_spearman", "syn_rho"), ("test_weak_conn_auroc", "weak_conn"),
            ("test_directed_auroc", "directed"),
        ]
        strat_parts = []
        for key, label in _STRAT_DISPLAY:
            if key in results:
                strat_parts.append(f"{label}={results[key]:.3f}")
        if strat_parts:
            print(f"  STRAT: {' '.join(strat_parts)}")

        # Log rule-based baselines to wandb (MLP already logged above).
        wandb_run = (_init_baseline_wandb(cfg)
                     if cfg.baseline_mode not in _MLP_MODES else None)
        if wandb_run is not None:
            log_dict = {
                "epoch": 0,
                "eval/train_auroc": results["train_auroc"],
                "eval/test_auroc": results["test_auroc"],
                "eval/test_ap": results.get("test_ap", 0),
            }
            _log_baseline_stratified(results, log_dict)
            wandb_run.log(log_dict)
            wandb_run.finish()

        return

    # Morpho features already loaded by prepare_experiment() if needed.

    # --- Model ---
    model = MorphologyTransformer(cfg)
    n_params = model.param_count()
    print(f"Model parameters: {n_params:,}")

    latest_path = os.path.join(output_dir, "latest.pt")
    resume_ckpt_exists = args.resume and os.path.exists(latest_path)
    if args.resume and not resume_ckpt_exists:
        print(f"  No latest.pt found in {output_dir}, starting from scratch")

    # --- Train ---
    trainer = MorphoEncoderTrainer(
        model=model,
        cfg=cfg,
        dataset=dataset,
        conn_target=conn_target,
        device=device,
        output_dir=output_dir,
        soma_positions_raw=data.get("soma_positions_raw"),
        allow_wandb_resume=resume_ckpt_exists,
        run_file_config=file_vals,
    )

    # Resume from checkpoint if requested.
    start_epoch = 0
    if resume_ckpt_exists:
        start_epoch = trainer.resume_from_checkpoint(latest_path)

    final_metrics = trainer.train(start_epoch=start_epoch)

    # Free training state to reclaim GPU memory before visualization.
    del trainer.optimizer, trainer.scheduler, trainer.scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Visualize ---
    # Each figure is optional; one failing must not prevent the others.
    print("\nGenerating visualizations...")
    from connectoformer.visualization import (
        plot_connectivity_diagnostics,
        plot_eval_summary,
        plot_embedding_umap,
    )

    def _try_plot(name, fn):
        try:
            fn()
        except Exception as e:
            print(f"\nWARNING: {name} visualization failed: {e}")
            print("Training results and checkpoints are saved — "
                  "visualizations can be regenerated.")

    _try_plot("connectivity diagnostics", lambda: plot_connectivity_diagnostics(
        model, dataset, conn_target, device, save_dir=output_dir))

    # Eval summary figure (neuropil bar chart, stratified metrics, metadata).
    strat = getattr(trainer, '_last_strat_metrics', {})
    meta = getattr(trainer, '_last_meta_metrics', {})
    if strat or meta:
        _try_plot("eval summary", lambda: plot_eval_summary(
            strat, meta, save_path=os.path.join(output_dir, "eval_summary.png")))

    # UMAP embedding visualization colored by cell type.
    def _plot_umap():
        trainer._load_metadata_for_eval()
        cell_type_ids = getattr(trainer, '_cell_type_ids', None)
        if cell_type_ids is None:
            return
        plot_embedding_umap(
            embeddings_for_umap(trainer._encode_all()), cell_type_ids,
            save_path=os.path.join(output_dir, "embedding_umap.png"),
            type_names=getattr(trainer, '_cell_type_names', None),
        )

    _try_plot("embedding UMAP", _plot_umap)

    print(f"\nFinal metrics: {final_metrics}")
    print(f"All outputs saved to: {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Mark wandb run as failed so the UI shows it immediately.
        try:
            import wandb
            if wandb.run is not None:
                wandb.finish(exit_code=1)
        except Exception:
            pass
        raise
