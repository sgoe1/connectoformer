#!/usr/bin/env python3
"""Evaluate model robustness to morphological perturbations.

Trains or loads a model on clean data, then evaluates at multiple
perturbation levels to measure AUROC degradation. Tests whether
learned representations are robust to reconstruction noise.

Perturbation types:
  - token_dropout: randomly mask X% of tokens at eval time
  - branch_prune: remove X% of the tree via iterative leaf pruning
  - gap_error: sever one continuation, creating an orphaned subtree
  - position_jitter: add Gaussian noise to segment positions (dims 15-17)

Works for both Transformer (from checkpoint) and MLP baselines.

Usage:
    # Transformer:
    python eval/eval_robustness.py --checkpoint results/.../best.pt \
        --perturbation token_dropout --levels 0.0 0.1 0.2 0.3

    # MLP baseline:
    python eval/eval_robustness.py --config configs/base_config.py \
        --baseline mlp_token_stats_no_cond \
        --perturbation token_dropout --levels 0.0 0.1 0.2 0.3

    # Compare all on same perturbation:
    python eval/eval_robustness.py \
        --checkpoint results/.../best.pt \
        --baselines mlp_token_stats_no_cond mlp_morpho \
        --perturbation token_dropout --levels 0.0 0.1 0.2 0.3
"""

import argparse
import copy
import os
import sys
import time
from typing import Optional

import numpy as np
import torch

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from connectoformer.robustness import (
    apply_cached_varlen_perturbation,
    apply_varlen_keep_mask,
    get_branch_prune_cache_path,
    get_gap_error_cache_path,
    create_gap_error_varlen_tokens,
    prune_varlen_branch_tokens,
)
from connectoformer.paths import FLYWIRE_DATA_DIR


# ---------------------------------------------------------------------------
# Perturbation functions
# ---------------------------------------------------------------------------

def _apply_varlen_keep_mask(dataset, i: int, keep_mask: torch.Tensor):
    """Remove tokens from neuron i by keep_mask, repairing tree metadata."""
    (
        new_feats,
        new_depths,
        new_child,
        new_parent,
        new_token_type,
        new_summary_anchor,
        new_summary_level,
    ) = apply_varlen_keep_mask(
        dataset._varlen_node_features[i],
        keep_mask,
        path_depths=dataset._varlen_path_depths[i]
        if dataset._varlen_path_depths is not None else None,
        path_child_indices=dataset._varlen_path_child_indices[i]
        if dataset._varlen_path_child_indices is not None else None,
        parent_token_idx=dataset._varlen_parent_token_idx[i]
        if dataset._varlen_parent_token_idx is not None else None,
        token_type=dataset._varlen_token_type[i]
        if dataset._varlen_token_type is not None else None,
        summary_anchor_segment_idx=dataset._varlen_summary_anchor_segment_idx[i]
        if dataset._varlen_summary_anchor_segment_idx is not None else None,
        summary_level=dataset._varlen_summary_level[i]
        if dataset._varlen_summary_level is not None else None,
    )
    dataset._varlen_node_features[i] = new_feats
    if dataset._varlen_path_depths is not None:
        dataset._varlen_path_depths[i] = new_depths
    if dataset._varlen_path_child_indices is not None:
        dataset._varlen_path_child_indices[i] = new_child
    if dataset._varlen_parent_token_idx is not None:
        dataset._varlen_parent_token_idx[i] = new_parent
    if dataset._varlen_token_type is not None:
        dataset._varlen_token_type[i] = new_token_type
    if dataset._varlen_summary_anchor_segment_idx is not None:
        dataset._varlen_summary_anchor_segment_idx[i] = new_summary_anchor
    if dataset._varlen_summary_level is not None:
        dataset._varlen_summary_level[i] = new_summary_level
    dataset.seq_lengths[i] = len(new_feats)


def perturb_token_dropout(dataset, frac: float, seed: int = 42):
    """Randomly mask out `frac` of each neuron's tokens.

    For varlen: removes tokens and repairs tree metadata.
    For fixed-K: zeros out features and sets mask to False.
    """
    rng = np.random.RandomState(seed)

    if dataset.is_varlen and hasattr(dataset, '_varlen_node_features'):
        for i in range(len(dataset._varlen_node_features)):
            feats = dataset._varlen_node_features[i]
            n = feats.shape[0]
            n_drop = int(n * frac)
            if n_drop > 0 and n > 1:
                drop_idx = rng.choice(n, size=n_drop, replace=False)
                keep_mask = torch.ones(n, dtype=torch.bool)
                keep_mask[drop_idx] = False
                _apply_varlen_keep_mask(dataset, i, keep_mask)
    else:
        M, K, _ = dataset.node_features.shape
        for i in range(M):
            valid = dataset.node_mask[i].sum().item()
            n_drop = int(valid * frac)
            if n_drop > 0 and valid > 1:
                valid_idx = dataset.node_mask[i].nonzero(as_tuple=True)[0]
                drop_idx = valid_idx[rng.choice(len(valid_idx), size=n_drop, replace=False)]
                dataset.node_features[i, drop_idx] = 0.0
                dataset.node_mask[i, drop_idx] = False


def perturb_position_jitter(dataset, std: float, seed: int = 42):
    """Add Gaussian noise to segment positions (dims 15-17).

    std is in normalized coordinate units (extent-normalized, so 0.1 = 10%
    of the neuron's spatial extent).
    """
    rng = np.random.RandomState(seed)

    if dataset.is_varlen and hasattr(dataset, '_varlen_node_features'):
        for i in range(len(dataset._varlen_node_features)):
            feats = dataset._varlen_node_features[i]
            if feats.shape[-1] >= 18:
                noise = torch.from_numpy(
                    rng.randn(feats.shape[0], 3).astype(np.float32)) * std
                feats = feats.clone()
                feats[:, 15:18] += noise
                dataset._varlen_node_features[i] = feats
    else:
        if dataset.node_features.shape[-1] >= 18:
            M, K, _ = dataset.node_features.shape
            noise = torch.from_numpy(
                rng.randn(M, K, 3).astype(np.float32)) * std
            dataset.node_features[:, :, 15:18] += noise


def perturb_branch_prune(dataset, frac: float, seed: int = 42):
    """Iteratively prune leaf tokens until the target removal fraction is reached."""
    rng = np.random.RandomState(seed)

    if dataset.is_varlen and hasattr(dataset, '_varlen_node_features'):
        for i in range(len(dataset._varlen_node_features)):
            feats = dataset._varlen_node_features[i]
            (
                new_feats,
                new_depths,
                new_child,
                new_parent,
                new_token_type,
                new_summary_anchor,
                new_summary_level,
            ) = prune_varlen_branch_tokens(
                feats,
                frac=frac,
                rng=rng,
                path_depths=dataset._varlen_path_depths[i]
                if dataset._varlen_path_depths is not None else None,
                path_child_indices=dataset._varlen_path_child_indices[i]
                if dataset._varlen_path_child_indices is not None else None,
                parent_token_idx=dataset._varlen_parent_token_idx[i]
                if dataset._varlen_parent_token_idx is not None else None,
                token_type=dataset._varlen_token_type[i]
                if dataset._varlen_token_type is not None else None,
                summary_anchor_segment_idx=dataset._varlen_summary_anchor_segment_idx[i]
                if dataset._varlen_summary_anchor_segment_idx is not None else None,
                summary_level=dataset._varlen_summary_level[i]
                if dataset._varlen_summary_level is not None else None,
            )
            dataset._varlen_node_features[i] = new_feats
            if dataset._varlen_path_depths is not None:
                dataset._varlen_path_depths[i] = new_depths
            if dataset._varlen_path_child_indices is not None:
                dataset._varlen_path_child_indices[i] = new_child
            if dataset._varlen_parent_token_idx is not None:
                dataset._varlen_parent_token_idx[i] = new_parent
            if dataset._varlen_token_type is not None:
                dataset._varlen_token_type[i] = new_token_type
            if dataset._varlen_summary_anchor_segment_idx is not None:
                dataset._varlen_summary_anchor_segment_idx[i] = new_summary_anchor
            if dataset._varlen_summary_level is not None:
                dataset._varlen_summary_level[i] = new_summary_level
            dataset.seq_lengths[i] = len(new_feats)
    else:
        # Fixed-K fallback: target a true fraction of valid tokens, pruning from
        # the end of BFS order until that token budget is reached.
        M, K, _ = dataset.node_features.shape
        for i in range(M):
            valid = dataset.node_mask[i].sum().item()
            n_prune = min(max(int(round(valid * frac)), 0), max(int(valid) - 1, 0))
            if n_prune > 0:
                start = int(valid) - n_prune
                dataset.node_features[i, start:int(valid)] = 0.0
                dataset.node_mask[i, start:int(valid)] = False


def perturb_gap_error(dataset, frac: float, seed: int = 42):
    """Create split/gap tracing errors by severing one continuation per neuron."""
    rng = np.random.RandomState(seed)

    if dataset.is_varlen and hasattr(dataset, '_varlen_node_features'):
        for i in range(len(dataset._varlen_node_features)):
            feats = dataset._varlen_node_features[i]
            (
                new_feats,
                new_depths,
                new_child,
                new_parent,
                new_token_type,
                new_summary_anchor,
                new_summary_level,
                _,
            ) = create_gap_error_varlen_tokens(
                feats,
                frac=frac,
                rng=rng,
                path_depths=dataset._varlen_path_depths[i]
                if dataset._varlen_path_depths is not None else None,
                path_child_indices=dataset._varlen_path_child_indices[i]
                if dataset._varlen_path_child_indices is not None else None,
                parent_token_idx=dataset._varlen_parent_token_idx[i]
                if dataset._varlen_parent_token_idx is not None else None,
                token_type=dataset._varlen_token_type[i]
                if dataset._varlen_token_type is not None else None,
                summary_anchor_segment_idx=dataset._varlen_summary_anchor_segment_idx[i]
                if dataset._varlen_summary_anchor_segment_idx is not None else None,
                summary_level=dataset._varlen_summary_level[i]
                if dataset._varlen_summary_level is not None else None,
            )
            dataset._varlen_node_features[i] = new_feats
            if dataset._varlen_path_depths is not None:
                dataset._varlen_path_depths[i] = new_depths
            if dataset._varlen_path_child_indices is not None:
                dataset._varlen_path_child_indices[i] = new_child
            if dataset._varlen_parent_token_idx is not None:
                dataset._varlen_parent_token_idx[i] = new_parent
            if dataset._varlen_token_type is not None:
                dataset._varlen_token_type[i] = new_token_type
            if dataset._varlen_summary_anchor_segment_idx is not None:
                dataset._varlen_summary_anchor_segment_idx[i] = new_summary_anchor
            if dataset._varlen_summary_level is not None:
                dataset._varlen_summary_level[i] = new_summary_level


PERTURBATION_FNS = {
    "token_dropout": perturb_token_dropout,
    "position_jitter": perturb_position_jitter,
    "branch_prune": perturb_branch_prune,
    "gap_error": perturb_gap_error,
}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _sample_fixed_eval_pairs(conn_target, cfg, device, seed=99999):
    """Sample deterministic eval pairs — same pairs for ALL models at ALL levels."""
    if hasattr(conn_target, "sample_batch_seeded"):
        return conn_target.sample_batch_seeded(
            seed, n_pos=cfg.eval_n_pos, n_neg=cfg.eval_n_neg,
            device=device, split="test")[:4]
    return conn_target.sample_batch(
        n_pos=cfg.eval_n_pos, n_neg=cfg.eval_n_neg,
        device=device, split="test")[:4]


def evaluate_transformer(checkpoint_path, dataset, conn_target, device, cfg,
                         eval_pairs=None):
    """Load Transformer from checkpoint and evaluate AUROC on fixed eval pairs."""
    from eval.utils import load_model_from_state_dict
    from connectoformer.trainer import MorphoEncoderTrainer

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = load_model_from_state_dict(cfg, ckpt["model_state_dict"], device)

    trainer = MorphoEncoderTrainer(
        model=model, cfg=cfg, dataset=dataset,
        conn_target=conn_target, device=device,
        output_dir="/tmp/robustness_eval",
    )

    encoded = trainer._encode_all()

    if eval_pairs is not None:
        # Score the fixed eval pairs directly using trainer._score_pairs,
        # bypassing trainer._evaluate which samples its own pairs.
        pos_src, pos_tgt, neg_src, neg_tgt = eval_pairs
        pos_scores = trainer._score_pairs(encoded, pos_src, pos_tgt)
        neg_scores = trainer._score_pairs(encoded, neg_src, neg_tgt)
        from connectoformer.model import _compute_eval_metrics
        result = _compute_eval_metrics(
            torch.from_numpy(pos_scores).float(),
            torch.from_numpy(neg_scores).float())
    else:
        result = trainer._evaluate("test", encoded=encoded)
    return result


def train_baseline_on_clean(mode, dataset, conn_target, device, cfg,
                            soma_np, nb_np):
    """Train an MLP baseline on CLEAN data and return the trained model + features builder.

    Returns (model, build_features_fn) where build_features_fn(dataset) -> features tensor.
    """
    from connectoformer.baselines import (
        build_baseline_features, BaselineMLP, train_mlp_baseline,
    )

    # Train on clean data.
    results = train_mlp_baseline(
        dataset=dataset,
        conn_target=conn_target,
        mode=mode,
        device=device,
        n_pos=cfg.n_pos_pairs,
        n_neg=cfg.n_neg_pairs,
        eval_n_pos=cfg.eval_n_pos,
        eval_n_neg=cfg.eval_n_neg,
        embedding_dim=cfg.embedding_dim,
        scorer_hidden_dim=cfg.scorer_hidden_dim,
        soma_positions=soma_np,
        neuroblast_ids=nb_np,
        epochs=500,
        random_seed=cfg.random_seed,
    )
    clean_auroc = results.get("test_auroc", 0.0)

    # Extract the trained model from the results (it's discarded by default).
    # Re-train to get the model object — fast (~1 min).
    features, nb_ids, continuous_dim, n_neuroblasts = build_baseline_features(
        dataset, mode, device)
    model = BaselineMLP(
        continuous_dim=continuous_dim,
        n_neuroblasts=n_neuroblasts,
        hidden_dim=64,
        embedding_dim=cfg.embedding_dim,
        scorer_hidden_dim=cfg.scorer_hidden_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(1, 501):
        model.train()
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch(
            n_pos=cfg.n_pos_pairs, n_neg=cfg.n_neg_pairs,
            device=device, split="train")[:4]
        embeddings = model.encode(features, nb_ids)
        loss = model.conn_scorer.loss(embeddings, pos_src, pos_tgt, neg_src, neg_tgt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    return model, mode, clean_auroc


def evaluate_baseline_on_perturbed(model, mode, dataset, conn_target, device, cfg,
                                   eval_pairs=None):
    """Evaluate a pre-trained MLP baseline on (possibly perturbed) data.

    Recomputes features from the perturbed dataset, then scores with
    the frozen trained model weights. Uses fixed eval pairs for
    deterministic comparison across models and perturbation levels.
    """
    from connectoformer.baselines import build_baseline_features

    features, nb_ids, _, _ = build_baseline_features(dataset, mode, device)
    model.eval()
    with torch.no_grad():
        embeddings = model.encode(features, nb_ids)
        if eval_pairs is not None:
            pos_src, pos_tgt, neg_src, neg_tgt = eval_pairs
        else:
            pos_src, pos_tgt, neg_src, neg_tgt = _sample_fixed_eval_pairs(
                conn_target, cfg, device)
        result = model.conn_scorer.evaluate(
            embeddings, pos_src, pos_tgt, neg_src, neg_tgt)
    return {"auroc": result["auroc"]}


def _try_apply_cached_branch_prune(
    dataset, neuron_ids, cfg, level: float, seed: int
) -> Optional[float]:
    """Load and apply cached branch-prune perturbation if available."""
    if not dataset.is_varlen:
        return None
    cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
    cache_path = get_branch_prune_cache_path(
        cache_dir=cache_dir,
        level=level,
        traversal_order=cfg.traversal_order,
        max_segments=cfg.max_branch_segments,
        branch_feat_dim=cfg.branch_feat_dim,
        seed=seed,
        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
    )
    if not os.path.exists(cache_path):
        return None
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    try:
        apply_cached_varlen_perturbation(
            dataset,
            cache,
            expected_neuron_ids=neuron_ids,
        )
    except ValueError as e:
        print(f"  WARNING: Cached branch-prune mismatch ({e}), computing on-the-fly")
        return None
    return float(cache.get("actual_removed_frac", 0.0))


def _try_apply_cached_gap_error(
    dataset, neuron_ids, cfg, level: float, seed: int
) -> Optional[float]:
    """Load and apply cached split/gap perturbation if available."""
    if not dataset.is_varlen:
        return None
    cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
    cache_path = get_gap_error_cache_path(
        cache_dir=cache_dir,
        level=level,
        traversal_order=cfg.traversal_order,
        max_segments=cfg.max_branch_segments,
        branch_feat_dim=cfg.branch_feat_dim,
        seed=seed,
        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
    )
    if not os.path.exists(cache_path):
        return None
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    try:
        apply_cached_varlen_perturbation(
            dataset,
            cache,
            expected_neuron_ids=neuron_ids,
        )
    except ValueError as e:
        print(f"  WARNING: Cached gap-error mismatch ({e}), computing on-the-fly")
        return None
    return float(cache.get("actual_orphan_frac", 0.0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate robustness to morphological perturbations")
    parser.add_argument("--checkpoint", default="",
                        help="Transformer checkpoint path")
    parser.add_argument("--config", default="configs/base_config.py",
                        help="Base config file")
    parser.add_argument("--sweep_config", default="",
                        help="Sweep config for Transformer arm overrides")
    parser.add_argument("--arm", type=int, default=0)
    parser.add_argument("--baselines", nargs="*", default=[],
                        help="MLP baseline modes to compare")
    parser.add_argument("--perturbation", default="token_dropout",
                        choices=list(PERTURBATION_FNS.keys()))
    parser.add_argument("--levels", nargs="+", type=float,
                        default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    parser.add_argument("--output-dir", default="",
                        help="Directory for results JSON (default: results/figures/robustness)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from connectoformer.data_loading import (
        prepare_experiment, load_config_file, build_config,
    )
    from eval.utils import load_config_from_checkpoint

    # Build config.
    if args.checkpoint:
        cfg, file_vals, _ = load_config_from_checkpoint(
            args.checkpoint, fallback_config_path=args.config)
    else:
        cfg, file_vals = build_config(args.config)
        file_vals = load_config_file(args.config)
    if args.sweep_config:
        import importlib.util
        spec = importlib.util.spec_from_file_location("sc", args.sweep_config)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for k, v in mod.SWEEP[args.arm].get("overrides", {}).items():
            file_vals[k.upper()] = v
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    # Ensure morpho_features are loaded if any baseline needs them.
    _MORPHO_MODES = {"mlp_morpho", "mlp_morpho_global", "mlp_morpho_nospatial"}
    if any(m in _MORPHO_MODES for m in args.baselines):
        cfg.include_morpho_summary = True

    # Load clean data once.
    print("Loading clean data...")
    clean_data = prepare_experiment(cfg, file_vals)
    conn_target = clean_data["conn_target"]
    clean_dataset = clean_data["dataset"]
    clean_neuron_ids = clean_data.get("neuron_ids", None)
    soma_np = clean_dataset.soma_positions.cpu().numpy()
    nb_np = clean_dataset.neuroblast_ids.cpu().numpy()

    perturb_fn = PERTURBATION_FNS[args.perturbation]

    # Train baselines ONCE on clean data, keep frozen weights.
    trained_baselines = {}  # {mode: (model, clean_auroc)}
    for mode in args.baselines:
        print(f"\nTraining {mode} on clean data...")
        t0 = time.time()
        model, _, clean_auroc = train_baseline_on_clean(
            mode, clean_dataset, conn_target, device, cfg, soma_np, nb_np)
        print(f"  {mode} clean AUROC: {clean_auroc:.4f} ({time.time()-t0:.1f}s)")
        trained_baselines[mode] = (model, clean_auroc)

    # Sample eval pairs ONCE — same pairs for all models and all levels.
    print("Sampling fixed eval pairs...")
    eval_pairs = _sample_fixed_eval_pairs(conn_target, cfg, device)
    print(f"  {len(eval_pairs[0])} pos, {len(eval_pairs[2])} neg pairs (seeded, deterministic)")

    # Collect results.
    all_results = {}  # {model_name: {level: auroc}}
    total_tokens_removed = {}  # track actual perturbation strength

    for level in args.levels:
        print(f"\n{'='*60}")
        print(f"Perturbation: {args.perturbation}, level={level:.2f}")
        print(f"{'='*60}")

        # Deep-copy the clean dataset (avoids reloading from disk).
        dataset = copy.deepcopy(clean_dataset)

        if level > 0:
            # Track actual perturbation strength for reporting.
            used_cached_perturb = False
            if clean_neuron_ids is not None:
                if args.perturbation == "branch_prune":
                    frac_removed = _try_apply_cached_branch_prune(
                        dataset, clean_neuron_ids, cfg, level, args.seed)
                    if frac_removed is not None:
                        total_tokens_removed[level] = frac_removed
                        used_cached_perturb = True
                        print(f"  Loaded cached branch_prune at level {level} "
                              f"(actual tokens removed: {frac_removed:.1%})")
                elif args.perturbation == "gap_error":
                    frac_orphan = _try_apply_cached_gap_error(
                        dataset, clean_neuron_ids, cfg, level, args.seed)
                    if frac_orphan is not None:
                        total_tokens_removed[level] = frac_orphan
                        used_cached_perturb = True
                        print(f"  Loaded cached gap_error at level {level} "
                              f"(actual orphaned subtree fraction: {frac_orphan:.1%})")
            if dataset.is_varlen and not used_cached_perturb:
                tokens_before = sum(len(f) for f in dataset._varlen_node_features)
            if not used_cached_perturb:
                perturb_fn(dataset, level, seed=args.seed)
                if dataset.is_varlen:
                    if args.perturbation == "gap_error":
                        total_tokens_removed[level] = level
                        print(f"  Applied gap_error at level {level} "
                              f"(target orphaned subtree fraction: {level:.1%})")
                    else:
                        tokens_after = sum(len(f) for f in dataset._varlen_node_features)
                        frac_removed = 1.0 - tokens_after / max(tokens_before, 1)
                        total_tokens_removed[level] = frac_removed
                        print(f"  Applied {args.perturbation} at level {level} "
                              f"(actual tokens removed: {frac_removed:.1%})")
                else:
                    print(f"  Applied {args.perturbation} at level {level}")

        # Evaluate Transformer (trained on clean, eval on perturbed, fixed pairs).
        if args.checkpoint:
            print(f"  Evaluating Transformer...")
            t0 = time.time()
            result = evaluate_transformer(
                args.checkpoint, dataset, conn_target, device, cfg,
                eval_pairs=eval_pairs)
            auroc = result["auroc"]
            print(f"  Transformer AUROC: {auroc:.4f} ({time.time()-t0:.1f}s)")
            all_results.setdefault("Transformer", {})[level] = auroc

        # Evaluate baselines (trained on clean, eval on perturbed, fixed pairs).
        for mode, (model, _) in trained_baselines.items():
            print(f"  Evaluating {mode} (frozen weights, perturbed features)...")
            t0 = time.time()
            result = evaluate_baseline_on_perturbed(
                model, mode, dataset, conn_target, device, cfg,
                eval_pairs=eval_pairs)
            auroc = result["auroc"]
            print(f"  {mode} AUROC: {auroc:.4f} ({time.time()-t0:.1f}s)")
            all_results.setdefault(mode, {})[level] = auroc

    # Print summary table.
    print(f"\n{'='*60}")
    print(f"ROBUSTNESS SUMMARY: {args.perturbation}")
    print(f"{'='*60}")
    header = f"{'Model':<30}" + "".join(f"  {l:.0%}" for l in args.levels)
    print(header)
    print("-" * len(header))
    for name, levels in all_results.items():
        row = f"{name:<30}"
        base = levels.get(0.0, levels.get(min(args.levels), 0))
        for l in args.levels:
            auroc = levels.get(l, 0)
            delta = auroc - base if l > 0 else 0
            row += f"  {auroc:.3f}" if l == 0 else f"  {auroc:.3f} ({delta:+.3f})"
        print(row)

    # Save results to JSON.
    import json
    out_dir = args.output_dir
    if not out_dir:
        out_dir = "results/figures/robustness"
    os.makedirs(out_dir, exist_ok=True)

    results_path = os.path.join(out_dir, f"robustness_{args.perturbation}.json")
    json_out = {
        "perturbation": args.perturbation,
        "levels": args.levels,
        "seed": args.seed,
        "checkpoint": args.checkpoint,
        "results": {name: {str(l): v for l, v in lvls.items()}
                    for name, lvls in all_results.items()},
    }
    with open(results_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"\nSaved: {results_path}")


if __name__ == "__main__":
    main()
