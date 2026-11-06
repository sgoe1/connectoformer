#!/usr/bin/env python3
"""Fetch all relevant data from a W&B run and print a structured summary.

Usage:
  python scripts/fetch_wandb_run.py <run_path>

  # run_path is entity/project/run_id, e.g.:
  python scripts/fetch_wandb_run.py my-entity/connectoformer/7t72xu9m

  # Or just the run ID. The entity comes from --entity, WANDB_ENTITY, or
  # your logged-in W&B default entity; the project from --project,
  # WANDB_PROJECT, or "connectoformer":
  python scripts/fetch_wandb_run.py 7t72xu9m

  # Fetch multiple runs:
  python scripts/fetch_wandb_run.py 7t72xu9m abc123 def456

  # Save history CSV:
  python scripts/fetch_wandb_run.py 7t72xu9m --save-history

  # Compare runs side-by-side:
  python scripts/fetch_wandb_run.py 7t72xu9m abc123 --compare

  # Fetch all runs in a sweep/group:
  python scripts/fetch_wandb_run.py --group morpho_enc_v11 --project connectoformer

  # Aggregate multi-seed runs (mean +/- SE, groups by model name):
  python scripts/fetch_wandb_run.py --group final_v1 --project connectoformer --seeds
  python scripts/fetch_wandb_run.py --group final_v1 --project connectoformer --seeds --latex
"""

import argparse
import json
import os
import sys

try:
    import wandb
except ImportError:
    print("ERROR: wandb not installed. Run: pip install wandb")
    sys.exit(1)


DEFAULT_PROJECT = "connectoformer"


def _resolve_entity(entity=None):
    """Entity from the argument, WANDB_ENTITY, or the W&B default entity."""
    entity = entity or os.environ.get("WANDB_ENTITY")
    if not entity:
        entity = wandb.Api().default_entity
    if not entity:
        print("ERROR: no W&B entity. Pass --entity or set WANDB_ENTITY.")
        sys.exit(1)
    return entity

# --- Metric and config keys shown in summaries ---

_MORPHO_ENC_KEY_METRICS = [
    "train/total_loss", "train/conn_loss", "train/recon_loss",
    "train/chamfer_loss", "train/nt_loss",
    "eval/train_auroc", "eval/test_auroc",
    "eval/train_ap", "eval/test_ap",
    "eval/train_conn_loss", "eval/test_conn_loss",
    "eval/recon_train", "eval/recon_test",
    "eval/chamfer_train", "eval/chamfer_test",
    "eval/stratified/np_mean_auroc",
]

_MORPHO_ENC_KEY_CONFIG = [
    "d_model", "n_heads", "n_layers", "ffn_dim", "embedding_dim",
    "scorer_hidden_dim", "node_feat_dim", "k_nodes",
    "tree_attention_bias", "use_causal_mask",
    "include_neuroblast_id", "include_nt_probs",
    "include_soma_position", "include_cable_length",
    "node_level_scorer", "hybrid_scorer",
    "shuffle_morphology", "baseline_mode",
    "lr", "epochs", "conn_weight", "chamfer_weight",
    "conn_onset", "conn_subset_size",
    "n_pos_pairs", "n_neg_pairs", "hard_negative_frac",
    "conn_split_mode",
]

_MORPHO_ENC_SUMMARY_ORDER = [
    "eval/test_auroc", "eval/train_auroc",
    "eval/test_ap", "eval/train_ap",
    "eval/test_conn_loss", "eval/train_conn_loss",
    "eval/chamfer_test", "eval/chamfer_train",
    "eval/stratified/np_mean_auroc",
    "eval/stratified/hard_neg_auroc",
    "eval/stratified/skeleton_hard_neg_auroc",
    "eval/stratified/cross_nb_auroc",
    "eval/stratified/hard_neg_ap",
    "eval/stratified/skeleton_hard_neg_ap",
    "eval/stratified/cross_nb_ap",
    "eval/syn_node/syn_node_auroc",
    "eval/syn_node/syn_node_pre_auroc",
    "eval/syn_node/syn_node_post_auroc",
    "eval/syn_node/syn_node_pre_label_survival",
    "eval/syn_node/syn_node_post_label_survival",
    "train/total_loss", "train/conn_loss",
    "train/chamfer_loss", "train/nt_loss",
]

_MORPHO_ENC_COMPARE_METRICS = [
    "eval/test_auroc", "eval/train_auroc",
    "eval/test_ap", "eval/train_ap",
    "eval/test_conn_loss",
    "eval/chamfer_test",
    "eval/recon_mse_train", "eval/recon_mse_test",
    "eval/diag/recon_mse_strahler_low", "eval/diag/recon_mse_strahler_mid",
    "eval/diag/recon_mse_strahler_high",
    "eval/diag/recon_mse_pos_early", "eval/diag/recon_mse_pos_mid",
    "eval/diag/recon_mse_pos_late",
    "eval/morpho/chamfer_fwd", "eval/morpho/chamfer_bwd",
    "eval/morpho/spread_ratio", "eval/morpho/alive_frac",
    "eval/ar/connected_frac", "eval/ar/mean_dangling_branches",
    "eval/ar/floating_frac", "eval/ar/mean_edge_len", "eval/ar/max_edge_len",
    "eval/stratified/np_mean_auroc",
    "eval/stratified/hard_neg_auroc",
    "eval/stratified/skeleton_hard_neg_auroc",
    "eval/stratified/cross_nb_auroc",
    "eval/stratified/hard_neg_ap",
    "eval/stratified/skeleton_hard_neg_ap",
    "eval/stratified/cross_nb_ap",
    "eval/stratified/syn_count_spearman",
    "eval/syn_node/syn_node_auroc",
    "eval/syn_node/syn_node_pre_auroc",
    "eval/syn_node/syn_node_post_auroc",
    "eval/syn_node/syn_node_pre_p10",
    "eval/syn_node/syn_node_post_p10",
    "eval/syn_node/syn_node_pre_label_survival",
    "eval/syn_node/syn_node_post_label_survival",
    "eval/syn_node/syn_node_pre_label_lost_all_frac",
    "eval/syn_node/syn_node_post_label_lost_all_frac",
    "train/total_loss",
]


def parse_run_path(run_path: str, project: str = None, entity: str = None) -> str:
    """Normalize run_path to entity/project/run_id."""
    parts = run_path.strip("/").split("/")
    if len(parts) == 3:
        return run_path
    elif len(parts) == 1:
        entity = _resolve_entity(entity)
        proj = project or os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
        return f"{entity}/{proj}/{parts[0]}"
    else:
        print(f"ERROR: Can't parse run path '{run_path}'. "
              f"Expected 'entity/project/run_id' or just 'run_id'.")
        sys.exit(1)


def fetch_runs_by_group(entity: str, project: str, group: str) -> list:
    """Fetch all runs in a wandb group (sweep).

    Returns list of run paths sorted by run name.
    """
    api = wandb.Api()
    runs = api.runs(
        f"{entity}/{project}",
        filters={"group": group},
    )
    run_list = list(runs)
    if not run_list:
        print(f"ERROR: No runs found for group '{group}' in {entity}/{project}")
        sys.exit(1)
    # Sort by name for consistent ordering.
    run_list.sort(key=lambda r: r.name or r.id)
    return [f"{entity}/{project}/{r.id}" for r in run_list]


def fetch_run(run_path: str) -> dict:
    """Fetch all relevant data from a W&B run."""
    api = wandb.Api()
    run = api.run(run_path)

    # --- Basic info ---
    info = {
        "id": run.id,
        "name": run.name,
        "state": run.state,
        "url": run.url,
        "created_at": run.created_at,
        "group": run.group,
        "tags": run.tags,
        "runtime_seconds": run.summary.get("_runtime", None),
    }

    # --- Config (hyperparameters) ---
    config = dict(run.config)

    # --- Summary metrics (final values) ---
    summary = dict(run.summary)
    # Remove internal wandb keys for cleaner output.
    summary = {k: v for k, v in summary.items()
               if not k.startswith("_") and not isinstance(v, (dict, list))}

    # --- History (training curves) ---
    # Fetch all logged scalars.
    history = run.history(pandas=True)
    key_metrics = _MORPHO_ENC_KEY_METRICS

    history_info = {}
    if not history.empty:
        history_info["n_rows"] = len(history)
        history_info["columns"] = sorted([
            c for c in history.columns if not c.startswith("_")
        ])
        # Extract key metric trajectories (first, last, min, max).
        trajectories = {}
        for col in key_metrics:
            if col in history.columns:
                series = history[col].dropna()
                if len(series) > 0:
                    trajectories[col] = {
                        "first": float(series.iloc[0]),
                        "last": float(series.iloc[-1]),
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "n_points": len(series),
                    }
        history_info["trajectories"] = trajectories

    return {
        "info": info,
        "config": config,
        "summary": summary,
        "history_info": history_info,
        "history_df": history,
    }


def print_run(data: dict, verbose: bool = False):
    """Print a structured summary of a run."""
    info = data["info"]
    config = data["config"]
    summary = data["summary"]
    hist = data["history_info"]

    print("=" * 70)
    print(f"Run: {info['name']}  ({info['id']})")
    print(f"  State: {info['state']}")
    print(f"  URL: {info['url']}")
    print(f"  Group: {info['group']}")
    if info["runtime_seconds"]:
        mins = info["runtime_seconds"] / 60
        print(f"  Runtime: {mins:.1f} min")
    print()

    # Config: show key hyperparameters.
    print("Config:")
    key_config = _MORPHO_ENC_KEY_CONFIG
    for k in key_config:
        if k in config:
            print(f"  {k}: {config[k]}")
    if verbose:
        print("  --- all config ---")
        for k, v in sorted(config.items()):
            if k not in key_config:
                print(f"  {k}: {v}")
    print()

    # Summary metrics.
    print("Final metrics:")
    metric_order = _MORPHO_ENC_SUMMARY_ORDER
    printed = set()
    for k in metric_order:
        if k in summary:
            print(f"  {k}: {summary[k]:.4f}" if isinstance(summary[k], float)
                  else f"  {k}: {summary[k]}")
            printed.add(k)
    # Print remaining summary metrics.
    for k, v in sorted(summary.items()):
        if k not in printed and isinstance(v, (int, float)):
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print()

    # History trajectories.
    if "trajectories" in hist:
        print("Metric trajectories (first -> last, [min, max]):")
        for col, t in sorted(hist["trajectories"].items()):
            print(f"  {col}: {t['first']:.4f} -> {t['last']:.4f}  "
                  f"[{t['min']:.4f}, {t['max']:.4f}]  ({t['n_points']} pts)")
    print()


def compare_runs(all_data: list):
    """Print a side-by-side comparison table of multiple runs."""
    metric_keys = _MORPHO_ENC_COMPARE_METRICS

    # Also discover any metrics present in summaries but not in the default list.
    all_summary_keys = set()
    for d in all_data:
        all_summary_keys.update(k for k, v in d["summary"].items()
                                if isinstance(v, (int, float)))
    # Add eval/stratified and eval/syn_node metrics if present.
    strat_keys = sorted(k for k in all_summary_keys if "stratified" in k)
    syn_node_keys = sorted(k for k in all_summary_keys if k.startswith("eval/syn_node/"))

    # Header.
    names = [d["info"]["name"] or d["info"]["id"] for d in all_data]
    states = [d["info"]["state"] for d in all_data]
    col_width = max(16, max(len(n) for n in names) + 2)
    header = f"{'metric':<35}" + "".join(f"{n:>{col_width}}" for n in names)
    print("=" * len(header))
    print("COMPARISON")
    print(header)
    state_row = f"{'state':<35}" + "".join(f"{s:>{col_width}}" for s in states)
    print(state_row)
    # Runtime.
    rt_row = f"{'runtime (min)':<35}"
    for d in all_data:
        rt = d["info"].get("runtime_seconds")
        if rt:
            rt_row += f"{rt/60:>{col_width}.1f}"
        else:
            rt_row += f"{'—':>{col_width}}"
    print(rt_row)
    print("-" * len(header))

    def _print_metric_row(key):
        row = f"{key:<35}"
        for d in all_data:
            val = d["summary"].get(key, None)
            if val is not None and isinstance(val, float):
                row += f"{val:>{col_width}.4f}"
            elif val is not None:
                row += f"{val:>{col_width}}"
            else:
                row += f"{'—':>{col_width}}"
        print(row)

    for key in metric_keys:
        _print_metric_row(key)

    if strat_keys:
        print()
        print("Stratified metrics:")
        for key in strat_keys:
            _print_metric_row(key)

    if syn_node_keys:
        print()
        print("Synapse-node metrics:")
        for key in syn_node_keys:
            _print_metric_row(key)

    # Epoch progress (last logged epoch).
    print()
    epoch_row = f"{'last epoch':<35}"
    for d in all_data:
        ep = d["summary"].get("epoch", None)
        if ep is not None:
            epoch_row += f"{int(ep):>{col_width}}"
        else:
            epoch_row += f"{'—':>{col_width}}"
    print(epoch_row)

    # Config diffs.
    print()
    print("Config differences:")
    all_configs = [d["config"] for d in all_data]
    all_keys = sorted(set().union(*[c.keys() for c in all_configs]))
    for k in all_keys:
        vals = [c.get(k, "—") for c in all_configs]
        if len(set(str(v) for v in vals)) > 1:
            row = f"  {k:<33}"
            for v in vals:
                s = str(v)
                if len(s) > col_width - 1:
                    s = s[:col_width - 4] + "..."
                row += f"{s:>{col_width}}"
            print(row)
    print()


_SEED_AGG_METRICS = [
    ("test_auroc", "eval/test_auroc"),
    ("ap", "eval/test_ap"),
    ("hard_neg", "eval/stratified/hard_neg_auroc"),
    ("overlap_hn", "eval/stratified/overlap_hard_neg_auroc"),
    ("in_type", "eval/stratified/in_type_hard_neg_auroc"),
    ("directed", "eval/stratified/directed_auroc"),
    ("weak_conn", "eval/stratified/weak_conn_auroc"),
    ("np_mean", "eval/stratified/np_mean_auroc"),
    ("dist_q1", "eval/stratified/dist_q1_auroc"),
    ("syn_spearman", "eval/stratified/syn_count_spearman"),
    ("p@50_s10", "eval/stratified/retrieval_p@50_syn10"),
    ("syn_node", "eval/syn_node/syn_node_auroc"),
    ("syn_pre", "eval/syn_node/syn_node_pre_auroc"),
    ("syn_post", "eval/syn_node/syn_node_post_auroc"),
    ("pre_surv", "eval/syn_node/syn_node_pre_label_survival"),
    ("post_surv", "eval/syn_node/syn_node_post_label_survival"),
    ("brier", "eval/stratified/brier_score"),
    ("ece", "eval/stratified/ece"),
    ("syn_r2", "eval/stratified/syn_count_r2"),
    ("recip", "eval/stratified/reciprocal_auroc"),
]


def _aggregate_seeds(run_paths, entity, project, min_epoch=0, latex=False):
    """Group runs by model name (strip _seed{N}), compute mean +/- SE."""
    import re
    import numpy as np

    api = wandb.Api()

    # Group runs by model name.
    model_runs = {}
    for rp in run_paths:
        run = api.run(rp)
        model_name = re.sub(r"_seed\d+$", "", run.name)
        if model_name not in model_runs:
            model_runs[model_name] = []
        model_runs[model_name].append(run)

    print(f"Models: {list(model_runs.keys())}")
    print(f"Seeds per model: {[len(v) for v in model_runs.values()]}\n")

    # Collect metrics.
    shorts = [s for s, _ in _SEED_AGG_METRICS]
    header = f"{'Model':<40s} {'N':>2s} {'Ep':>5s}  "
    header += "  ".join(f"{s:>14s}" for s in shorts)
    print(header)
    print("-" * len(header))

    latex_rows = []
    for model_name, runs in sorted(model_runs.items()):
        metrics = {s: [] for s in shorts}
        epochs = []

        for run in runs:
            hist = list(run.scan_history(page_size=10000))
            full = [h for h in hist
                    if h.get("eval/stratified/hard_neg_auroc") is not None]
            if not full:
                full = [h for h in hist if h.get("eval/test_auroc") is not None]
            if not full:
                continue
            row = full[-1]
            ep = row.get("epoch", 0)
            if ep < min_epoch:
                continue
            epochs.append(ep)
            for short, key in _SEED_AGG_METRICS:
                val = row.get(key)
                # Baselines log AP as eval/stratified/ap, Transformer as eval/test_ap.
                if val is None and key == "eval/test_ap":
                    val = row.get("eval/stratified/ap")
                if val is not None and val != 0:
                    metrics[short].append(float(val))

        n = len(epochs)
        if n == 0:
            print(f"{model_name:<40s}  (no data)")
            continue

        mean_ep = np.mean(epochs)
        parts = [f"{model_name:<40s} {n:>2d} {mean_ep:>5.0f}  "]
        latex_vals = []

        for short in shorts:
            vals = metrics[short]
            if len(vals) >= 2:
                mean = np.mean(vals)
                se = np.std(vals, ddof=1) / np.sqrt(len(vals))
                parts.append(f"{mean:.4f}+/-{se:.4f}")
                latex_vals.append(f"{mean:.3f} $\\pm$ {se:.3f}")
            elif len(vals) == 1:
                parts.append(f"{vals[0]:>14.4f}")
                latex_vals.append(f"{vals[0]:.3f}")
            else:
                parts.append(f"{'---':>14s}")
                latex_vals.append("---")

        print("  ".join(parts))
        if latex:
            clean_name = model_name.replace("_", "\\_")
            latex_rows.append(f"{clean_name} & " + " & ".join(latex_vals) + " \\\\")

    if latex and latex_rows:
        print("\n% LaTeX table rows:")
        for row in latex_rows:
            print(row)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch and display W&B run data.",
    )
    parser.add_argument("run_paths", nargs="*",
                        help="Run paths (entity/project/run_id or just run_id)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show full config")
    parser.add_argument("--save-history", action="store_true",
                        help="Save history DataFrames as CSV")
    parser.add_argument("--compare", action="store_true",
                        help="Print side-by-side comparison table")
    parser.add_argument("--json", action="store_true",
                        help="Output as JSON (no history_df)")
    parser.add_argument("--group", type=str, default=None,
                        help="Fetch all runs in a wandb group (sweep name)")
    parser.add_argument("--project", type=str, default=None,
                        help="W&B project name (default: WANDB_PROJECT or connectoformer)")
    parser.add_argument("--entity", type=str, default=None,
                        help="W&B entity (default: WANDB_ENTITY or your W&B "
                             "default entity)")
    parser.add_argument("--seeds", action="store_true",
                        help="Aggregate multi-seed runs: group by model name, "
                             "report mean +/- SE")
    parser.add_argument("--latex", action="store_true",
                        help="With --seeds, output LaTeX table rows")
    parser.add_argument("--min-epoch", type=int, default=0,
                        help="With --seeds, skip runs below this epoch")
    args = parser.parse_args()

    entity = args.entity
    project = args.project or os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)

    # Resolve run paths.
    run_paths = []
    if args.group:
        entity = _resolve_entity(entity)
        print(f"Fetching runs for group '{args.group}' in {entity}/{project}...")
        run_paths = fetch_runs_by_group(entity, project, args.group)
        print(f"Found {len(run_paths)} runs.\n")
        # Auto-enable compare for group queries.
        args.compare = True
    elif args.run_paths:
        for rp in args.run_paths:
            run_paths.append(parse_run_path(rp, project, entity))
    else:
        parser.error("Either run_paths or --group is required.")

    # --- Seed aggregation mode ---
    if args.seeds:
        if not args.group:
            parser.error("--seeds requires --group")
        _aggregate_seeds(run_paths, entity, project,
                         min_epoch=args.min_epoch, latex=args.latex)
        return

    all_data = []
    for rp in run_paths:
        name = rp.split("/")[-1]
        print(f"Fetching {name}...")
        data = fetch_run(rp)
        all_data.append(data)

    if args.json:
        output = []
        for d in all_data:
            d_copy = {k: v for k, v in d.items() if k != "history_df"}
            output.append(d_copy)
        print(json.dumps(output, indent=2, default=str))
        return

    for data in all_data:
        print_run(data, verbose=args.verbose)

        if args.save_history and not data["history_df"].empty:
            fname = f"wandb_history_{data['info']['id']}.csv"
            data["history_df"].to_csv(fname, index=False)
            print(f"  Saved history to {fname}")

    if args.compare and len(all_data) > 1:
        compare_runs(all_data)


if __name__ == "__main__":
    main()
