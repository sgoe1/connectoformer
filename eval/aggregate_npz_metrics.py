"""Aggregate per-(method, split) metrics across the 5-seed score-matrix
npzs produced by ``scripts/run_score_matrix.slurm``.

Reads the same TSV manifest the slurm runner consumes, loads each
referenced npz, and computes per-method metrics from the cached score
matrices — no checkpoints, no GPU, no model code:

  - AUROC, AP on the full matrix (raw and arbor-masked)
  - AUROC, AP on the saved hard_mask subset (raw and masked)
  - Hit@k for k ∈ {1, 8, 64} (raw and masked)
  - "Uniform" AUROC: positives + non-positive cells in the matrix.
    This treats every non-true-synapse cell as a uniform negative,
    matching the population-AUROC view used in eval_uniform_auroc.py.
  - Top-K-at-zero-overlap fraction (raw and masked).

Outputs are aggregated by (method label, split) → mean ± SE across
seeds. Useful for the paper's headline tables and for any new metric
we want to add without re-running HPC.

Usage:
    python eval/aggregate_npz_metrics.py \\
        --manifest scripts/score_matrix_manifest.tsv \\
        [--output-json results/score_matrix/aggregate.json]

By default only prints to stdout. With ``--output-json`` also writes a
machine-readable summary for later table generation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.compute_arbor_masked_metrics import (  # noqa: E402
    _SENTINEL,
    _resolve_score_matrix,
    _find_method_index,
    _per_row_hit_at_k,
)


# Metric keys reported per method per seed; aggregator computes mean ±
# SE across seeds for every key in this list.
_METRIC_KEYS = [
    "auroc_raw", "auroc_masked",
    "ap_raw", "ap_masked",
    "auroc_hard_raw", "auroc_hard_masked",
    "ap_hard_raw", "ap_hard_masked",
    "uniform_auroc_raw", "uniform_auroc_masked",
    "hit@1_raw", "hit@1_masked",
    "hit@8_raw", "hit@8_masked",
    "hit@64_raw", "hit@64_masked",
    "topk_zero_arbor_frac_raw", "topk_zero_arbor_frac_masked",
]


def _read_manifest(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                continue
            split, seed, npz_output, ref_ckpt, methods = parts[:5]
            rows.append({
                "split": split,
                "seed": int(seed),
                "npz": npz_output,
                "ref_ckpt": ref_ckpt,
                "methods_str": methods,
            })
    return rows


def _topk_zero_arbor_frac(scores: np.ndarray, arbor: np.ndarray,
                          k: int) -> float:
    """Fraction of top-K predicted cells that sit at arbor == 0."""
    s = scores.astype(np.float64).copy()
    np.fill_diagonal(s, _SENTINEL)
    flat = s.flatten()
    if k > flat.size:
        return float("nan")
    top_idx = np.argpartition(-flat, k - 1)[:k]
    rs, cs = np.unravel_index(top_idx, scores.shape)
    return float((arbor[rs, cs] == 0).mean())


def _uniform_auroc(scores: np.ndarray, gt: np.ndarray) -> float:
    """AUROC over (positives + all non-positive cells in the matrix).

    Every non-positive cell counts as one uniform negative. Mirrors
    the "every neuron pair counts uniformly" view that
    ``eval_uniform_auroc.py`` estimates by random pair sampling.
    """
    from sklearn.metrics import roc_auc_score
    flat_scores = scores.flatten()
    flat_gt = gt.flatten()
    # Drop the diagonal — neurons can't form a loop with themselves
    # (we mask self-edges out of the GT in render_method_comparison).
    n = scores.shape[0]
    diag = np.eye(n, dtype=bool).flatten()
    flat_scores = flat_scores[~diag]
    flat_gt = flat_gt[~diag]
    return float(roc_auc_score(flat_gt, flat_scores))


def _metrics_for_method(scores_raw: np.ndarray, scores_masked: np.ndarray,
                        gt: np.ndarray, hard_mask: np.ndarray | None,
                        arbor: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score, average_precision_score

    flat_gt = gt.flatten()
    out: dict[str, float] = {}

    for tag, sc in [("raw", scores_raw), ("masked", scores_masked)]:
        flat = sc.flatten()
        out[f"auroc_{tag}"] = float(roc_auc_score(flat_gt, flat))
        out[f"ap_{tag}"] = float(average_precision_score(flat_gt, flat))
        if hard_mask is not None and hard_mask.any():
            m = hard_mask.flatten()
            if 0 < flat_gt[m].sum() < m.sum():
                out[f"auroc_hard_{tag}"] = float(
                    roc_auc_score(flat_gt[m], flat[m]))
                out[f"ap_hard_{tag}"] = float(
                    average_precision_score(flat_gt[m], flat[m]))
        out[f"uniform_auroc_{tag}"] = _uniform_auroc(sc, gt)
        out[f"hit@1_{tag}"] = _per_row_hit_at_k(sc, gt, 1)
        out[f"hit@8_{tag}"] = _per_row_hit_at_k(sc, gt, 8)
        out[f"hit@64_{tag}"] = _per_row_hit_at_k(sc, gt, 64)
        n_tp = int(gt.sum())
        out[f"topk_zero_arbor_frac_{tag}"] = (
            _topk_zero_arbor_frac(sc, arbor, n_tp) if n_tp > 0
            else float("nan"))

    return out


def _process_npz(npz_path: str,
                 arbor_method: str = "Arbor overlap"
                 ) -> dict[str, dict[str, float]]:
    """Return ``{method_label: {metric: value}}`` for one npz."""
    with np.load(npz_path, allow_pickle=True) as npz:
        gt = npz["gt_mask"].astype(bool)
        labels = list(npz["method_labels"])
        hard_mask = (npz["hard_mask"].astype(bool)
                     if "hard_mask" in npz.files else None)

        arbor_idx = _find_method_index(labels, arbor_method)
        if arbor_idx is None:
            raise ValueError(
                f"No '{arbor_method}' method in {npz_path}; "
                f"available: {labels}")
        arbor = _resolve_score_matrix(npz, arbor_idx)
        arbor_zero = (arbor == 0)

        per_method: dict[str, dict[str, float]] = {}
        for i, label in enumerate(labels):
            scores_raw = _resolve_score_matrix(npz, i).astype(np.float64)
            scores_masked = np.where(arbor_zero, _SENTINEL, scores_raw)
            per_method[label] = _metrics_for_method(
                scores_raw, scores_masked, gt, hard_mask, arbor)
    return per_method


def _aggregate(per_seed_metrics: list[tuple[str, str, int,
                                              dict[str, dict[str, float]]]]
                ) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """Group ``[(split, label, seed, metrics)]`` -> mean/SE per
    (split, label) per metric key."""
    bag: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))

    for split, label, _seed, metrics in per_seed_metrics:
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not (
                    isinstance(v, float) and math.isnan(v)):
                bag[(split, label)][k].append(float(v))

    aggregated: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for key, metric_dict in bag.items():
        out: dict[str, dict[str, float]] = {}
        for k, vals in metric_dict.items():
            n = len(vals)
            if n == 0:
                continue
            mean = float(np.mean(vals))
            se = (float(np.std(vals, ddof=1) / math.sqrt(n))
                  if n > 1 else 0.0)
            out[k] = {"mean": mean, "se": se, "n": n}
        aggregated[key] = out
    return aggregated


def _print_table(aggregated: dict[tuple[str, str],
                                    dict[str, dict[str, float]]],
                 keys: list[str]):
    by_split: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for (split, label), metrics in aggregated.items():
        by_split[split].append((label, metrics))

    for split in sorted(by_split):
        print(f"\n=== Split: {split} ===")
        rows = sorted(by_split[split], key=lambda r: r[0])

        col_w = 14
        header = f"{'method':<28s} {'n':>3s}  "
        for k in keys:
            header += f"{k:>{col_w}s}  "
        print(header)
        print("-" * len(header))

        for label, metrics in rows:
            n = max((m["n"] for m in metrics.values()), default=0)
            row = f"{label:<28s} {n:>3d}  "
            for k in keys:
                m = metrics.get(k)
                if m is None:
                    row += f"{'---':>{col_w}s}  "
                elif m["n"] >= 2:
                    row += (f"{m['mean']:>6.4f}±{m['se']:.4f} "
                            f"{'':<{col_w - 14}s}")
                else:
                    row += f"{m['mean']:>{col_w - 1}.4f}  "
            print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="Path to score_matrix_manifest.tsv.")
    parser.add_argument("--arbor-method", default="Arbor overlap",
                        help="Method label whose matrix is the arbor "
                             "mask. Cells with arbor == 0 get masked.")
    parser.add_argument("--output-json",
                        help="Optional path to write the aggregated "
                             "summary as JSON.")
    parser.add_argument("--print-keys", nargs="+", default=[
        "auroc_raw", "auroc_masked",
        "uniform_auroc_raw", "uniform_auroc_masked",
        "hit@8_raw", "hit@8_masked",
        "topk_zero_arbor_frac_raw", "topk_zero_arbor_frac_masked",
    ], help="Subset of metric keys to print in the summary table.")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Restrict the table to these method labels "
                             "(case-insensitive substring match). E.g. "
                             "'--methods \"log barrier\" \"Arbor\"' shows "
                             "only the logbarrier and Arbor rows. Default "
                             "is all methods present in the npzs.")
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Restrict to these split labels (Random, "
                             "Region, Ball). Default is all.")
    parser.add_argument("--skip-missing-npz",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Quietly skip rows whose npz hasn't been "
                             "produced yet (useful while the slurm array "
                             "is still running).")
    args = parser.parse_args()

    manifest = _read_manifest(args.manifest)
    print(f"Manifest: {len(manifest)} rows", file=sys.stderr)

    per_seed: list[tuple[str, str, int, dict[str, dict[str, float]]]] = []
    for row in manifest:
        if not os.path.exists(row["npz"]):
            if args.skip_missing_npz:
                print(f"  skip missing npz: {row['npz']}", file=sys.stderr)
                continue
            sys.exit(f"missing npz: {row['npz']}")

        try:
            per_method = _process_npz(row["npz"],
                                       arbor_method=args.arbor_method)
        except Exception as e:
            print(f"  ERROR on {row['npz']}: {e}", file=sys.stderr)
            continue

        for label, metrics in per_method.items():
            per_seed.append((row["split"], label, row["seed"], metrics))

    aggregated = _aggregate(per_seed)

    # Optional filters on the table view (don't drop data from the JSON
    # — only narrow what gets printed and saved into the table).
    if args.methods or args.splits:
        method_terms = ([m.lower() for m in args.methods]
                         if args.methods else None)
        split_terms = (set(args.splits) if args.splits else None)
        aggregated = {
            (split, label): metrics
            for (split, label), metrics in aggregated.items()
            if (split_terms is None or split in split_terms)
            and (method_terms is None
                 or any(t in label.lower() for t in method_terms))
        }

    _print_table(aggregated, args.print_keys)

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        json_dict = {
            f"{split}|{label}": metrics
            for (split, label), metrics in aggregated.items()
        }
        with open(args.output_json, "w") as f:
            json.dump({
                "manifest": args.manifest,
                "arbor_method": args.arbor_method,
                "aggregated": json_dict,
            }, f, indent=2)
        print(f"\nWrote {args.output_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
