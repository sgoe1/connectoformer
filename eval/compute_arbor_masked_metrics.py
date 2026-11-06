"""Recompute connectivity metrics after zeroing model scores at cells
with no arbor overlap.

A neuron pair with literally zero voxelized-arbor co-occupancy can't
form a synapse — it's a hard biological constraint, not just a soft
prior. Using arbor-overlap as a deterministic *mask* (not a feature)
on the model's score is therefore a defensible post-processing step:
we keep the model's ranking inside the "could-possibly-connect" set
and force out-of-set cells to the bottom.

For each method in the cached matrix-comparison npz, this script
computes the same metric set twice — once on raw scores, once with
``score[i, j] = -inf`` wherever ``arbor[i, j] == 0`` — and reports
the deltas:

- AUROC, AP on the full matrix (and on the saved hard_mask subset
  if present).
- Hit@k for k ∈ {1, 8, 64} per row (excluding diagonal).
- Top-K cells as a function of arbor overlap (sanity: post-mask, no
  top-K cells should be at zero overlap).

Reads only the cached npz — no checkpoints, no GPU. Intended as a
quick "what if we mask" check before deciding whether to bake arbor
into model training.

Usage:
    python eval/compute_arbor_masked_metrics.py \\
        --npz results/method_comparison/method_comparison_data.npz \\
        --output-dir results/method_comparison_arbor_masked
"""

from __future__ import annotations

import argparse
import json
import os

import sys

# Allow `from eval.<...> import main` from the repo root, regardless
# of how this script is invoked.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


# sklearn's roc_auc_score rejects -inf; use a finite sentinel that's
# orders of magnitude lower than any legitimate logit. Same effect on
# ranking, no NaN/inf surprises.
_SENTINEL = -1e9


def _resolve_score_matrix(npz, i):
    raw_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and k.endswith("_raw_logit")),
                   None)
    if raw_key is not None:
        return npz[raw_key]
    mat_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and not k.endswith("_raw_logit")),
                   None)
    return npz[mat_key] if mat_key else None


def _find_method_index(labels, target):
    target_lower = target.lower().strip()
    for i, lab in enumerate(labels):
        if lab.lower().strip() == target_lower:
            return i
    for i, lab in enumerate(labels):
        if target_lower in lab.lower():
            return i
    return None


def _per_row_hit_at_k(scores, gt_mask, k, exclude_diagonal=True):
    """Mean Hit@k across rows that have ≥1 true positive."""
    s = scores.astype(np.float64).copy()
    if exclude_diagonal:
        np.fill_diagonal(s, _SENTINEL)
    n_pos_per_row = gt_mask.sum(axis=1)
    valid = n_pos_per_row > 0
    if not valid.any():
        return float("nan")
    K_cap = min(k, s.shape[1])
    top_idx = np.argpartition(-s, K_cap - 1, axis=1)[:, :K_cap]
    rows = np.arange(s.shape[0])[:, None]
    in_top = gt_mask[rows, top_idx].any(axis=1)
    return float(in_top[valid].mean())


def _summary_for_method(scores, gt, hard_mask=None, label=""):
    from sklearn.metrics import roc_auc_score, average_precision_score
    res = {}
    flat_scores = scores.flatten()
    flat_gt = gt.flatten()
    res["auroc"] = float(roc_auc_score(flat_gt, flat_scores))
    res["ap"] = float(average_precision_score(flat_gt, flat_scores))
    if hard_mask is not None and hard_mask.any():
        m = hard_mask.flatten()
        if 0 < flat_gt[m].sum() < m.sum():
            res["auroc_hard"] = float(
                roc_auc_score(flat_gt[m], flat_scores[m]))
            res["ap_hard"] = float(
                average_precision_score(flat_gt[m], flat_scores[m]))
    res["hit@1"] = _per_row_hit_at_k(scores, gt, 1)
    res["hit@8"] = _per_row_hit_at_k(scores, gt, 8)
    res["hit@64"] = _per_row_hit_at_k(scores, gt, 64)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz",
                        default="results/method_comparison/method_comparison_data.npz")
    parser.add_argument("--output-dir",
                        default="results/method_comparison/arbor_masked")
    parser.add_argument("--arbor-method", default="Arbor overlap",
                        help="Method label whose matrix is the arbor "
                             "overlap mask. Cells with arbor == 0 get "
                             "masked.")
    parser.add_argument("--save-masked-npz",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Also write a masked copy of the input "
                             "npz (matrices replaced with arbor-masked "
                             "versions, all other keys preserved). "
                             "Existing viz scripts can then be pointed "
                             "at the masked npz to produce masked "
                             "matrix / topk / disagreement / overlap "
                             "figures with no other code changes.")
    parser.add_argument("--regenerate-figures",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Run the standard post-hoc visualization "
                             "scripts on the masked npz so users see "
                             "matrix.png / topk_curves.png / disagreement / "
                             "overlap_distribution side-by-side with the "
                             "raw versions.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading {args.npz}")
    npz = np.load(args.npz)
    gt = npz["gt_mask"].astype(bool)
    labels = list(npz["method_labels"])
    hard_mask = (npz["hard_mask"].astype(bool)
                 if "hard_mask" in npz.files else None)

    arbor_idx = _find_method_index(labels, args.arbor_method)
    if arbor_idx is None:
        raise ValueError(
            f"No '{args.arbor_method}' method in npz; available: {labels}")
    arbor = _resolve_score_matrix(npz, arbor_idx)
    arbor_zero_mask = (arbor == 0)
    n_zero_cells = int(arbor_zero_mask.sum())
    n_total = arbor_zero_mask.size
    n_tp_zero = int(gt[arbor_zero_mask].sum())
    n_tp_total = int(gt.sum())
    print(f"Cells with arbor == 0: {n_zero_cells:,} / {n_total:,} "
          f"({n_zero_cells / n_total * 100:.2f}%)")
    print(f"True positives at arbor == 0 (will be lost to mask): "
          f"{n_tp_zero} / {n_tp_total} "
          f"({n_tp_zero / max(1, n_tp_total) * 100:.2f}%)")

    rows = []
    for i, label in enumerate(labels):
        scores_raw = _resolve_score_matrix(npz, i).astype(np.float64)
        # Mask: push zero-arbor cells to -inf so they never enter top-K
        # and rank below any finite score.
        scores_masked = np.where(arbor_zero_mask, _SENTINEL, scores_raw)

        raw_summary = _summary_for_method(
            scores_raw, gt, hard_mask=hard_mask, label=label)
        masked_summary = _summary_for_method(
            scores_masked, gt, hard_mask=hard_mask,
            label=f"{label} [arbor-masked]")
        rows.append({
            "label": label,
            "raw": raw_summary,
            "masked": masked_summary,
            "deltas": {k: masked_summary.get(k, np.nan)
                       - raw_summary.get(k, np.nan)
                       for k in raw_summary},
        })

    # Print a comparison table.
    print(f"\n{'method':<22} {'metric':<12} {'raw':>8} {'masked':>8} {'Δ':>8}")
    print("-" * 64)
    for row in rows:
        for k in ("auroc", "ap", "auroc_hard", "ap_hard",
                  "hit@1", "hit@8", "hit@64"):
            r = row["raw"].get(k)
            m = row["masked"].get(k)
            if r is None or m is None:
                continue
            d = m - r
            sign = "+" if d >= 0 else "-"
            print(f"{row['label']:<22} {k:<12} {r:>8.4f} {m:>8.4f}  "
                  f"{sign}{abs(d):.4f}")
        print("")

    # Sanity check: top-K under arbor mask should now sit entirely
    # inside the non-zero-arbor region. Recompute the overlap-of-top-K
    # diagnostic post-mask.
    print(f"Post-mask diagnostic: fraction of top-K cells at "
          f"arbor == 0 (should be 0):")
    n_tp = int(gt.sum())
    for i, label in enumerate(labels):
        masked2d = np.where(arbor_zero_mask, _SENTINEL,
                            _resolve_score_matrix(npz, i)).astype(np.float64)
        np.fill_diagonal(masked2d, _SENTINEL)
        flat = masked2d.flatten()
        top_k = np.argpartition(-flat, n_tp)[:n_tp]
        rs, cs = np.unravel_index(top_k, arbor.shape)
        zero_frac = (arbor[rs, cs] == 0).mean()
        tp_frac = gt[rs, cs].mean()
        print(f"  {label:<22}  zero-overlap top-K: "
              f"{zero_frac * 100:.1f}%, TP fraction: "
              f"{tp_frac * 100:.2f}%")

    # Persist a JSON for the paper-side comparison.
    summary = {
        "npz": args.npz,
        "arbor_method": args.arbor_method,
        "n_cells_zero_arbor": n_zero_cells,
        "n_cells_total": n_total,
        "n_tp_at_zero_arbor": n_tp_zero,
        "n_tp_total": n_tp_total,
        "per_method": rows,
    }
    out_json = os.path.join(args.output_dir, "arbor_masked_summary.json")

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    with open(out_json, "w") as f:
        json.dump(_clean(summary), f, indent=2)
    print(f"\nWrote {out_json}")

    # Save a masked copy of the npz: every non-Arbor method's score
    # matrix gets the arbor-zero mask applied; Arbor's matrix and all
    # auxiliary keys (gt_mask, matrix_idx, matrix_nb, hard_mask, etc.)
    # are copied unchanged so the existing viz scripts work without
    # modification.
    if args.save_masked_npz:
        save_dict = {}
        for k in npz.files:
            arr = npz[k]
            save_dict[k] = arr
            # Method-matrix keys look like 'matrix_<int>_<slug>' or
            # 'matrix_<int>_<slug>_raw_logit'. Skip auxiliaries like
            # 'matrix_idx' and 'matrix_nb' that share the prefix but
            # don't carry a method index.
            if not k.startswith("matrix_"):
                continue
            parts = k.split("_", 2)
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            idx = int(parts[1])
            if idx == arbor_idx:
                continue
            masked = np.where(arbor_zero_mask, _SENTINEL,
                              arr.astype(np.float64))
            save_dict[k] = masked.astype(arr.dtype)
        masked_npz_path = os.path.join(args.output_dir,
                                       "method_comparison_data.npz")
        np.savez(masked_npz_path, **save_dict)
        print(f"Wrote masked npz: {masked_npz_path}")

        if args.regenerate_figures:
            print("\nRegenerating viz scripts on the masked npz...")
            import sys
            for script_module, sub_args in [
                ("eval.render_method_comparison_from_npz", [
                    "--npz", masked_npz_path,
                    "--output-dir", args.output_dir,
                ]),
                ("eval.render_topk_curves_from_npz", [
                    "--npz", masked_npz_path,
                    "--output-dir", os.path.join(args.output_dir, "topk"),
                ]),
                ("eval.render_method_disagreement_from_npz", [
                    "--npz", masked_npz_path,
                    "--output-dir", os.path.join(args.output_dir,
                                                  "disagreement"),
                ]),
                ("eval.render_overlap_distribution_from_npz", [
                    "--npz", masked_npz_path,
                    "--output-dir", os.path.join(args.output_dir,
                                                  "overlap_distribution"),
                ]),
            ]:
                try:
                    mod = __import__(script_module, fromlist=["main"])
                    saved_argv = sys.argv
                    sys.argv = [script_module] + sub_args
                    try:
                        mod.main()
                    finally:
                        sys.argv = saved_argv
                except Exception as e:
                    print(f"  {script_module} skipped: {e}")


if __name__ == "__main__":
    main()
