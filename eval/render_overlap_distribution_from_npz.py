"""Arbor-overlap histograms for true-vs-predicted positives.

Sanity-check question 1: do real synapses form between non-overlapping
neurons? (They shouldn't.) For each cell $(i, j)$ in the matrix subset
that's a labeled synapse, plot the histogram of arbor overlap.
Distribution should pile up at non-zero overlap.

Architectural test (question 2): do the model's top predictions sit at
the same overlap distribution? Take the top-$N_{\\rm TP}$ cells by
model score (matched count) and bin their arbor overlap the same way.
If predicted positives skew to LOWER overlap than true synapses, the
model is willing to predict connections at non-contact pairs.

Reads the cached method_comparison_data.npz produced by
``eval/render_method_comparison.py`` — no checkpoints, no GPU.

Usage:
    python eval/render_overlap_distribution_from_npz.py \\
        --npz results/method_comparison/method_comparison_data.npz \\
        --output-dir results/method_comparison/overlap_distribution
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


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


def _plot_two_panel(true_overlaps, pred_overlaps, output_path,
                    bins, dpi=200, label_pred="predicted"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=dpi, sharex=True)

    axes[0].hist(true_overlaps, bins=bins, color="#0a8a8f",
                 alpha=0.85, edgecolor="black", linewidth=0.4)
    axes[0].set_ylabel("# true synapses")
    axes[0].set_title(
        f"True-positive arbor overlap distribution (n = {len(true_overlaps)})",
        fontsize=10)
    if len(true_overlaps):
        n_zero = int((true_overlaps <= 0).sum())
        axes[0].axvline(np.median(true_overlaps), color="black",
                        linestyle="--", linewidth=1,
                        label=f"median = {np.median(true_overlaps):.3f}")
        axes[0].legend(loc="upper right", frameon=False, fontsize=9,
                       title=f"{n_zero}/{len(true_overlaps)} at zero overlap",
                       title_fontsize=9)
    axes[0].grid(True, alpha=0.25, linewidth=0.5)

    axes[1].hist(pred_overlaps, bins=bins, color="#d97706",
                 alpha=0.85, edgecolor="black", linewidth=0.4)
    axes[1].set_ylabel(f"# {label_pred} positives")
    axes[1].set_xlabel("Arbor overlap (voxel co-occupancy)")
    axes[1].set_title(
        f"{label_pred.capitalize()} top-$N_{{\\rm TP}}$ overlap distribution "
        f"(matched count)", fontsize=10)
    if len(pred_overlaps):
        n_zero = int((pred_overlaps <= 0).sum())
        axes[1].axvline(np.median(pred_overlaps), color="black",
                        linestyle="--", linewidth=1,
                        label=f"median = {np.median(pred_overlaps):.3f}")
        axes[1].legend(loc="upper right", frameon=False, fontsize=9,
                       title=f"{n_zero}/{len(pred_overlaps)} at zero overlap",
                       title_fontsize=9)
    axes[1].grid(True, alpha=0.25, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _plot_overlay(true_overlaps, pred_overlaps, output_path, bins,
                  dpi=200, label_pred="predicted"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), dpi=dpi)
    ax.hist(true_overlaps, bins=bins, alpha=0.55, color="#0a8a8f",
            label=f"true synapses (n={len(true_overlaps)})",
            edgecolor="black", linewidth=0.3)
    ax.hist(pred_overlaps, bins=bins, alpha=0.55, color="#d97706",
            label=f"{label_pred} top-$N_{{\\rm TP}}$ (n={len(pred_overlaps)})",
            edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Arbor overlap (voxel co-occupancy)")
    ax.set_ylabel("Count")
    ax.set_title("True vs predicted-positive arbor overlap distribution",
                 fontsize=11)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz",
                        default="results/method_comparison/method_comparison_data.npz")
    parser.add_argument("--output-dir",
                        default="results/method_comparison/overlap_distribution")
    parser.add_argument("--predicted-method", default="Connectoformer",
                        help="Method label whose top-K cells become the "
                             "'predicted positives'.")
    parser.add_argument("--arbor-method", default="Arbor overlap",
                        help="Method label that provides the arbor "
                             "overlap matrix used for binning.")
    parser.add_argument("--n-bins", type=int, default=40)
    parser.add_argument("--include-zero-bin",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Include the zero-overlap mass as its own "
                             "leftmost bin. Most of the matrix has zero "
                             "overlap (~98%%), so without this the rest "
                             "of the histogram looks empty.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading {args.npz}")
    npz = np.load(args.npz)
    gt = npz["gt_mask"].astype(bool)
    labels = list(npz["method_labels"])

    arbor_idx = _find_method_index(labels, args.arbor_method)
    pred_idx = _find_method_index(labels, args.predicted_method)
    if arbor_idx is None:
        raise ValueError(
            f"No method matching {args.arbor_method!r} in npz; "
            f"available: {labels}")
    if pred_idx is None:
        raise ValueError(
            f"No method matching {args.predicted_method!r} in npz; "
            f"available: {labels}")

    arbor = _resolve_score_matrix(npz, arbor_idx)
    pred = _resolve_score_matrix(npz, pred_idx)

    # Mask self-loops out of both predicted and ground truth.
    N = arbor.shape[0]
    diag_mask = np.eye(N, dtype=bool)
    gt_no_diag = gt & ~diag_mask
    arbor_for_pred_ranking = pred.copy()
    np.fill_diagonal(arbor_for_pred_ranking, -np.inf)

    # True-positive overlap distribution.
    true_overlaps = arbor[gt_no_diag]

    # Predicted positives: top-K cells by predicted score where K = #TPs.
    n_tp = int(gt_no_diag.sum())
    flat = arbor_for_pred_ranking.flatten()
    if n_tp == 0:
        print("WARN: 0 true positives — nothing to plot.")
        return
    top_k_idx = np.argpartition(-flat, min(n_tp, len(flat) - 1))[:n_tp]
    top_k_rows, top_k_cols = np.unravel_index(top_k_idx, arbor.shape)
    pred_overlaps = arbor[top_k_rows, top_k_cols]

    print(f"True positives: {n_tp}, Predicted positives (top-{n_tp}): "
          f"{len(pred_overlaps)}")
    print(f"True-overlap stats:    min={true_overlaps.min():.4f}, "
          f"median={np.median(true_overlaps):.4f}, "
          f"max={true_overlaps.max():.4f}")
    print(f"Pred-overlap stats:    min={pred_overlaps.min():.4f}, "
          f"median={np.median(pred_overlaps):.4f}, "
          f"max={pred_overlaps.max():.4f}")
    print(f"  TPs at zero overlap:  {int((true_overlaps <= 0).sum())} / "
          f"{len(true_overlaps)} ({(true_overlaps <= 0).mean()*100:.1f}%)")
    print(f"  Pred at zero overlap: {int((pred_overlaps <= 0).sum())} / "
          f"{len(pred_overlaps)} ({(pred_overlaps <= 0).mean()*100:.1f}%)")

    # Bin construction. Most of the matrix is zero overlap, so we
    # optionally split out a [0, eps] bin and put the rest on a linear
    # range of nonzero overlaps.
    nonzero = arbor[arbor > 0]
    upper = float(np.percentile(nonzero, 99)) if len(nonzero) else 1.0
    if args.include_zero_bin:
        eps = upper * 1e-3
        bins = np.concatenate([
            np.array([-eps, eps]),
            np.linspace(eps, upper, args.n_bins),
        ])
    else:
        bins = np.linspace(0, upper, args.n_bins + 1)

    _plot_two_panel(
        true_overlaps, pred_overlaps,
        os.path.join(args.output_dir, "overlap_distribution_panels.png"),
        bins=bins, label_pred=args.predicted_method.lower())
    _plot_overlay(
        true_overlaps, pred_overlaps,
        os.path.join(args.output_dir, "overlap_distribution_overlay.png"),
        bins=bins, label_pred=args.predicted_method.lower())

    summary = {
        "n_true_positives": int(n_tp),
        "n_predicted_positives": int(len(pred_overlaps)),
        "true_overlap_median":     float(np.median(true_overlaps)),
        "true_overlap_mean":       float(np.mean(true_overlaps)),
        "true_overlap_p10":        float(np.percentile(true_overlaps, 10)),
        "true_overlap_p90":        float(np.percentile(true_overlaps, 90)),
        "predicted_overlap_median":float(np.median(pred_overlaps)),
        "predicted_overlap_mean":  float(np.mean(pred_overlaps)),
        "predicted_overlap_p10":   float(np.percentile(pred_overlaps, 10)),
        "predicted_overlap_p90":   float(np.percentile(pred_overlaps, 90)),
        "frac_true_zero_overlap":  float((true_overlaps <= 0).mean()),
        "frac_pred_zero_overlap":  float((pred_overlaps <= 0).mean()),
    }
    with open(os.path.join(args.output_dir, "overlap_summary.json"),
              "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(args.output_dir, "overlap_distribution.npz"),
             true_overlaps=true_overlaps,
             pred_overlaps=pred_overlaps,
             bin_edges=bins)
    print(f"Saved summary + raw arrays under {args.output_dir}")


if __name__ == "__main__":
    main()
