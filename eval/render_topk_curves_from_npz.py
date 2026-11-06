"""Per-row top-k retrieval curves from ``method_comparison_data.npz``.

Connection matrices are sparse and the model predicts denser scores —
exact top-1 agreement understates how well the model ranks real
partners. Per-row top-k retrieval gives a cleaner ranking comparison:
for each pre-synaptic neuron (row), sort predicted scores descending
and ask whether the true partners land in the top-k.

Three metrics, all computed per row and averaged across rows that have
at least one true positive (so neurons with no labeled outgoing
connections don't bias the average):

- ``Hit@k``:        $\\Pr(\\text{at least one TP in top-}k)$
- ``Recall@k``:     mean fraction of TPs recovered in top-k
- ``Precision@k``:  mean fraction of top-k cells that are TPs

Two figures:

1. ``topk_curves.png`` — ``Hit@k`` and ``Recall@k`` vs. ``k`` (log-x)
   per method, plus a random baseline.
2. ``topk_pr_curves.png`` — Precision @ top-k vs. Recall @ top-k for
   ``k = 1, 2, 4, …`` (one line per method).

Usage:
    python eval/render_topk_curves_from_npz.py \\
        --npz results/method_comparison/method_comparison_data.npz \\
        --output-dir results/method_comparison_topk
"""

from __future__ import annotations

import argparse
import os

import numpy as np


# Powers of two up to N-1; truncated at runtime once we know N.
_DEFAULT_KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def _per_row_topk_metrics(scores, gt_mask, ks, exclude_diagonal=True):
    """Return dict of (k → (hit, recall, precision)) averaged across rows
    that have at least one ground-truth positive.

    All three are averaged identically (over the ``valid`` row set) so the
    PR curve and the hit/recall curves are directly comparable.

    With ``exclude_diagonal=True`` (default), self-loops are removed from
    the candidate set before sorting. Symmetric scorers (arbor overlap,
    bilinear MLP) put self at the top by construction; in FlyWire there
    are no autapses, so self-loops pollute Hit@1 and need to be masked
    for a fair retrieval comparison.
    """
    N = scores.shape[0]
    if exclude_diagonal:
        scores = scores.copy()
        np.fill_diagonal(scores, -np.inf)
    sorted_idx = np.argsort(-scores, axis=1)
    total_pos_per_row = gt_mask.sum(axis=1)
    valid = total_pos_per_row > 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {k: (np.nan, np.nan, np.nan) for k in ks}

    out = {}
    for k in ks:
        if k > N:
            continue
        topk = sorted_idx[:, :k]
        topk_gt = np.take_along_axis(gt_mask, topk, axis=1)
        tp_per_row = topk_gt.sum(axis=1)
        # Hit: at least one TP in top-k. Recall: fraction recovered.
        # Precision: fraction of top-k that are TPs.
        hit = float((tp_per_row[valid] > 0).mean())
        recall = float((tp_per_row[valid]
                        / total_pos_per_row[valid]).mean())
        precision = float((tp_per_row[valid] / k).mean())
        out[k] = (hit, recall, precision)
    return out


def _random_baseline(gt_mask, ks):
    """Expected metrics under a uniform random ranking (per row).

    For row $i$ with $p_i$ positives out of $N$ candidates, the
    expectation of ``Hit@k`` is $1 - \\binom{N - p_i}{k}/\\binom{N}{k}$;
    ``Recall@k`` is $k\\,p_i / N$; ``Precision@k`` is $p_i / N$. All are
    averaged across rows with $p_i > 0$.
    """
    from math import comb
    N = gt_mask.shape[1]
    pos_per_row = gt_mask.sum(axis=1).astype(int)
    valid_rows = pos_per_row[pos_per_row > 0]
    out = {}
    for k in ks:
        if k > N:
            continue
        hits = []
        for p in valid_rows:
            denom = comb(N, k)
            num = comb(N - p, k) if (N - p) >= k else 0
            hits.append(1.0 - num / denom)
        recall = (k * valid_rows / N).mean()
        precision = (valid_rows / N).mean()
        out[k] = (float(np.mean(hits)), float(recall), float(precision))
    return out


def _color_for(label, idx):
    """Stable color per method label."""
    base = {
        "arbor overlap": "#4c8d3f",
        "mlp combined": "#d97706",
        "connectoformer": "#2563eb",
    }
    return base.get(label.lower(), f"C{idx}")


def _plot_topk_curves(curves, ks, output_path, title=None):
    """Two-panel: Hit@k and Recall@k vs. k (log-x).

    Each panel overlays one line per method plus a dashed
    random-baseline reference.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200)
    metric_idx = {"Hit@k": 0, "Recall@k": 1}
    for ax, (metric_name, mi) in zip(axes, metric_idx.items()):
        for i, (label, m) in enumerate(curves.items()):
            xs = [k for k in ks if k in m]
            ys = [m[k][mi] for k in xs]
            color = _color_for(label, i) if label != "Random" else "gray"
            ls = "--" if label == "Random" else "-"
            ax.plot(xs, ys, marker="o", label=label,
                    color=color, linestyle=ls, linewidth=1.8,
                    markersize=4.5)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("k (per row)")
        ax.set_ylabel(metric_name)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
        ax.legend(loc="lower right", fontsize=9, frameon=False)
        ax.set_title(metric_name, fontsize=11)
    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _plot_pr_curves(curves, ks, output_path, title=None):
    """Precision @ top-k vs. Recall @ top-k, one line per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=200)
    for i, (label, m) in enumerate(curves.items()):
        xs = [m[k][1] for k in ks if k in m]  # recall
        ys = [m[k][2] for k in ks if k in m]  # precision
        color = _color_for(label, i) if label != "Random" else "gray"
        ls = "--" if label == "Random" else "-"
        ax.plot(xs, ys, marker="o", label=label,
                color=color, linestyle=ls, linewidth=1.8, markersize=4.5)
        for k, x, y in zip([k for k in ks if k in m], xs, ys):
            if k in (1, 8, 64) and label != "Random":
                ax.annotate(f"k={k}", (x, y),
                            xytext=(5, 5), textcoords="offset points",
                            fontsize=7, color=color, alpha=0.9)
    ax.set_xlabel("Recall @ top-k")
    ax.set_ylabel("Precision @ top-k")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    if title:
        ax.set_title(title, fontsize=11)
    else:
        ax.set_title("Precision–Recall at top-k (per row, averaged)",
                     fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _resolve_score_matrix(npz, i):
    """Prefer raw logits when stored — the AUROC / ranking is invariant
    under monotone transforms but raw logits are the canonical score."""
    raw_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and k.endswith("_raw_logit")),
                   None)
    if raw_key is not None:
        return npz[raw_key]
    mat_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and not k.endswith("_raw_logit")),
                   None)
    return npz[mat_key] if mat_key else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz",
                        default="results/method_comparison/method_comparison_data.npz")
    parser.add_argument("--output-dir",
                        default="results/method_comparison_topk")
    parser.add_argument("--ks", default=",".join(str(k) for k in _DEFAULT_KS),
                        help="Comma-separated values of k. Default: powers "
                             "of two up to 256.")
    parser.add_argument("--include-random", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--exclude-diagonal",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Mask self-loops from the candidate set "
                             "before ranking. Symmetric scorers put self "
                             "at the top by construction, which pollutes "
                             "Hit@1; FlyWire has no autapses anyway.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading {args.npz}")
    npz = np.load(args.npz)
    gt_mask = npz["gt_mask"]
    labels = list(npz["method_labels"])
    hard_mask = npz["hard_mask"] if "hard_mask" in npz.files else None
    hard_mode = (str(npz["hard_mode"]) if "hard_mode" in npz.files
                 else "none")

    N = gt_mask.shape[0]
    ks = [int(k) for k in args.ks.split(",") if int(k) <= N]
    print(f"Matrix N={N}; using k ∈ {ks}")
    if hard_mask is not None and hard_mode != "none":
        print(f"Hard subset (mode={hard_mode}): "
              f"{int(hard_mask.sum()):,} cells, "
              f"{int(gt_mask[hard_mask].sum())}/{int(gt_mask.sum())} TPs.")
        # Push out-of-mask cells out of the candidate set, so per-row
        # argsort only sees hard candidates and gt is restricted to
        # in-set TPs (matching what render_method_comparison does in
        # the in-process pipeline).
        gt_mask = gt_mask * hard_mask
    else:
        hard_mask = None

    pos_per_row = gt_mask.sum(axis=1)
    print(f"Rows with ≥1 true positive: {int((pos_per_row > 0).sum())}/{N} "
          f"(mean #pos/row = {pos_per_row.mean():.2f})")

    curves = {}
    for i, label in enumerate(labels):
        scores = _resolve_score_matrix(npz, i)
        if scores is None:
            print(f"  skip {label}: no matrix in npz")
            continue
        scores_for_topk = (np.where(hard_mask, scores, -np.inf).astype(np.float32)
                           if hard_mask is not None else scores)
        m = _per_row_topk_metrics(scores_for_topk, gt_mask, ks,
                                  exclude_diagonal=args.exclude_diagonal)
        curves[label] = m
        print(f"  {label}: Hit@1={m[1][0]:.3f}  Hit@8={m[8][0]:.3f}  "
              f"Recall@8={m[8][1]:.3f}  Precision@8={m[8][2]:.3f}")

    if args.include_random:
        curves["Random"] = _random_baseline(gt_mask, ks)
        m = curves["Random"]
        print(f"  Random: Hit@1={m[1][0]:.3f}  Hit@8={m[8][0]:.3f}  "
              f"Recall@8={m[8][1]:.3f}")

    _plot_topk_curves(
        curves, ks,
        os.path.join(args.output_dir, "topk_curves.png"),
        title=f"Per-row top-k retrieval (averaged over "
              f"{int((pos_per_row > 0).sum())} rows with ≥1 true positive)",
    )
    _plot_pr_curves(
        curves, ks,
        os.path.join(args.output_dir, "topk_pr_curves.png"),
    )

    # Save raw curve data for offline re-plotting.
    save_dict = {
        "ks": np.array(ks),
        "method_labels": np.array(list(curves.keys())),
    }
    for label, m in curves.items():
        slug = label.lower().replace(" ", "_").replace("/", "_")
        for mi, mname in enumerate(["hit", "recall", "precision"]):
            save_dict[f"{slug}_{mname}"] = np.array(
                [m[k][mi] for k in ks if k in m])
    np.savez(os.path.join(args.output_dir, "topk_curves.npz"), **save_dict)
    print(f"Saved {os.path.join(args.output_dir, 'topk_curves.npz')}")


if __name__ == "__main__":
    main()
