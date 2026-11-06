"""Pairwise method-disagreement analysis from a saved npz.

Where does Connectoformer flag connections that Arbor Overlap (Peters'
rule baseline) doesn't, and how many of those are real synapses?

Three views, all on the same neuron pair set:

1. ``disagreement_matrix.png`` — rank-percentile difference
   $\\Delta = \\text{rank}_A - \\text{rank}_B$ rendered as a divergent
   matrix. Red = method A ranks the cell higher; blue = B does. Ground-
   truth synapses overlaid as yellow markers; the visually load-bearing
   information is the *color of the cells under the synapse markers* —
   that says which method "rescues" each true positive.

2. ``disagreement_precision_curves.png`` — precision (TP fraction) vs
   $K$ for four regions, all over the same pool of cells:

   - ``Both top-$K$``: cells in the top-$K$ of both methods
     (intersection)
   - ``A only``: cells in A's top-$K$ but not B's (the
     A-rescues-where-B-misses set; for A=Connectoformer the
     "beyond-Peters'-rule" set)
   - ``B only``: cells in B's top-$K$ but not A's
   - ``Random``: population baseline

3. ``disagreement_counts.png`` — bar chart at a fixed $K$ showing
   absolute TP counts in each region, plus how many true positives
   are caught by neither method.

Usage:
    python eval/render_method_disagreement_from_npz.py \\
        --npz results/method_comparison/method_comparison_data.npz \\
        --output-dir results/method_comparison_disagreement \\
        --method-a "Connectoformer" --method-b "Arbor overlap"
"""

from __future__ import annotations

import argparse
import os

import numpy as np


_DEFAULT_KS = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]


def _slugify(label):
    out = []
    for ch in label.lower():
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != "_":
            out.append("_")
    return "".join(out).strip("_") or "method"


def _resolve_score_matrix(npz, i):
    """Prefer raw logits when stored — ranks are invariant to monotone
    transforms but raw logits are the canonical score."""
    raw_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and k.endswith("_raw_logit")),
                   None)
    if raw_key is not None:
        return npz[raw_key]
    mat_key = next((k for k in npz.files
                    if k.startswith(f"matrix_{i}_") and not k.endswith("_raw_logit")),
                   None)
    return npz[mat_key] if mat_key else None


def _rank_percentile(scores, exclude_diagonal=True):
    """Map scores to rank-percentile in $[0, 1]$. Diagonal is excluded
    from the ranking so self-loops don't dominate (FlyWire has no
    autapses). Returns the percentile matrix with the diagonal set to
    NaN as a sentinel for downstream masking.
    """
    from scipy.stats import rankdata
    N = scores.shape[0]
    flat = scores.flatten().copy()
    if exclude_diagonal:
        diag = np.diag_indices(N)
        flat_idx_diag = diag[0] * N + diag[1]
        flat[flat_idx_diag] = np.nan
    valid = ~np.isnan(flat)
    pct = np.full_like(flat, np.nan, dtype=np.float64)
    pct[valid] = rankdata(flat[valid]) / valid.sum()
    return pct.reshape(N, N)


def compute_disagreement(scores_a, scores_b, gt_mask, ks=None,
                         exclude_diagonal=True, hard_mask=None):
    """Return per-K dicts of TP counts and precisions in the three
    disagreement regions.

    Args:
        scores_a, scores_b: (N, N) score matrices for methods A and B.
        gt_mask: (N, N) binary ground-truth connectivity.
        ks: list of K values; defaults to logarithmic-ish powers
            up to ``N*N - N``.

    Returns:
        dict with keys: ``ks``, ``intersect_tp``, ``a_only_tp``,
        ``b_only_tp``, ``intersect_n``, ``a_only_n``, ``b_only_n``,
        ``random_precision``, ``total_tp``.
    """
    N = scores_a.shape[0]
    a = scores_a.copy()
    b = scores_b.copy()
    if exclude_diagonal:
        np.fill_diagonal(a, -np.inf)
        np.fill_diagonal(b, -np.inf)
    if hard_mask is not None:
        # Push out-of-mask cells to -inf so they never enter top-K.
        a = np.where(hard_mask, a, -np.inf)
        b = np.where(hard_mask, b, -np.inf)
    a_flat = a.flatten()
    b_flat = b.flatten()
    gt_flat = (gt_mask * hard_mask).flatten() if hard_mask is not None \
        else gt_mask.flatten()
    if hard_mask is not None:
        n_cells = int(hard_mask.sum() - (np.diag(hard_mask).sum()
                                          if exclude_diagonal else 0))
    else:
        n_cells = N * N - (N if exclude_diagonal else 0)
    n_pos = int(gt_flat.sum())

    a_order = np.argsort(-a_flat)
    b_order = np.argsort(-b_flat)

    if ks is None:
        ks = [k for k in _DEFAULT_KS if k <= n_cells]

    out = {
        "ks": np.array(ks),
        "n_cells": n_cells,
        "total_tp": n_pos,
        "intersect_tp": np.zeros(len(ks), dtype=np.int64),
        "a_only_tp": np.zeros(len(ks), dtype=np.int64),
        "b_only_tp": np.zeros(len(ks), dtype=np.int64),
        "intersect_n": np.zeros(len(ks), dtype=np.int64),
        "a_only_n": np.zeros(len(ks), dtype=np.int64),
        "b_only_n": np.zeros(len(ks), dtype=np.int64),
        "random_precision": n_pos / n_cells,
    }
    for i, k in enumerate(ks):
        a_top = set(a_order[:k].tolist())
        b_top = set(b_order[:k].tolist())
        intersect = list(a_top & b_top)
        a_only = list(a_top - b_top)
        b_only = list(b_top - a_top)
        out["intersect_n"][i] = len(intersect)
        out["a_only_n"][i] = len(a_only)
        out["b_only_n"][i] = len(b_only)
        out["intersect_tp"][i] = int(gt_flat[intersect].sum()) if intersect else 0
        out["a_only_tp"][i] = int(gt_flat[a_only].sum()) if a_only else 0
        out["b_only_tp"][i] = int(gt_flat[b_only].sum()) if b_only else 0
    return out


def _draw_nb_structure(ax, nb_ids, line_width=0.3, block_width=1.0):
    from matplotlib.patches import Rectangle
    N = len(nb_ids)
    boundaries = [i for i in range(1, N) if nb_ids[i] != nb_ids[i - 1]]
    for b in boundaries:
        ax.axhline(b - 0.5, color="gray", linewidth=line_width, alpha=0.4)
        ax.axvline(b - 0.5, color="gray", linewidth=line_width, alpha=0.4)
    block_edges = [0] + boundaries + [N]
    for s, e in zip(block_edges[:-1], block_edges[1:]):
        if e - s < 2:
            continue
        ax.add_patch(Rectangle(
            (s - 0.5, s - 0.5), e - s, e - s,
            fill=False, edgecolor="#000000", linewidth=block_width,
            alpha=0.7, zorder=4))


def render_disagreement_matrix(scores_a, scores_b, gt_mask, nb_ids,
                                output_path, label_a, label_b,
                                figsize=(7, 6), dpi=200):
    """Render the rank-percentile difference matrix with synapse overlays.

    Cells under a yellow synapse marker are the diagnostic locus: their
    color tells you which method ranked the cell higher. Red-with-marker
    = A correctly rescues; blue-with-marker = B correctly rescues.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pct_a = _rank_percentile(scores_a)
    pct_b = _rank_percentile(scores_b)
    delta = pct_a - pct_b
    delta_for_display = np.where(np.isnan(delta), 0.0, delta)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    im = ax.imshow(delta_for_display, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                   aspect="equal", origin="upper", interpolation="nearest")
    _draw_nb_structure(ax, nb_ids)

    pos_rows, pos_cols = np.where(gt_mask > 0)
    if len(pos_rows) > 0:
        ax.scatter(pos_cols, pos_rows, s=20, facecolors="none",
                   edgecolors="white", linewidths=0.85, zorder=5)
        ax.scatter(pos_cols, pos_rows, s=12, c="#ffd34d", marker="o",
                   edgecolors="black", linewidths=0.3, zorder=6)

    ax.set_xlim(-0.5, scores_a.shape[1] - 0.5)
    ax.set_ylim(scores_a.shape[0] - 0.5, -0.5)
    ax.set_xlabel("post (sorted by NB)")
    ax.set_ylabel("pre (sorted by NB)")
    ax.set_title(
        f"$\\Delta$ rank-percentile = {label_a} $-$ {label_b}\n"
        f"red: {label_a} ranks higher; blue: {label_b} ranks higher; "
        f"yellow: ground-truth synapses",
        fontsize=10)
    cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label(f"rank({label_a}) $-$ rank({label_b})")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def render_precision_curves(disagreement, label_a, label_b, output_path,
                             dpi=200):
    """Precision (TPs/cell) per region as a function of K."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = disagreement["ks"]
    inter_p = (disagreement["intersect_tp"]
               / np.maximum(1, disagreement["intersect_n"]))
    a_only_p = (disagreement["a_only_tp"]
                / np.maximum(1, disagreement["a_only_n"]))
    b_only_p = (disagreement["b_only_tp"]
                / np.maximum(1, disagreement["b_only_n"]))
    rand_p = disagreement["random_precision"]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=dpi)
    ax.plot(ks, inter_p, marker="o", label="Both top-K (intersection)",
            color="#444444", linewidth=1.8)
    ax.plot(ks, a_only_p, marker="o",
            label=f"{label_a} only (rescue beyond {label_b})",
            color="#2563eb", linewidth=1.8)
    ax.plot(ks, b_only_p, marker="o",
            label=f"{label_b} only (rescue beyond {label_a})",
            color="#4c8d3f", linewidth=1.8)
    ax.axhline(rand_p, linestyle="--", color="gray", linewidth=1,
               label=f"Random ({rand_p*100:.3f}%)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("K (cells per method)")
    ax.set_ylabel("Precision (TPs / cells)")
    ax.set_ylim(-0.02, max(0.5, ax.get_ylim()[1]))
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_title(
        f"Top-K disagreement precision\n"
        f"{label_a} vs {label_b}",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def render_count_bars(disagreement, label_a, label_b, output_path,
                       k_focus=None, dpi=200):
    """Stacked bar chart at a fixed K: TPs caught by A only / B only /
    both / neither."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = disagreement["ks"]
    if k_focus is None:
        # pick the smallest K where intersect_tp > 0, otherwise the median
        nz = ks[disagreement["intersect_tp"] > 0]
        k_focus = int(nz[0]) if len(nz) else int(ks[len(ks) // 2])
    idx = int(np.argmin(np.abs(ks - k_focus)))
    k = int(ks[idx])

    inter_tp = int(disagreement["intersect_tp"][idx])
    a_only_tp = int(disagreement["a_only_tp"][idx])
    b_only_tp = int(disagreement["b_only_tp"][idx])
    total = int(disagreement["total_tp"])
    caught = inter_tp + a_only_tp + b_only_tp
    missed = max(0, total - caught)

    labels = [f"Both top-{k}", f"{label_a} only",
              f"{label_b} only", "Neither"]
    counts = [inter_tp, a_only_tp, b_only_tp, missed]
    colors = ["#444444", "#2563eb", "#4c8d3f", "#cccccc"]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=dpi)
    bars = ax.bar(labels, counts, color=colors, edgecolor="black",
                  linewidth=0.6)
    for b, c in zip(bars, counts):
        ax.annotate(f"{c}", xy=(b.get_x() + b.get_width() / 2, c),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10)
    ax.set_ylabel("True positive synapses")
    ax.set_title(
        f"Where each true synapse lands at top-{k} per method "
        f"(total TPs = {total})",
        fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _resolve_method_index(labels, target):
    """Pick the method index with label closest to `target`.

    Allows substring matching: ``--method-a Connecto`` matches
    ``Connectoformer``.
    """
    target_lower = target.lower().strip()
    for i, lab in enumerate(labels):
        if lab.lower().strip() == target_lower:
            return i
    for i, lab in enumerate(labels):
        if target_lower in lab.lower():
            return i
    raise ValueError(f"No method matches {target!r}; "
                     f"available: {list(labels)}")


def run_disagreement(npz, output_dir, method_a, method_b, ks=None,
                     k_focus=None, dpi=200):
    """Top-level entry point — loads from npz and writes all 3 figures
    + a `disagreement_data.npz` for offline replotting.

    If the npz contains a ``hard_mask`` (written by render_method_comparison
    when ``--hard-mode`` is set), all metrics restrict to cells inside
    the mask. Otherwise the analysis runs on the full N×N grid.
    """
    os.makedirs(output_dir, exist_ok=True)
    labels = list(npz["method_labels"])
    nb_ids = npz["matrix_nb"]
    gt_mask = npz["gt_mask"]
    hard_mask = npz["hard_mask"] if "hard_mask" in npz.files else None
    hard_mode = (str(npz["hard_mode"]) if "hard_mode" in npz.files
                 else "none")
    if hard_mask is not None and hard_mode != "none":
        n_in = int(hard_mask.sum())
        n_tp_in = int(gt_mask[hard_mask].sum())
        print(f"Restricting to hard subset (mode={hard_mode}): "
              f"{n_in:,} cells, {n_tp_in}/{int(gt_mask.sum())} TPs.")
    else:
        hard_mask = None  # treat as unrestricted

    a_idx = _resolve_method_index(labels, method_a)
    b_idx = _resolve_method_index(labels, method_b)
    label_a = labels[a_idx]
    label_b = labels[b_idx]
    print(f"Disagreement: A={label_a!r}  vs  B={label_b!r}")

    scores_a = _resolve_score_matrix(npz, a_idx)
    scores_b = _resolve_score_matrix(npz, b_idx)

    render_disagreement_matrix(
        scores_a, scores_b, gt_mask, nb_ids,
        os.path.join(output_dir, "disagreement_matrix.png"),
        label_a, label_b)

    disagreement = compute_disagreement(
        scores_a, scores_b, gt_mask, ks=ks, hard_mask=hard_mask)
    render_precision_curves(
        disagreement, label_a, label_b,
        os.path.join(output_dir, "disagreement_precision_curves.png"))
    render_count_bars(
        disagreement, label_a, label_b,
        os.path.join(output_dir, "disagreement_counts.png"),
        k_focus=k_focus)

    save_dict = {
        "method_a": np.array(label_a), "method_b": np.array(label_b),
        **{k: v for k, v in disagreement.items() if k != "random_precision"},
        "random_precision": np.array(disagreement["random_precision"]),
    }
    np.savez(os.path.join(output_dir, "disagreement_data.npz"), **save_dict)
    print(f"Saved {os.path.join(output_dir, 'disagreement_data.npz')}")
    return disagreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz",
                        default="results/method_comparison/method_comparison_data.npz")
    parser.add_argument("--output-dir",
                        default="results/method_comparison_disagreement")
    parser.add_argument("--method-a", default="Connectoformer",
                        help="Label of the rescue-of-interest method.")
    parser.add_argument("--method-b", default="Arbor overlap",
                        help="Label of the geometric-baseline method.")
    parser.add_argument("--ks", default=None,
                        help="Comma-separated K values; default is "
                             "powers of 2/5/10 up to 20000.")
    parser.add_argument("--k-focus", type=int, default=None,
                        help="K used for the bar-chart breakdown "
                             "(default: smallest K with at least one "
                             "intersection-TP).")
    args = parser.parse_args()

    print(f"Loading {args.npz}")
    npz = np.load(args.npz)
    ks = ([int(k) for k in args.ks.split(",")] if args.ks else None)
    run_disagreement(
        npz=npz, output_dir=args.output_dir,
        method_a=args.method_a, method_b=args.method_b,
        ks=ks, k_focus=args.k_focus,
    )


if __name__ == "__main__":
    main()
