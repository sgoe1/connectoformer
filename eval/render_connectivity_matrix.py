"""Render the paper's connectivity matrix + stratified ROC figure.

Produces a single 2-panel figure suitable for the NeurIPS paper:

  Panel (a): N×N predicted connectivity matrix on a sorted test subset.
    Cells colored by Connectoformer's predicted logit. Real positive
    pairs overlaid as black dots; soma-KNN hard-negative pairs overlaid
    as open circles. Neurons sorted by neuroblast cluster so the
    block-diagonal structure of intra-NB connectivity becomes visible.

  Panel (b): Stratified ROC curves for {all, soma hard-neg, in-type
    hard-neg, arbor overlap}. Each curve labeled with its AUROC.
    Shows the gap between easy and hard negatives in one plot.

Usage:
    python eval/render_connectivity_matrix.py \
        --checkpoint results/.../best.pt \
        --output-dir results/figures/render_connectivity_matrix \
        --n-neurons 500 \
        --eval-n-pos 4096 \
        --eval-n-neg 4096
"""

import argparse
import os
import sys

import numpy as np
import torch

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


def _encode_neurons(model, dataset, cfg, device, indices):
    """Encode a subset of neurons and return (emb, hidden, mask) on CPU.

    Mirrors trainer._encode_all but for an arbitrary subset of indices.
    Uses fp16 for hidden states to save memory.
    """
    from connectoformer.visualization import _build_batch
    model.eval()

    M = len(indices)
    bs = cfg.batch_size * 4

    emb_chunks, hidden_chunks, mask_chunks = [], [], []
    score_k = 0
    if model.cross_scorer is not None:
        score_k = max(0, int(getattr(model.cross_scorer, "score_k", 0)))

    with torch.inference_mode():
        for start in range(0, M, bs):
            end = min(start + bs, M)
            chunk_idx = torch.tensor(indices[start:end], dtype=torch.long)
            batch = _build_batch(dataset, chunk_idx, device)
            emb, hidden = model.encode(batch)
            conn_repr = getattr(model, "_last_conn_repr", emb)
            mask_out = batch["node_mask"]
            if score_k > 0:
                hidden, mask_out, _ = model.cross_scorer._select_scoring_tokens(
                    hidden, mask_out)
            emb_chunks.append(conn_repr.detach().to("cpu", dtype=torch.float32))
            hidden_chunks.append(hidden.detach().to("cpu", dtype=torch.float16))
            mask_chunks.append(mask_out.detach().to("cpu"))

    # Pad to common K across chunks.
    max_k = max(h.shape[1] for h in hidden_chunks)
    D = hidden_chunks[0].shape[2]

    def _pad(tensors, val, dtype):
        out = []
        for t in tensors:
            k = t.shape[1]
            if k < max_k:
                if t.dim() == 3:
                    pad = torch.full((t.shape[0], max_k - k, t.shape[2]),
                                     val, dtype=dtype)
                else:
                    pad = torch.full((t.shape[0], max_k - k), val, dtype=dtype)
                t = torch.cat([t, pad], dim=1)
            out.append(t)
        return torch.cat(out, dim=0)

    all_hidden = _pad(hidden_chunks, 0, torch.float16)
    all_mask = _pad(mask_chunks, False, torch.bool)
    all_emb = torch.cat(emb_chunks, dim=0)
    return all_emb, all_hidden, all_mask


def _build_score_fn(model, cfg, encoded, device, global_indices=None):
    """Build score_pairs(src, tgt) -> np.ndarray. Handles hybrid_cross_scorer."""
    if not cfg.cross_attention_scorer:
        raise NotImplementedError(
            "render_connectivity_matrix only supports cross_attention_scorer "
            "models; this checkpoint uses a different scorer.")

    if len(encoded) == 3:
        all_emb, all_hidden, all_mask = encoded
    else:
        all_hidden, all_mask = encoded
        all_emb = None
    if cfg.hybrid_cross_scorer and all_emb is None:
        raise RuntimeError(
            "Hybrid scorer evaluation requires pooled/connectivity "
            "representations, but encoded only contained hidden states."
        )

    param_device = next(model.parameters()).device
    param_dtype = next(model.parameters()).dtype

    pair_chunk = max(1, int(getattr(model.cross_scorer, "chunk_size", 64) or 64))
    global_indices_t = None
    if global_indices is not None:
        global_indices_t = torch.as_tensor(
            np.asarray(global_indices, dtype=np.int64),
            dtype=torch.long,
            device=device,
        )

    def score_pairs(src: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
        """Score arbitrary encoded-local pairs in chunks.

        ``src``/``tgt`` index rows of ``encoded``. When arbor fusion is
        enabled, ``global_indices`` maps those encoded-local rows back to
        global dataset neuron indices before querying the arbor CSR.
        """
        src = src.to(device)
        tgt = tgt.to(device)
        scores = []
        with torch.inference_mode():
            if cfg.hybrid_cross_scorer:
                for s in range(0, len(src), pair_chunk):
                    e = min(s + pair_chunk, len(src))
                    cs, ct = src[s:e], tgt[s:e]
                    unique = torch.unique(torch.cat([cs, ct], dim=0))
                    local_map = torch.full((all_emb.shape[0],), -1,
                                            dtype=torch.long, device=device)
                    local_map[unique] = torch.arange(len(unique), device=device)
                    emb_chunk = all_emb[unique.cpu()].to(
                        param_device, dtype=param_dtype, non_blocking=True)
                    src_emb, tgt_emb = model.hybrid_cross.conn_scorer(emb_chunk)
                    pooled = model.hybrid_cross.conn_scorer.score(
                        src_emb[local_map[cs]], tgt_emb[local_map[ct]])
                    cross = model.hybrid_cross.cross_scorer.score_pairs(
                        all_hidden, all_mask, cs, ct)
                    arbor = None
                    if (
                        getattr(model.hybrid_cross, "concat_arbor_overlap", False)
                        and getattr(model.hybrid_cross, "_arbor_lookup_fn", None) is not None
                    ):
                        if global_indices_t is not None:
                            arbor_src = global_indices_t[cs]
                            arbor_tgt = global_indices_t[ct]
                        else:
                            arbor_src, arbor_tgt = cs, ct
                        arbor = model.hybrid_cross._arbor_lookup_fn(
                            arbor_src, arbor_tgt)
                    chunk_scores = model.hybrid_cross._fuse(
                        pooled, cross, cs, ct, arbor_overlap=arbor)
                    scores.append(chunk_scores.detach().cpu().numpy())
            else:
                for s in range(0, len(src), pair_chunk):
                    e = min(s + pair_chunk, len(src))
                    chunk_scores = model.cross_scorer.score_pairs(
                        all_hidden, all_mask, src[s:e], tgt[s:e])
                    scores.append(chunk_scores.detach().cpu().numpy())
        return np.concatenate(scores, axis=0) if scores else np.zeros(0)

    return score_pairs


def _select_matrix_neurons(conn_target, dataset, n_neurons, seed=42,
                            mode="uniform", max_per_nb_frac=0.10):
    """Pick n_neurons test neurons sorted by neuroblast id.

    Two selection modes:

    ``mode="uniform"`` (default) draws a uniformly random sample from
    the test set. NB block structure remains visible after sorting by
    NB --- it's just proportional to the actual NB composition rather
    than artificially boosted by selection. This is the right setting
    for top-k retrieval comparisons, where stratified selection would
    over-credit any method that uses NB-correlated features.

    ``mode="nb_balanced"`` picks the largest NBs first and caps each
    NB's contribution at ``max_per_nb_frac * n_neurons``. This produces
    a matrix with conspicuous block diagonals at modest sample sizes
    (~500 neurons) but biases retrieval metrics toward methods that
    rank within-NB partners highly (arbor overlap, hemilineage).

    Returns:
        global_idx: (N,) np.int64 — dataset indices, sorted by NB then idx
        nb_ids: (N,) np.int64 — corresponding NB ids for sort/legend
    """
    rng = np.random.default_rng(seed)
    test_idx = np.array(conn_target._test_neuron_indices, dtype=np.int64)
    nb_ids_full = (dataset.neuroblast_ids.numpy()
                   if hasattr(dataset, "neuroblast_ids") else
                   np.zeros(len(dataset), dtype=np.int64))

    if mode == "uniform":
        n = min(n_neurons, len(test_idx))
        selected = rng.choice(test_idx, size=n, replace=False)
    elif mode == "nb_balanced":
        # Pick the largest NBs first so the matrix has visible block
        # structure, but cap each NB's contribution so we span multiple
        # NBs.
        test_nb = nb_ids_full[test_idx]
        nb_counts = {}
        for nb in test_nb:
            nb_counts[int(nb)] = nb_counts.get(int(nb), 0) + 1
        sorted_nbs = sorted(nb_counts.items(), key=lambda x: -x[1])
        per_nb_cap = max(2, int(round(max_per_nb_frac * n_neurons)))
        selected = []
        for nb, _ in sorted_nbs:
            candidates = test_idx[test_nb == nb]
            take = min(per_nb_cap, len(candidates),
                       n_neurons - len(selected))
            if take <= 0:
                continue
            if len(candidates) > take:
                candidates = rng.choice(candidates, size=take, replace=False)
            selected.extend(candidates.tolist())
            if len(selected) >= n_neurons:
                break
        selected = np.array(selected[:n_neurons], dtype=np.int64)
    else:
        raise ValueError(f"Unknown selection mode: {mode!r} "
                         f"(expected 'uniform' or 'nb_balanced')")

    nb_ids = nb_ids_full[selected]
    # Sort by NB then by index so block structure is still visible.
    order = np.lexsort((selected, nb_ids))
    return selected[order], nb_ids[order]


def _render_panel_matrix(score_matrix, nb_ids, ax_pred, matrix_idx=None,
                         pos_pairs=None, hard_neg_pairs=None,
                         overlay_marker_size=14.0,
                         hard_neg_marker_size=18.0):
    """Render predicted connectivity matrix as a single heatmap panel.

    Shows continuous predicted logit values with NB block boundaries.
    True positives are overlaid as black dots with a white halo; soma-KNN
    hard negatives are overlaid as faint open circles.
    """
    import matplotlib.pyplot as plt
    N = score_matrix.shape[0]
    vmin = float(np.percentile(score_matrix, 2))
    vmax = float(np.percentile(score_matrix, 98))

    im = ax_pred.imshow(score_matrix, cmap="RdBu_r", vmin=vmin, vmax=vmax,
                        aspect="equal", origin="upper",
                        interpolation="nearest")

    # NB block boundaries — let readers see the cluster structure.
    boundaries = [0]
    for i in range(1, N):
        if nb_ids[i] != nb_ids[i - 1]:
            boundaries.append(i)
    boundaries.append(N)
    for b in boundaries[1:-1]:
        ax_pred.axhline(b - 0.5, color="gray", linewidth=0.3, alpha=0.4)
        ax_pred.axvline(b - 0.5, color="gray", linewidth=0.3, alpha=0.4)

    # Make the diagonal NB blocks visible even at thumbnail scale. These
    # blocks are not labels; they are a guide to the shared neuron ordering
    # used across panels.
    from matplotlib.patches import Rectangle
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        if e - s < 2:
            continue
        ax_pred.add_patch(Rectangle(
            (s - 0.5, s - 0.5), e - s, e - s,
            fill=False, edgecolor="#000000", linewidth=1.2,
            alpha=0.9, zorder=4))

    if matrix_idx is not None:
        local = {int(g): i for i, g in enumerate(matrix_idx)}

        if hard_neg_pairs:
            rows, cols = [], []
            for a, b in hard_neg_pairs:
                if int(a) in local and int(b) in local:
                    rows.append(local[int(a)])
                    cols.append(local[int(b)])
            if rows:
                ax_pred.scatter(
                    cols, rows, s=hard_neg_marker_size, marker="o",
                    facecolors="none", edgecolors="#222222",
                    linewidths=0.45, alpha=0.55, zorder=5)

        if pos_pairs:
            rows, cols = [], []
            for a, b in pos_pairs:
                if int(a) in local and int(b) in local:
                    rows.append(local[int(a)])
                    cols.append(local[int(b)])
            if rows:
                ax_pred.scatter(
                    cols, rows, s=overlay_marker_size * 1.65,
                    facecolors="none", edgecolors="white", linewidths=0.8,
                    alpha=0.95, zorder=6)
                ax_pred.scatter(
                    cols, rows, s=overlay_marker_size, c="#ffd34d",
                    marker="o", edgecolors="black", linewidths=0.35,
                    alpha=0.98, zorder=7)

    ax_pred.set_xlabel("post-synaptic neuron (sorted by NB)")
    ax_pred.set_ylabel("pre-synaptic neuron (sorted by NB)")
    ax_pred.set_title(f"(a) Predicted connectivity logit  (N={N})")
    plt.colorbar(im, ax=ax_pred, fraction=0.045, pad=0.03,
                 label="logit (Connectoformer)")


def _render_panel_score_distributions(roc_data, ax):
    """Predicted-score density per ground-truth category (ridge plot).

    Replaces the 2D ground-truth overlay panel — at 500×500 resolution
    a few hundred markers were too sparse to read. A ridge plot of
    predicted-score distributions per category directly visualizes the
    model's separation: positive distribution shifted right of negatives,
    hard-neg distribution bleeding into the positive range = the failure
    mode visible at a glance, complementary to the AUROCs in the ROC
    panel.
    """
    import matplotlib.pyplot as plt

    # Decompose roc_data into per-category score arrays.
    categories = []  # (label, scores, color)
    if "all" in roc_data:
        scores, labels = roc_data["all"]
        pos_s = scores[labels == 1]
        neg_s = scores[labels == 0]
        categories.append(("positive\n(connected)", pos_s, "#0a8a8f"))
        categories.append(("random\nnegative", neg_s, "#888888"))
    if "hard_neg (soma KNN)" in roc_data:
        scores, labels = roc_data["hard_neg (soma KNN)"]
        categories.append(("hard-neg\n(soma KNN)",
                           scores[labels == 0], "#d62728"))
    if "in_type (same NB)" in roc_data:
        scores, labels = roc_data["in_type (same NB)"]
        categories.append(("hard-neg\n(in-type)",
                           scores[labels == 0], "#9467bd"))

    if not categories:
        ax.text(0.5, 0.5, "(no score data)", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_title("(b) Predicted-score distributions by category")
        return

    # Common x-range: 1st-99th percentile across all categories.
    all_scores = np.concatenate([s for _, s, _ in categories])
    x_min = float(np.percentile(all_scores, 1))
    x_max = float(np.percentile(all_scores, 99))
    pad = 0.05 * (x_max - x_min)
    x_min -= pad; x_max += pad

    n_bins = 60
    bins = np.linspace(x_min, x_max, n_bins + 1)
    x_centers = 0.5 * (bins[1:] + bins[:-1])

    # Pre-compute per-category histograms so we can normalize all bands
    # to the same maximum height (otherwise tightly-clustered random
    # negatives make every other distribution look flat).
    hist_per_cat = []
    for name, scores, color in categories:
        h, _ = np.histogram(scores, bins=bins, density=True)
        hist_per_cat.append(h)
    global_max = max(h.max() for h in hist_per_cat) if hist_per_cat else 1.0

    band_height = 0.88
    n_cat = len(categories)
    for i, ((name, scores, color), h) in enumerate(
            zip(categories, hist_per_cat)):
        # Top category at top.
        y_offset = (n_cat - 1 - i)
        # Each band spans [y_offset, y_offset + band_height].
        scaled = h / max(global_max, 1e-6) * band_height
        ax.fill_between(x_centers, y_offset, y_offset + scaled,
                        color=color, alpha=0.55, linewidth=0)
        ax.plot(x_centers, y_offset + scaled, color=color, linewidth=1.0)
        # Mean line.
        m = float(scores.mean())
        ax.plot([m, m], [y_offset, y_offset + band_height],
                color=color, linewidth=1.6, alpha=0.95)
        # In-band label, anchored at right edge so it doesn't collide with
        # whichever distribution's right tail extends furthest.
        med = float(np.median(scores))
        label = (f"{name}\nn={len(scores):,}, μ={m:+.2f}, med={med:+.2f}")
        ax.text(x_min + 0.015 * (x_max - x_min),
                y_offset + band_height * 0.92,
                label, fontsize=7.5, ha="left", va="top",
                color=color,
                bbox=dict(boxstyle="round,pad=0.2",
                          facecolor="white", edgecolor="none", alpha=0.7))

    # Reference vertical at logit = 0 (model's natural decision boundary
    # under sigmoid; doesn't necessarily match the operating point but
    # gives readers an anchor).
    ax.axvline(0, color="black", linestyle="--", linewidth=0.7, alpha=0.6)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.05, n_cat + 0.05)
    ax.set_xlabel("predicted logit (Connectoformer)")
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.set_title("(b) Predicted-score density by ground-truth category")


def _render_panel_roc(roc_data, ax):
    """Render Panel (b): stratified ROC curves with AUROC in legend."""
    from sklearn.metrics import roc_curve, roc_auc_score
    palette = {
        "all": "#444444",
        "hard_neg (soma KNN)": "#d62728",
        "in_type (same NB)": "#9467bd",
        "arbor overlap": "#2ca02c",
    }
    for name, (scores, labels) in roc_data.items():
        if scores is None or len(scores) == 0:
            continue
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        fpr, tpr, _ = roc_curve(labels, scores)
        try:
            auroc = float(roc_auc_score(labels, scores))
        except ValueError:
            auroc = float("nan")
        color = palette.get(name, None)
        ax.plot(fpr, tpr, color=color, linewidth=1.5,
                label=f"{name}  AUROC={auroc:.3f}")

    ax.plot([0, 1], [0, 1], color="lightgray", linewidth=0.7, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("(b) ROC curves by negative-pair stratification")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_aspect("equal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=False,
                        help="Required unless --from-cache is set.")
    parser.add_argument("--output-dir", default="results/figures/render_connectivity_matrix")
    parser.add_argument("--n-neurons", type=int, default=500,
                        help="N×N test neurons for the matrix panel")
    parser.add_argument("--eval-n-pos", type=int, default=4096)
    parser.add_argument("--eval-n-neg", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-cache", action="store_true",
                        help="Skip GPU eval; reload from output-dir/connectivity_matrix_data.npz "
                             "and just re-render the figure. For local iteration.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.from_cache:
        cache_path = os.path.join(args.output_dir, "connectivity_matrix_data.npz")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"No cache at {cache_path}")
        print(f"Loading cached arrays from {cache_path}")
        d = np.load(cache_path)
        score_matrix = d["score_matrix"]
        matrix_idx = d["matrix_idx"]
        matrix_nb = d["matrix_nb"]
        pos_set = set(map(tuple, d["pos_pairs"].tolist())) if d["pos_pairs"].size else set()
        hard_neg_set = set(map(tuple, d["hard_neg_pairs"].tolist())) if d["hard_neg_pairs"].size else set()
        pos_scores = d["pos_scores"]
        neg_scores = d["neg_scores"]
        soma_hn_scores = d["soma_hn_scores"]
        in_type_scores = d["in_type_scores"]

        roc_data = {
            "all": (np.concatenate([pos_scores, neg_scores]),
                    np.concatenate([np.ones(len(pos_scores)),
                                    np.zeros(len(neg_scores))])),
        }
        if soma_hn_scores.size:
            roc_data["hard_neg (soma KNN)"] = (
                np.concatenate([pos_scores, soma_hn_scores]),
                np.concatenate([np.ones(len(pos_scores)),
                                np.zeros(len(soma_hn_scores))]),
            )
        if in_type_scores.size:
            roc_data["in_type (same NB)"] = (
                np.concatenate([pos_scores, in_type_scores]),
                np.concatenate([np.ones(len(pos_scores)),
                                np.zeros(len(in_type_scores))]),
            )

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(15, 4.6), dpi=200)
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95], wspace=0.30)
        ax_pred = fig.add_subplot(gs[0, 0])
        ax_dist = fig.add_subplot(gs[0, 1])
        ax_roc = fig.add_subplot(gs[0, 2])
        _render_panel_matrix(
            score_matrix, matrix_nb, ax_pred,
            matrix_idx=matrix_idx,
            pos_pairs=pos_set,
            hard_neg_pairs=hard_neg_set)
        _render_panel_score_distributions(roc_data, ax_dist)
        _render_panel_roc(roc_data, ax_roc)
        ax_roc.set_title("(c) ROC by negative-pair stratification")
        fig.tight_layout()
        out_png = os.path.join(args.output_dir, "connectivity_matrix.png")
        fig.savefig(out_png, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_png}")
        return

    # Lazy import — pulls in connectoformer which has Python 3.10+
    # type-hint syntax (str | None). Keeping the import inside main()
    # lets --from-cache run on Python 3.9 for local figure iteration.
    from eval.utils import load_from_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.checkpoint} on {device}")
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    model = bundle["model"]
    cfg = bundle["cfg"]
    dataset = bundle["dataset"]
    conn_target = bundle["conn_target"]

    # ------------------------------------------------------------------
    # Panel (a): pick neurons, encode them, score the N×N matrix
    # ------------------------------------------------------------------
    print(f"Selecting {args.n_neurons} test neurons sorted by NB...")
    matrix_idx, matrix_nb = _select_matrix_neurons(
        conn_target, dataset, args.n_neurons, seed=args.seed)
    print(f"  selected {len(matrix_idx)} neurons across "
          f"{len(np.unique(matrix_nb))} NBs")

    # Encode the union of (matrix_idx ∪ stratified-eval pair indices) so we
    # only encode each neuron once. Stratified eval will sample from the
    # full conn_target — easiest is to encode the FULL test set (typically
    # ~27K neurons; ~30-60s on H100).
    test_idx = np.array(conn_target._test_neuron_indices, dtype=np.int64)
    encode_idx = np.unique(np.concatenate([matrix_idx, test_idx]))
    print(f"Encoding {len(encode_idx)} neurons...")
    import time
    t0 = time.time()
    encoded = _encode_neurons(model, dataset, cfg, device, encode_idx)
    print(f"  encoded in {time.time() - t0:.1f}s")

    # Build a mapping from global dataset index → position in encoded arrays.
    encode_pos = {int(g): i for i, g in enumerate(encode_idx)}

    score_pairs_fn = _build_score_fn(
        model, cfg, encoded, device, global_indices=encode_idx)

    def score_pairs_global(src_global, tgt_global):
        """Score using global dataset indices; remap to encoded positions."""
        src_local = torch.tensor(
            [encode_pos[int(s)] for s in src_global.tolist()],
            dtype=torch.long)
        tgt_local = torch.tensor(
            [encode_pos[int(t)] for t in tgt_global.tolist()],
            dtype=torch.long)
        return score_pairs_fn(src_local, tgt_local)

    # Score the N×N matrix. Skip diagonal (self-pairs aren't meaningful).
    print(f"Scoring {len(matrix_idx)}×{len(matrix_idx)} matrix...")
    t0 = time.time()
    N = len(matrix_idx)
    score_matrix = np.zeros((N, N), dtype=np.float32)
    src_grid, tgt_grid = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    flat_src = matrix_idx[src_grid.flatten()]
    flat_tgt = matrix_idx[tgt_grid.flatten()]
    src_t = torch.from_numpy(flat_src.astype(np.int64))
    tgt_t = torch.from_numpy(flat_tgt.astype(np.int64))
    flat_scores = score_pairs_global(src_t, tgt_t)
    score_matrix = flat_scores.reshape(N, N)
    print(f"  scored {N*N:,} pairs in {time.time() - t0:.1f}s")

    # Pull positive pairs and hard-negative pairs intersecting the matrix.
    pos_set = set()
    pos_lookup = (conn_target._pos_set_directed
                  if getattr(conn_target, "directed", False)
                  else conn_target._pos_set)
    matrix_set = set(int(x) for x in matrix_idx)
    for (a, b) in pos_lookup:
        if a in matrix_set and b in matrix_set:
            pos_set.add((int(a), int(b)))

    # Hard negatives: soma-KNN pairs intersecting the matrix that aren't
    # connected. Use the existing _knn_indices structure.
    hard_neg_set = set()
    knn_indices = getattr(conn_target, "_knn_indices", None)
    if knn_indices is not None:
        for a in matrix_idx:
            a_int = int(a)
            for b in knn_indices[a_int]:
                b_int = int(b)
                if a_int == b_int or b_int not in matrix_set:
                    continue
                key = (a_int, b_int) if cfg.directed else \
                      (min(a_int, b_int), max(a_int, b_int))
                if key in pos_lookup:
                    continue
                hard_neg_set.add((a_int, b_int))

    # ------------------------------------------------------------------
    # Panel (b): stratified ROC curves
    # ------------------------------------------------------------------
    print("Sampling stratified eval pairs...")
    rng = np.random.default_rng(args.seed)

    # All-pairs: random pos vs random neg (existing test-split sampler).
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch(
        args.eval_n_pos, args.eval_n_neg, device=device, split="test")[:4]

    pos_scores = score_pairs_global(pos_src.cpu(), pos_tgt.cpu())
    neg_scores = score_pairs_global(neg_src.cpu(), neg_tgt.cpu())

    # Soma hard-neg.
    hard_neg_pairs = []
    if knn_indices is not None and hasattr(conn_target, "_sample_hard_negatives"):
        partition_set = set(test_idx.tolist())
        hard_neg_pairs = conn_target._sample_hard_negatives(
            args.eval_n_neg, rng, partition_indices_set=partition_set)
    soma_hn_scores = None
    if hard_neg_pairs:
        hn_src = torch.tensor([p[0] for p in hard_neg_pairs], dtype=torch.long)
        hn_tgt = torch.tensor([p[1] for p in hard_neg_pairs], dtype=torch.long)
        soma_hn_scores = score_pairs_global(hn_src, hn_tgt)

    # In-type hard-neg.
    in_type_scores = None
    try:
        from connectoformer.stratified_eval import _sample_in_type_hard_negatives
        directed = getattr(conn_target, "directed", False)
        nb_ids_arr = (dataset.neuroblast_ids.numpy()
                      if hasattr(dataset, "neuroblast_ids") else
                      np.zeros(len(dataset)))
        in_type_pairs = _sample_in_type_hard_negatives(
            nb_ids_arr, knn_indices, pos_lookup, rng,
            n_neg=args.eval_n_neg,
            partition_indices_set=set(test_idx.tolist()),
            directed=directed)
        if len(in_type_pairs) >= 50:
            it_src = torch.tensor([p[0] for p in in_type_pairs], dtype=torch.long)
            it_tgt = torch.tensor([p[1] for p in in_type_pairs], dtype=torch.long)
            in_type_scores = score_pairs_global(it_src, it_tgt)
    except Exception as e:
        print(f"  in_type sampling skipped: {e}")

    # Arbor overlap negatives — borrow trainer's _arbor_overlap_scorer_fn if
    # exposed, else skip. The scorer needs csr_matrix that's not in the
    # checkpoint bundle, so this defaults to None.
    overlap_scores = None

    # Assemble ROC data: each entry is (scores, labels).
    roc_data = {}
    roc_data["all"] = (
        np.concatenate([pos_scores, neg_scores]),
        np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))]),
    )
    if soma_hn_scores is not None:
        roc_data["hard_neg (soma KNN)"] = (
            np.concatenate([pos_scores, soma_hn_scores]),
            np.concatenate([np.ones(len(pos_scores)),
                            np.zeros(len(soma_hn_scores))]),
        )
    if in_type_scores is not None:
        roc_data["in_type (same NB)"] = (
            np.concatenate([pos_scores, in_type_scores]),
            np.concatenate([np.ones(len(pos_scores)),
                            np.zeros(len(in_type_scores))]),
        )
    if overlap_scores is not None:
        roc_data["arbor overlap"] = (
            np.concatenate([pos_scores, overlap_scores]),
            np.concatenate([np.ones(len(pos_scores)),
                            np.zeros(len(overlap_scores))]),
        )

    # ------------------------------------------------------------------
    # Render the 2-panel figure
    # ------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Layout: predicted matrix | per-category score density | ROC curves
    fig = plt.figure(figsize=(15, 4.6), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.95],
                          wspace=0.30)
    ax_pred = fig.add_subplot(gs[0, 0])
    ax_dist = fig.add_subplot(gs[0, 1])
    ax_roc = fig.add_subplot(gs[0, 2])
    _render_panel_matrix(
        score_matrix, matrix_nb, ax_pred,
        matrix_idx=matrix_idx,
        pos_pairs=pos_set,
        hard_neg_pairs=hard_neg_set)
    _render_panel_score_distributions(roc_data, ax_dist)
    _render_panel_roc(roc_data, ax_roc)
    ax_roc.set_title("(c) ROC by negative-pair stratification")
    fig.tight_layout()

    out_png = os.path.join(args.output_dir, "connectivity_matrix.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")

    # Save the raw score matrix and pair score arrays for re-rendering.
    np.savez(os.path.join(args.output_dir, "connectivity_matrix_data.npz"),
             score_matrix=score_matrix,
             matrix_idx=matrix_idx,
             matrix_nb=matrix_nb,
             pos_pairs=np.array(list(pos_set), dtype=np.int64),
             hard_neg_pairs=np.array(list(hard_neg_set), dtype=np.int64),
             pos_scores=pos_scores, neg_scores=neg_scores,
             soma_hn_scores=(soma_hn_scores if soma_hn_scores is not None
                             else np.zeros(0)),
             in_type_scores=(in_type_scores if in_type_scores is not None
                             else np.zeros(0)))
    print(f"Saved {os.path.join(args.output_dir, 'connectivity_matrix_data.npz')}")


if __name__ == "__main__":
    main()
