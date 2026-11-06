"""Side-by-side connectivity matrix comparison across methods.

Each method produces an N×N predicted-score matrix on the same set of
test neurons (sorted by NB). Useful for paper figures showing that
different model classes can have similar AUROC but qualitatively
different prediction patterns — analogous to the population-connectome
reconstruction comparison in Levitis et al. 2024.

Methods supported (--method "Label:kind:value"):
  - analytical:arbor_overlap   — voxel co-occupancy (Peters' rule)
  - analytical:hemilineage     — same-NB → 1, else 0
  - analytical:soma_proximity  — negative soma distance
  - checkpoint:<path/to/best.pt> — any trained model
      Dispatches on cfg: cross_attention_scorer / hybrid_cross_scorer →
      Connectoformer hybrid path; baseline_mode == "mlp_*" → BaselineMLP path.

Outputs:
    <output-dir>/method_comparison.png
    <output-dir>/method_comparison_data.npz
    <output-dir>/<method>_predicted.png
    <output-dir>/<method>_overlay.png
    <output-dir>/<method>_residual.png
    <output-dir>/predicted.png, overlay.png, residual.png for the
        primary checkpoint method, for compatibility with the old
        render_actual_vs_predicted workflow.

Usage:
    python eval/render_method_comparison.py \\
        --checkpoint <path-to-reference-checkpoint> \\
        --output-dir results/figures/method_comparison \\
        --method "Arbor overlap:analytical:arbor_overlap" \\
        --method "MLP combined:checkpoint:results/.../mlp/best.pt" \\
        --method "Connectoformer:checkpoint:results/.../connectoformer/best.pt"

The reference checkpoint determines the dataset and the test/train split.
All methods are evaluated on the SAME N neurons drawn from that split,
so the score matrices are directly comparable.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# =============================================================================
# Scorer factory — maps a method spec to a callable score(src, tgt) -> np.ndarray
# =============================================================================

def _parse_method_spec(s):
    """Parse 'Label:kind:value' into (label, kind, value)."""
    parts = s.split(":", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Method spec must be 'Label:kind:value', got {s!r}")
    label, kind, value = parts
    if kind not in ("analytical", "checkpoint"):
        raise ValueError(f"Method kind must be 'analytical' or 'checkpoint', "
                         f"got {kind!r}")
    return label.strip(), kind.strip(), value.strip()


def _build_analytical_scorer(mode, dataset, conn_target, soma_positions,
                              neuroblast_ids, swc_dir, cache_dir):
    """Return scorer_fn(src, tgt) -> np.ndarray for one of the analytical baselines."""
    if mode == "arbor_overlap":
        from connectoformer.baselines import (
            load_or_build_arbor_overlap_csr, make_arbor_overlap_scorer)
        neuron_ids = list(conn_target.neuron_ids)
        R = 128
        cache_root = cache_dir or "flywire_data"
        cache_path = os.path.join(cache_root, f"arbor_overlap_R{R}.pt")
        csr = load_or_build_arbor_overlap_csr(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            soma_positions_raw=soma_positions,
            grid_resolution=R,
            cache_path=cache_path,
        )
        return make_arbor_overlap_scorer(csr)

    if mode == "hemilineage":
        nb = (neuroblast_ids.cpu().numpy()
              if isinstance(neuroblast_ids, torch.Tensor)
              else np.asarray(neuroblast_ids))

        def scorer(src, tgt):
            s = src.cpu().numpy() if isinstance(src, torch.Tensor) else np.asarray(src)
            t = tgt.cpu().numpy() if isinstance(tgt, torch.Tensor) else np.asarray(tgt)
            return (nb[s] == nb[t]).astype(np.float32)
        return scorer

    if mode == "soma_proximity":
        pos = (soma_positions.cpu().numpy()
               if isinstance(soma_positions, torch.Tensor)
               else np.asarray(soma_positions))

        def scorer(src, tgt):
            s = src.cpu().numpy() if isinstance(src, torch.Tensor) else np.asarray(src)
            t = tgt.cpu().numpy() if isinstance(tgt, torch.Tensor) else np.asarray(tgt)
            return (-np.linalg.norm(pos[s] - pos[t], axis=1)).astype(np.float32)
        return scorer

    raise ValueError(f"Unknown analytical baseline mode: {mode}")


def _build_connectoformer_scorer(model, cfg, dataset, encode_indices, device):
    """Return scorer_fn for a hybrid_cross_scorer (or pure cross_attention) checkpoint.

    The neurons in encode_indices get encoded once; the returned scorer
    accepts global dataset indices and remaps to encoded positions.
    """
    from eval.render_connectivity_matrix import _encode_neurons, _build_score_fn
    encoded = _encode_neurons(model, dataset, cfg, device, encode_indices)
    encode_pos = {int(g): i for i, g in enumerate(encode_indices)}
    score_fn_local = _build_score_fn(
        model, cfg, encoded, device, global_indices=encode_indices)

    def scorer(src, tgt):
        src_local = torch.tensor(
            [encode_pos[int(s)] for s in (
                src.cpu().tolist() if isinstance(src, torch.Tensor) else src)],
            dtype=torch.long)
        tgt_local = torch.tensor(
            [encode_pos[int(t)] for t in (
                tgt.cpu().tolist() if isinstance(tgt, torch.Tensor) else tgt)],
            dtype=torch.long)
        return score_fn_local(src_local, tgt_local)
    return scorer


def _build_mlp_scorer(ckpt_path, dataset, conn_target, device):
    """Return scorer_fn for an MLP-baseline checkpoint.

    The MLP path doesn't go through Connectoformer's encode pipeline —
    it builds features (pooled token stats, summary, etc.) per the
    baseline_mode and scores via a bilinear MLP head.
    """
    from connectoformer.baselines import (
        BaselineMLP, build_baseline_features)
    from eval.utils import load_config_from_checkpoint
    cfg, file_vals, ckpt = load_config_from_checkpoint(ckpt_path)
    mode = getattr(cfg, "baseline_mode", "")

    if (dataset.morpho_features is None
            and mode in ("mlp_morpho", "mlp_morpho_global",
                         "mlp_morpho_nospatial", "mlp_token_stats_morpho")):
        from connectoformer.paths import FLYWIRE_DATA_DIR
        from connectoformer.baselines import extract_morpho_features
        swc_dir = getattr(cfg, "swc_dir", "") or str(
            FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
        cache_dir = getattr(cfg, "cache_dir", "") or str(FLYWIRE_DATA_DIR)
        cache_path = os.path.join(cache_dir, "morpho_summary_features.pt")
        # MLP baselines in final_v3 were trained with the *all-neuron*
        # normalizer (the cached `features` tensor). Passing
        # normalization_indices=None reuses that cache directly and
        # avoids the ~70-min raw-feature rebuild. This also matches
        # the MLP's training distribution exactly — split-clean
        # normalization at eval time would be a train/eval mismatch
        # for these specific checkpoints.
        if os.environ.get("USE_SPLIT_CLEAN_MORPHO_NORM", "0") == "1":
            norm_indices = getattr(
                conn_target, "_train_neuron_indices", None)
        else:
            norm_indices = None
        dataset.morpho_features = extract_morpho_features(
            neuron_ids=list(conn_target.neuron_ids),
            swc_dir=swc_dir,
            cache_path=cache_path,
            k_visible=getattr(cfg, "k_visible", 0),
            normalization_indices=norm_indices,
        )

    state = ckpt["model_state_dict"]
    state = {k.replace("._orig_mod.", "."): v for k, v in state.items()}
    features, nb_ids, continuous_dim, n_neuroblasts = build_baseline_features(
        dataset, mode, device)

    linear_idxs = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith("encoder.") and k.endswith(".weight")
        and k.split(".")[1].isdigit()
    )
    if not linear_idxs:
        raise ValueError(f"Could not infer BaselineMLP architecture from {ckpt_path}")
    hidden_dim = int(state[f"encoder.{linear_idxs[0]}.weight"].shape[0])
    embedding_dim = int(state[f"encoder.{linear_idxs[-1]}.weight"].shape[0])
    n_layers = max(1, len(linear_idxs) - 1)
    scorer_hidden_dim = int(
        state.get("conn_scorer.net.0.weight",
                  torch.empty(getattr(cfg, "scorer_hidden_dim", 128))).shape[0]
    )
    model = BaselineMLP(
        continuous_dim=continuous_dim,
        n_neuroblasts=n_neuroblasts,
        hemi_embed_dim=getattr(cfg, "hemi_embed_dim", 16),
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        scorer_hidden_dim=scorer_hidden_dim,
        n_layers=n_layers,
    ).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"  WARNING: MLP checkpoint loaded with missing={missing[:5]} "
              f"unexpected={unexpected[:5]}")
    model.eval()

    with torch.no_grad():
        nb_in = nb_ids.to(device) if nb_ids is not None else None
        emb = model.encode(features, nb_in)
        src_emb_all, tgt_emb_all = model.conn_scorer(emb)

    def scorer(src, tgt):
        with torch.no_grad():
            sc = model.conn_scorer.score(
                src_emb_all[src.to(device)], tgt_emb_all[tgt.to(device)])
        return sc.detach().cpu().numpy()
    return scorer


# =============================================================================
# Neuron selection + matrix scoring
# =============================================================================

def _select_neurons(conn_target, dataset, n_neurons, seed, mode="uniform"):
    """Pick test neurons via the shared selector (uniform or nb_balanced)."""
    from eval.render_connectivity_matrix import _select_matrix_neurons
    return _select_matrix_neurons(
        conn_target, dataset, n_neurons, seed=seed, mode=mode)


def _score_matrix(scorer, matrix_idx, chunk=4096):
    """Compute N×N predicted-score matrix on a fixed neuron set."""
    N = len(matrix_idx)
    src_grid, tgt_grid = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    flat_src = matrix_idx[src_grid.flatten()]
    flat_tgt = matrix_idx[tgt_grid.flatten()]
    P = len(flat_src)
    out = np.empty(P, dtype=np.float32)
    for s in range(0, P, chunk):
        e = min(s + chunk, P)
        src_t = torch.from_numpy(flat_src[s:e].astype(np.int64))
        tgt_t = torch.from_numpy(flat_tgt[s:e].astype(np.int64))
        out[s:e] = np.asarray(scorer(src_t, tgt_t)).astype(np.float32)
    return out.reshape(N, N)


def _compute_hard_mask(mode, matrix_idx, matrix_nb, conn_target,
                       arbor_matrix=None, knn_k=32, arbor_quantile=0.01):
    """Build (N, N) bool: True for cells that should count as
    'hard candidates' under the chosen mode.

    Modes mirror the paper's hard-negative definitions adapted to a
    matrix-level cell set:

    - ``soma_knn``: cell (i, j) is hard if neuron j is in the K nearest
      somas of neuron i, OR vice versa. K defaults to $32$, matching
      the paper's Hard Neg sampler. Uses ``conn_target._knn_indices``
      built at conn-target construction time (requires
      ``hard_negative_frac > 0`` at load).
    - ``arbor_q``: top fraction of cells by arbor overlap. Requires
      ``arbor_matrix`` to be passed in. Symmetric since arbor overlap
      is symmetric.
    - ``in_nb``: same-neuroblast cells. Symmetric.
    - ``none``: full matrix (no restriction).
    """
    N = len(matrix_idx)
    if mode in (None, "none"):
        return np.ones((N, N), dtype=bool)

    if mode == "soma_knn":
        knn = getattr(conn_target, "_knn_indices", None)
        if knn is None:
            raise RuntimeError(
                "soma_knn mode requires conn_target._knn_indices "
                "(set hard_negative_frac > 0 at load).")
        knn = knn.cpu().numpy() if hasattr(knn, "cpu") else np.asarray(knn)
        # Column-by-column expansion: per row i (global), which targets
        # j (global) are in i's K-NN? Then map back to matrix indices.
        global_to_local = {int(g): l for l, g in enumerate(matrix_idx)}
        hard = np.zeros((N, N), dtype=bool)
        for li, gi in enumerate(matrix_idx):
            row_knn = knn[int(gi), :knn_k]
            for gj in row_knn:
                lj = global_to_local.get(int(gj))
                if lj is not None:
                    hard[li, lj] = True
        # Symmetrize so the visualization is square: a cell is hard if
        # either endpoint flags the other.
        hard = hard | hard.T
        return hard

    if mode == "arbor_q":
        if arbor_matrix is None:
            raise RuntimeError("arbor_q mode requires --method "
                               "containing 'Arbor overlap'.")
        cutoff = float(np.quantile(arbor_matrix, 1.0 - arbor_quantile))
        return arbor_matrix >= cutoff

    if mode == "in_nb":
        nb = np.asarray(matrix_nb)
        return (nb[:, None] == nb[None, :])

    raise ValueError(f"Unknown hard-mode: {mode!r}")


def _ground_truth_mask(conn_target, matrix_idx):
    """Build N×N binary mask of true connections within the matrix subset."""
    N = len(matrix_idx)
    idx_to_local = {int(g): i for i, g in enumerate(matrix_idx)}
    pos_lookup = (conn_target._pos_set_directed
                  if getattr(conn_target, "directed", False)
                  else conn_target._pos_set)
    mask = np.zeros((N, N), dtype=np.float32)
    for (a, b) in pos_lookup:
        if a in idx_to_local and b in idx_to_local:
            mask[idx_to_local[a], idx_to_local[b]] = 1.0
    return mask


# =============================================================================
# Rendering
# =============================================================================

def _auroc(scores_flat, gt_flat):
    """AUROC of flattened predicted scores vs binary ground truth."""
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(gt_flat.astype(int), scores_flat))
    except Exception:
        return float("nan")


def _slugify(label):
    """Filesystem-safe method label."""
    out = []
    for ch in label.lower():
        if ch.isalnum():
            out.append(ch)
        elif out and out[-1] != "_":
            out.append("_")
    return "".join(out).strip("_") or "method"


def _calibrate_logits(logits, p_population, p_train=0.5):
    """Saerens et al. 2002 prior-shift correction (PMID 11747533).

    The model is trained on a balanced 50/50 mixture (p_train) but the
    population rate of positives is p_population <<< 0.5. To recalibrate
    a logit l from train-prior to population-prior we add the difference
    in log-odds: l' = l + logit(p_pop) - logit(p_train).
    With p_train=0.5 the second term is 0, so l' = l + logit(p_pop).
    """
    pop_logit = float(np.log(p_population / (1.0 - p_population)))
    train_logit = float(np.log(p_train / (1.0 - p_train)))
    return logits + (pop_logit - train_logit)


def _logit_to_prob(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def _score_limits(mat, score_kind):
    """Return color limits.

    Calibrated checkpoint scorers (logits already prior-shifted and
    sigmoid-ed) live on [0, 1] — sequential white-to-blue colormap.
    Analytical baselines are arbitrary scores, so percentile scaling is
    more faithful there.
    """
    if score_kind == "prob":
        return 0.0, 1.0

    if score_kind == "logit":
        # Backward-compat: uncalibrated diverging logits centered at 0.
        abs_max = float(max(abs(np.percentile(mat, 1)),
                            abs(np.percentile(mat, 99))))
        if abs_max < 1e-6:
            abs_max = 1.0
        return -abs_max, abs_max

    vmin = float(np.percentile(mat, 2))
    vmax = float(np.percentile(mat, 98))
    if vmin == vmax:
        vmin, vmax = vmin - 1.0, vmax + 1.0
    return vmin, vmax


def _colormap_for(score_kind):
    """Sequential `Greens` for calibrated probabilities (white at 0,
    green at 1 — matches the qualitative look of the ground-truth
    positives panel), `RdBu_r` (diverging) for raw logits and
    analytical scores where there is no natural zero anchor."""
    return "Greens" if score_kind == "prob" else "RdBu_r"


def _nb_boundaries(nb_ids):
    return [i for i in range(1, len(nb_ids)) if nb_ids[i] != nb_ids[i - 1]]


def _draw_nb_structure(ax, nb_ids, line_width=0.3, block_width=1.2):
    from matplotlib.patches import Rectangle

    N = len(nb_ids)
    boundaries = _nb_boundaries(nb_ids)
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
            alpha=0.9, zorder=4))


def _draw_single_panel(matrix, nb_ids, output_path, vmin, vmax,
                       overlay_cells=None, figsize=(6.0, 6.0), dpi=300,
                       overlay_marker_size=10.0, cmap="RdBu_r"):
    """Actual-vs-predicted-style square panel: transparent, no axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax,
              aspect="equal", origin="upper", interpolation="nearest")
    _draw_nb_structure(ax, nb_ids, line_width=0.3, block_width=1.6)

    if overlay_cells:
        rows = [r for r, _ in overlay_cells]
        cols = [c for _, c in overlay_cells]
        ax.scatter(cols, rows, s=overlay_marker_size * 1.65,
                   facecolors="none", edgecolors="white", linewidths=0.8,
                   zorder=5)
        ax.scatter(cols, rows, s=overlay_marker_size, c="#ffd34d",
                   marker="o", edgecolors="black", linewidths=0.35,
                   zorder=6)

    N = matrix.shape[0]
    ax.set_xlim(-0.5, N - 0.5)
    ax.set_ylim(N - 0.5, -0.5)
    ax.axis("off")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight",
                transparent=True, pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {output_path}")


def _export_single_method_panels(methods, gt_mask, nb_ids, output_dir,
                                 primary_idx, figsize=(6.0, 6.0), dpi=300,
                                 overlay_marker_size=10.0):
    """Export predicted/overlay/residual panels for every method.

    The primary method also gets legacy filenames predicted.png,
    overlay.png, residual.png so downstream figure code can replace
    render_actual_vs_predicted without changing paths.
    """
    pos_rows, pos_cols = np.where(gt_mask > 0)
    overlay_cells = list(zip(pos_rows.tolist(), pos_cols.tolist()))

    for i, method in enumerate(methods):
        label = method["label"]
        mat = method["matrix"]
        score_kind = method["score_kind"]
        slug = _slugify(label)
        vmin, vmax = _score_limits(mat, score_kind)
        cmap = _colormap_for(score_kind)

        outputs = [
            (f"{slug}_predicted.png", mat, None),
            (f"{slug}_overlay.png", mat, overlay_cells),
        ]

        row_mean = mat.mean(axis=1, keepdims=True)
        col_mean = mat.mean(axis=0, keepdims=True)
        residual = mat - row_mean - col_mean + float(mat.mean())
        res_max = float(max(abs(np.percentile(residual, 1)),
                            abs(np.percentile(residual, 99))))
        if res_max < 1e-6:
            res_max = 1.0
        outputs.append((f"{slug}_residual.png", residual, overlay_cells))

        for filename, matrix, overlay in outputs:
            is_residual = filename.endswith("_residual.png")
            limits = (-res_max, res_max) if is_residual else (vmin, vmax)
            panel_cmap = "RdBu_r" if is_residual else cmap
            _draw_single_panel(
                matrix, nb_ids, os.path.join(output_dir, filename),
                limits[0], limits[1], overlay_cells=overlay,
                figsize=figsize, dpi=dpi,
                overlay_marker_size=overlay_marker_size,
                cmap=panel_cmap)

        if i == primary_idx:
            legacy = [
                ("predicted.png", mat, None, (vmin, vmax), cmap),
                ("overlay.png", mat, overlay_cells, (vmin, vmax), cmap),
                ("residual.png", residual, overlay_cells,
                 (-res_max, res_max), "RdBu_r"),
            ]
            for filename, matrix, overlay, limits, panel_cmap in legacy:
                _draw_single_panel(
                    matrix, nb_ids, os.path.join(output_dir, filename),
                    limits[0], limits[1], overlay_cells=overlay,
                    figsize=figsize, dpi=dpi,
                    overlay_marker_size=overlay_marker_size,
                    cmap=panel_cmap)


def _render_comparison(matrices, gt_mask, nb_ids, output_dir,
                       eval_mask=None, eval_label=""):
    """Side-by-side panels with shared colorscale + per-panel AUROC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_panels = len(matrices) + 1  # +1 for ground-truth panel
    fig_w = 4.5 * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 4.6), dpi=200)
    if n_panels == 1:
        axes = [axes]

    # NB block boundaries (same on every panel).
    N = len(nb_ids)

    # Flatten ground truth over valid candidate cells only. Self-pairs are
    # not meaningful connectivity candidates, and hard-mode visualizations
    # should report AUROC on the same candidate set used downstream.
    if eval_mask is None:
        eval_mask = np.ones_like(gt_mask, dtype=bool)
    else:
        eval_mask = np.asarray(eval_mask, dtype=bool).copy()
    np.fill_diagonal(eval_mask, False)
    gt_flat = gt_mask[eval_mask]
    pos_rows, pos_cols = np.where((gt_mask > 0) & eval_mask)
    auroc_label = f"AUROC{eval_label}"

    # Ground-truth panel — use a binary mask shown as teal markers.
    ax_gt = axes[0]
    ax_gt.imshow(np.ones_like(gt_mask) * 0.97, cmap="gray", vmin=0, vmax=1,
                 aspect="equal", origin="upper", interpolation="nearest")
    if len(pos_cols) > 0:
        ax_gt.scatter(pos_cols, pos_rows, s=14, c="#0a8a8f", marker="s",
                      edgecolors="black", linewidths=0.25,
                      label=f"true positive (n={len(pos_cols)})")
    _draw_nb_structure(ax_gt, nb_ids)
    ax_gt.set_xlim(-0.5, N - 0.5)
    ax_gt.set_ylim(N - 0.5, -0.5)
    ax_gt.set_xlabel("post (sorted by NB)")
    ax_gt.set_ylabel("pre (sorted by NB)")
    ax_gt.set_title("Ground truth", fontsize=10)

    # Method panels use logit-centered colors for learned scorers and
    # percentile colors for arbitrary analytical scores.
    for ax, method in zip(axes[1:], matrices):
        label = method["label"]
        mat = method["matrix"]
        score_kind = method["score_kind"]
        vmin, vmax = _score_limits(mat, score_kind)
        cmap = _colormap_for(score_kind)
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax,
                       aspect="equal", origin="upper", interpolation="nearest")
        _draw_nb_structure(ax, nb_ids)
        if len(pos_cols) > 0:
            ax.scatter(pos_cols, pos_rows, s=20, facecolors="none",
                       edgecolors="white", linewidths=0.75,
                       alpha=0.95, zorder=5)
            ax.scatter(pos_cols, pos_rows, s=12, c="#ffd34d", marker="o",
                       edgecolors="black", linewidths=0.3,
                       alpha=0.98, zorder=6)
        scores_for_auroc = method.get("matrix_for_auroc", mat)[eval_mask]
        au = _auroc(scores_for_auroc, gt_flat)
        ax.set_title(f"{label}\n{auroc_label} = {au:.3f}", fontsize=10)
        ax.set_xlabel("post (sorted by NB)")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03,
                     label="P(connect)" if score_kind == "prob"
                           else "predicted score")

    fig.tight_layout()
    out_png = os.path.join(output_dir, "method_comparison.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True,
                        help="Reference checkpoint — used to load dataset, "
                             "conn_target, and the test-split partition. All "
                             "methods are scored on the same neurons.")
    parser.add_argument("--method", nargs="+", required=True,
                        help='"Label:kind:value" specs, space-separated. '
                             'kind is "analytical" or "checkpoint". Matches '
                             'the eval orchestrator\'s list-arg convention.')
    parser.add_argument("--output-dir",
                        default="results/figures/method_comparison")
    parser.add_argument("--n-neurons", type=int, default=2000,
                        help="Number of test neurons to score. Default 2000 "
                             "balances statistical reliability for top-k "
                             "retrieval (~4M scored pairs) against compute.")
    parser.add_argument("--selection-mode",
                        choices=["uniform", "nb_balanced"], default="uniform",
                        help="'uniform' (default): unbiased random draw "
                             "from the test set, the right choice for top-k "
                             "comparisons. 'nb_balanced': caps each NB at "
                             "10%% of the budget — produces conspicuous "
                             "block structure at small sample sizes but "
                             "over-credits NB-correlated scorers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-panels", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Also export actual-vs-predicted-style "
                             "predicted/overlay/residual PNGs.")
    parser.add_argument("--figsize", default="6,6",
                        help="comma-separated 'w,h' inches for exported "
                             "single-method panels")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--overlay-marker-size", type=float, default=10.0,
                        help="size in points^2 of actual-positive overlay "
                             "markers in single-method panels")
    parser.add_argument("--calibrate", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Apply Saerens et al. 2002 prior shift "
                             "(PMID 11747533) to logit-kind scorers and "
                             "render as P(connect) on a sequential Greens "
                             "colormap (white at 0, green at 1). Disable "
                             "with --no-calibrate to keep raw logits + "
                             "diverging RdBu_r.")
    parser.add_argument("--p-population", type=float, default=0.0002,
                        help="Population rate of positives "
                             "(default: actual FlyWire connectome density).")
    parser.add_argument("--p-train", type=float, default=0.5,
                        help="Training-mixture rate of positives "
                             "(default: balanced 50/50).")
    parser.add_argument("--topk-curves",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Also generate per-row Top-k retrieval curves "
                             "(Hit@k / Recall@k / Precision@k) and a "
                             "Precision–Recall sweep into "
                             "<output-dir>/topk/.")
    parser.add_argument("--disagreement-analysis",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Also generate pairwise method-disagreement "
                             "figures (Δ rank-percentile matrix, top-K "
                             "set-difference precision curves, and "
                             "TP-attribution bar chart) into "
                             "<output-dir>/disagreement/.")
    parser.add_argument("--disagreement-method-a", default="Connectoformer",
                        help="Label of the rescue-of-interest method "
                             "(default: Connectoformer).")
    parser.add_argument("--disagreement-method-b", default="Arbor overlap",
                        help="Label of the geometric-baseline method "
                             "(default: Arbor overlap).")
    parser.add_argument("--overlap-distribution",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Also generate true vs predicted-positive "
                             "arbor-overlap histograms into "
                             "<output-dir>/overlap_distribution/ — sanity "
                             "checks that real synapses pile up at "
                             "non-zero overlap and tests whether the "
                             "model's top-K predictions sit in the same "
                             "overlap regime.")
    parser.add_argument("--hard-mode",
                        choices=("none", "soma_knn", "arbor_q", "in_nb"),
                        default="none",
                        help="If not 'none', restrict matrix viz / top-K / "
                             "disagreement to a hard-candidate cell subset. "
                             "soma_knn = K nearest somas (paper Hard Neg). "
                             "arbor_q = top quantile by arbor overlap "
                             "(paper Ovlp HN proxy). in_nb = within-NB "
                             "cells.")
    parser.add_argument("--hard-knn-k", type=int, default=32,
                        help="K for soma_knn mode (default 32, "
                             "matching paper Hard Neg).")
    parser.add_argument("--hard-arbor-quantile", type=float, default=0.01,
                        help="Top fraction for arbor_q mode "
                             "(default 0.01 = top 1%%).")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    method_specs = [_parse_method_spec(m) for m in args.method]
    print(f"Methods to compare ({len(method_specs)}):")
    for label, kind, value in method_specs:
        print(f"  - {label} [{kind}] {value}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nLoading reference {args.checkpoint} on {device}")
    from eval.utils import load_from_checkpoint
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    cfg = bundle["cfg"]
    dataset = bundle["dataset"]
    conn_target = bundle["conn_target"]
    soma_raw = bundle.get("soma_positions_raw", None)
    if soma_raw is None and hasattr(dataset, "soma_positions"):
        soma_raw = dataset.soma_positions
    nb_ids_arr = (dataset.neuroblast_ids.cpu().numpy()
                  if hasattr(dataset, "neuroblast_ids") else None)

    matrix_idx, matrix_nb = _select_neurons(
        conn_target, dataset, args.n_neurons, args.seed,
        mode=args.selection_mode)
    print(f"Selected {len(matrix_idx)} test neurons across "
          f"{len(np.unique(matrix_nb))} NBs (mode={args.selection_mode})")

    # Encode shared neuron set for any Connectoformer method (all checkpoints
    # of that kind reuse the same encoding).
    test_idx = np.array(conn_target._test_neuron_indices, dtype=np.int64)
    encode_idx = np.unique(np.concatenate([matrix_idx, test_idx]))

    matrices = []
    for label, kind, value in method_specs:
        print(f"\n=== Scoring '{label}' ({kind}:{value}) ===")
        t0 = time.time()
        if kind == "analytical":
            scorer = _build_analytical_scorer(
                value, dataset, conn_target, soma_raw, nb_ids_arr,
                swc_dir=getattr(cfg, "swc_dir", "") or "flywire_data/sk_lod1_783_healed",
                cache_dir=getattr(cfg, "cache_dir", "") or "flywire_data",
            )
        elif kind == "checkpoint":
            ckpt_cfg, _, ckpt_data = (
                __import__("eval.utils", fromlist=["load_config_from_checkpoint"])
                .load_config_from_checkpoint(value))
            mode = getattr(ckpt_cfg, "baseline_mode", "")
            if mode and mode.startswith("mlp"):
                scorer = _build_mlp_scorer(value, dataset, conn_target, device)
            else:
                # Connectoformer (cross/hybrid). Reload model if it's a
                # different checkpoint than the reference.
                if value == args.checkpoint:
                    method_model = bundle["model"]
                    method_cfg = bundle["cfg"]
                else:
                    sub_bundle = load_from_checkpoint(value, device=device)
                    method_model = sub_bundle["model"]
                    method_cfg = sub_bundle["cfg"]
                scorer = _build_connectoformer_scorer(
                    method_model, method_cfg, dataset, encode_idx, device)
        else:
            raise ValueError(f"Unknown method kind: {kind}")

        mat = _score_matrix(scorer, matrix_idx)
        raw_score_kind = "logit" if kind == "checkpoint" else "score"
        method_entry = {
            "label": label,
            "kind": kind,
            "value": value,
            "score_kind": raw_score_kind,
            "matrix": mat,
        }
        # Saerens et al. 2002 prior shift: convert balanced-train logits
        # into population-prior probabilities. AUROC is invariant under
        # this monotone transform, so we keep the raw logits as
        # `matrix_for_auroc` and replace the displayed matrix with
        # calibrated probabilities.
        if args.calibrate and raw_score_kind == "logit":
            cal_logits = _calibrate_logits(
                mat, args.p_population, args.p_train)
            method_entry["matrix_for_auroc"] = mat
            method_entry["matrix"] = _logit_to_prob(cal_logits)
            method_entry["score_kind"] = "prob"
            method_entry["p_population"] = args.p_population
            method_entry["p_train"] = args.p_train
        matrices.append(method_entry)
        print(f"  scored {len(matrix_idx)*len(matrix_idx):,} pairs "
              f"in {time.time()-t0:.1f}s")
    if args.calibrate:
        pop_logit = float(np.log(args.p_population
                                 / (1.0 - args.p_population)))
        train_logit = float(np.log(args.p_train / (1.0 - args.p_train)))
        print(f"\nPrior shift applied: l' = l + {pop_logit:.3f} - "
              f"{train_logit:.3f} = l + {pop_logit - train_logit:.3f}")

    gt_mask = _ground_truth_mask(conn_target, matrix_idx)

    # Compute the hard-candidate mask (or full-True if --hard-mode none)
    # so we can restrict matrix viz, top-K, and disagreement consistently.
    arbor_matrix_for_mask = None
    for m in matrices:
        if m["label"].lower() == "arbor overlap":
            arbor_matrix_for_mask = m.get("matrix_for_auroc", m["matrix"])
            break
    hard_mask = _compute_hard_mask(
        mode=args.hard_mode,
        matrix_idx=matrix_idx,
        matrix_nb=matrix_nb,
        conn_target=conn_target,
        arbor_matrix=arbor_matrix_for_mask,
        knn_k=args.hard_knn_k,
        arbor_quantile=args.hard_arbor_quantile,
    )
    if args.hard_mode != "none":
        n_hard = int(hard_mask.sum())
        n_tp_in_hard = int(gt_mask[hard_mask].sum())
        print(f"Hard mode '{args.hard_mode}': {n_hard:,} cells in hard "
              f"set ({n_hard / hard_mask.size * 100:.2f}%); "
              f"{n_tp_in_hard}/{int(gt_mask.sum())} TPs inside.")

    comparison_eval_mask = hard_mask if args.hard_mode != "none" else None
    comparison_eval_label = (
        f" ({args.hard_mode})" if args.hard_mode != "none" else "")
    _render_comparison(
        matrices, gt_mask, matrix_nb, args.output_dir,
        eval_mask=comparison_eval_mask,
        eval_label=comparison_eval_label)

    primary_idx = 0
    checkpoint_abs = os.path.abspath(args.checkpoint)
    for i, method in enumerate(matrices):
        if (method["kind"] == "checkpoint"
                and os.path.abspath(method["value"]) == checkpoint_abs):
            primary_idx = i
            break
    else:
        for i, method in enumerate(matrices):
            if method["kind"] == "checkpoint":
                primary_idx = i

    if args.export_panels:
        figw, figh = (float(x) for x in args.figsize.split(","))
        _export_single_method_panels(
            matrices, gt_mask, matrix_nb, args.output_dir,
            primary_idx=primary_idx, figsize=(figw, figh), dpi=args.dpi,
            overlay_marker_size=args.overlay_marker_size)

    # Cache score matrices for offline re-rendering. When calibration is
    # active we also save the raw logits as `matrix_{i}_..._raw_logit` so
    # `render_method_comparison_from_npz.py` can re-shift to a different
    # `p_population` without re-running the full pipeline.
    save_dict = {
        "matrix_idx": matrix_idx,
        "matrix_nb": matrix_nb,
        "gt_mask": gt_mask,
        "hard_mask": hard_mask,
        "hard_mode": np.array(args.hard_mode),
        "hard_knn_k": np.array(args.hard_knn_k),
        "hard_arbor_quantile": np.array(args.hard_arbor_quantile),
        "method_labels": np.array([m["label"] for m in matrices]),
        "method_score_kinds": np.array([m["score_kind"] for m in matrices]),
        "primary_index": np.array(primary_idx, dtype=np.int64),
        "calibrated": np.array(args.calibrate),
        "p_population": np.array(args.p_population),
        "p_train": np.array(args.p_train),
    }
    for i, method in enumerate(matrices):
        slug = _slugify(method["label"])
        save_dict[f"matrix_{i}_{slug}"] = method["matrix"]
        if "matrix_for_auroc" in method:
            save_dict[f"matrix_{i}_{slug}_raw_logit"] = (
                method["matrix_for_auroc"])
    np.savez(os.path.join(args.output_dir, "method_comparison_data.npz"),
             **save_dict)
    print(f"Saved {os.path.join(args.output_dir, 'method_comparison_data.npz')}")

    # Top-k retrieval curves (Hit@k / Recall@k / Precision@k vs k).
    # Operates directly on the matrices in memory — no need to reload
    # the npz that we just wrote. When --hard-mode is set, scores
    # outside the hard set are pushed to -inf so per-row argsort only
    # sees hard candidates; the per-row gt_mask is also restricted so
    # only hard TPs count.
    if args.topk_curves:
        from eval.render_topk_curves_from_npz import (
            _per_row_topk_metrics, _random_baseline,
            _plot_topk_curves, _plot_pr_curves,
        )
        if args.hard_mode != "none":
            scores_for_topk_filter = lambda mat: np.where(
                hard_mask, mat, -np.inf).astype(np.float32)
            gt_for_topk = (gt_mask * hard_mask.astype(gt_mask.dtype))
        else:
            scores_for_topk_filter = lambda mat: mat
            gt_for_topk = gt_mask
        N = len(matrix_idx)
        ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
              if k <= N]
        curves = {}
        for method in matrices:
            label = method["label"]
            scores = method.get("matrix_for_auroc", method["matrix"])
            curves[label] = _per_row_topk_metrics(
                scores_for_topk_filter(scores), gt_for_topk, ks,
                exclude_diagonal=True)
        curves["Random"] = _random_baseline(gt_for_topk, ks)
        topk_dir = os.path.join(args.output_dir, "topk")
        os.makedirs(topk_dir, exist_ok=True)
        topk_title = (f"Per-row top-k retrieval (n={N} test neurons, "
                      f"selection={args.selection_mode}")
        if args.hard_mode != "none":
            topk_title += f", hard-mode={args.hard_mode}"
        topk_title += ")"
        _plot_topk_curves(
            curves, ks,
            os.path.join(topk_dir, "topk_curves.png"),
            title=topk_title,
        )
        _plot_pr_curves(
            curves, ks, os.path.join(topk_dir, "topk_pr_curves.png"))
        topk_save = {"ks": np.array(ks),
                     "method_labels": np.array(list(curves.keys()))}
        for label, m in curves.items():
            slug = _slugify(label)
            for mi, mname in enumerate(["hit", "recall", "precision"]):
                topk_save[f"{slug}_{mname}"] = np.array(
                    [m[k][mi] for k in ks if k in m])
        np.savez(os.path.join(topk_dir, "topk_curves.npz"), **topk_save)
        print(f"Saved {os.path.join(topk_dir, 'topk_curves.npz')}")

    # Pairwise method-disagreement figures (default on). Reuses the same
    # in-memory matrices and ground-truth mask, so no I/O round-trip.
    if args.disagreement_analysis:
        try:
            from eval.render_method_disagreement_from_npz import (
                run_disagreement)
            # Re-open the npz we just wrote so the disagreement script
            # works on the canonical view (calibrated probs + raw logits).
            with np.load(os.path.join(args.output_dir,
                                       "method_comparison_data.npz")) as npz:
                disagreement_dir = os.path.join(
                    args.output_dir, "disagreement")
                run_disagreement(
                    npz=npz,
                    output_dir=disagreement_dir,
                    method_a=args.disagreement_method_a,
                    method_b=args.disagreement_method_b,
                )
        except ValueError as e:
            print(f"Disagreement analysis skipped: {e}")

    # Overlap-distribution histograms (true synapses vs predicted top-K
    # by arbor-overlap bin). Sanity-check that real synapses pile up at
    # non-zero overlap, plus diagnostic of where the model's top-K sits.
    if args.overlap_distribution:
        try:
            from eval.render_overlap_distribution_from_npz import (
                main as _overlap_main)
            sub_args = [
                "--npz", os.path.join(args.output_dir,
                                       "method_comparison_data.npz"),
                "--output-dir", os.path.join(args.output_dir,
                                              "overlap_distribution"),
                "--predicted-method", args.disagreement_method_a,
                "--arbor-method", args.disagreement_method_b,
            ]
            _argv_save = sys.argv
            sys.argv = ["render_overlap_distribution_from_npz.py"] + sub_args
            try:
                _overlap_main()
            finally:
                sys.argv = _argv_save
        except Exception as e:
            print(f"Overlap-distribution analysis skipped: {e}")


if __name__ == "__main__":
    main()
