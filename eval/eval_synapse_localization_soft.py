"""Soft synapse-localization metrics that don't penalize near-miss tokens.

The headline ``loc_auroc`` (per-token BCE on the cross-attention
marginals) is harsh: predicting a synapse on the token *adjacent* to
the labeled one counts as a miss even though the prediction is
biologically correct to within one branch point. This script reports
softer metrics on the same model + same test pairs:

For each connected (positive) test pair we compute pre/post
cross-attention marginals on both neurons. For each pair-side:

- ``hop_to_nearest_syn``: tree-hop distance from the top-1 marginal
  token to the nearest true-synapse-bearing token. Hop = one branch
  point traversed along the parent-token tree. ``0`` = top-1 is
  itself a true-synapse token (matches strict Hit@1).
- ``hit@k`` for ``k ∈ {1, 3, 5, 10}``: any of the top-$k$ marginal
  tokens is a true-synapse token.
- ``within_h_hop`` for ``h ∈ {0, 1, 2, 3}``: top-1 is within $h$ tree
  hops of any true-synapse token.

Aggregate report: median / p10 / p90 of hop distance per side
(pre vs. post), plus hit-rate / within-hop tables.

Usage:
    python eval/eval_synapse_localization_soft.py \\
        --checkpoint <path> \\
        --output-dir results/figures/synapse_loc_soft \\
        --n-pairs 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def _build_adjacency(parent_idx, n_tokens):
    """Convert parent-pointer to undirected adjacency list. O(K)."""
    nbrs = [[] for _ in range(n_tokens)]
    for i in range(n_tokens):
        p = int(parent_idx[i])
        if p >= 0 and p < n_tokens:
            nbrs[i].append(p)
            nbrs[p].append(i)
    return nbrs


def _bfs_single_source(adjacency, source, n_tokens):
    """Tree-hop distances from a single source node. O(K).

    Replaces the previous full (K, K) matrix construction; we only need
    distances FROM the predicted top-1 token, not between all token
    pairs. Per-pair cost drops from O(K²) → O(K), which on K = 2048
    means ~2048× faster per pair-side. The previous all-pairs path was
    why this script was hanging at ~25 sec/pair.
    """
    from collections import deque
    INF = np.iinfo(np.int64).max
    dist = np.full(n_tokens, INF, dtype=np.int64)
    dist[source] = 0
    q = deque([source])
    while q:
        u = q.popleft()
        d = dist[u]
        for v in adjacency[u]:
            if dist[v] == INF:
                dist[v] = d + 1
                q.append(v)
    return dist


def _bfs_multi_source(adjacency, sources, n_tokens):
    """Tree-hop distances from a *set* of source nodes (all at d=0). O(K).

    Used by the shuffle-baseline: we want the min hop from any drawn
    contact node to the nearest true-synapse-bearing token. Single
    multi-source BFS is O(K); doing |labels| separate single-source
    BFSes would be O(|labels|·K).
    """
    from collections import deque
    INF = np.iinfo(np.int64).max
    dist = np.full(n_tokens, INF, dtype=np.int64)
    q = deque()
    for s in sources:
        s = int(s)
        if 0 <= s < n_tokens and dist[s] == INF:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        d = dist[u]
        for v in adjacency[u]:
            if dist[v] == INF:
                dist[v] = d + 1
                q.append(v)
    return dist


def _pair_shuffle_baseline(syn_labels_1d, adjacency, K_eff,
                           contact_indices, R, k, rng):
    """Random-among-contacts null distribution for one pair-side.

    For each of R draws, sample k node indices uniformly from
    ``contact_indices`` (the pair-side nodes whose token-pair distance
    to the partner is ``<= max_token_distance_um``), then compute the
    minimum tree-hop distance from any drawn node to any true-synapse
    token. Default k=1 matches the model headline (top-1 marginal).

    Returns ``(shuffle_hops, n_synapses)`` or ``(None, 0)`` when the
    pair-side has no labels or no contacts.
    """
    syn_idx = np.where(syn_labels_1d > 0)[0]
    syn_idx = syn_idx[syn_idx < K_eff]
    if len(syn_idx) == 0 or len(contact_indices) == 0 or R <= 0:
        return None, int(len(syn_idx))

    label_dists = _bfs_multi_source(adjacency, syn_idx.tolist(), K_eff)
    contact_arr = np.asarray(contact_indices, dtype=np.int64)
    contact_arr = contact_arr[contact_arr < K_eff]
    if len(contact_arr) == 0:
        return None, int(len(syn_idx))

    out = np.empty(R, dtype=np.int64)
    n_c = len(contact_arr)
    replace = k > n_c
    for r in range(R):
        chosen = rng.choice(contact_arr, size=k, replace=replace)
        out[r] = int(label_dists[chosen].min())
    return out, int(len(syn_idx))


def _pair_scatter_data(marginals_1d, syn_labels_1d, adjacency, K_eff,
                       contact_indices, R, rng, k_pred=None, k_shuf=None):
    """Per-true-synapse paired hop distances.

    For each true synapse ``t`` on this pair-side, compute:

      * ``pred_dist[t]`` — min tree-hop from ``t`` to any node in the
        model predicted set (top-``k_pred`` marginals).
      * ``shuf_dist[r, t]`` — min tree-hop from ``t`` to any node in
        shuffle realization ``r`` (``k_shuf`` random draws from
        ``contact_indices``, no replacement).

    Defaults: ``k_pred = |s_ab|`` and ``k_shuf = k_pred`` so the
    prediction and shuffle sets are size-matched to the true-synapse
    count. This is the apples-to-apples paired comparison the scatter
    visualizes.

    Returns ``(pred_dists, shuf_dists, syn_idx)`` shapes ``(n_syn,)``,
    ``(R, n_syn)``, ``(n_syn,)`` — or ``(None, None, None)`` when no
    labels or no contacts are available.
    """
    syn_idx = np.where(syn_labels_1d > 0)[0]
    syn_idx = syn_idx[syn_idx < K_eff]
    if len(syn_idx) == 0 or len(contact_indices) == 0 or R <= 0:
        return None, None, None

    contact_arr = np.asarray(contact_indices, dtype=np.int64)
    contact_arr = contact_arr[contact_arr < K_eff]
    if len(contact_arr) == 0:
        return None, None, None

    finite_marg = marginals_1d[:K_eff]
    if not np.isfinite(finite_marg).any():
        return None, None, None

    n_syn = int(len(syn_idx))
    if k_pred is None:
        k_pred = n_syn
    if k_shuf is None:
        k_shuf = k_pred
    k_pred = max(int(k_pred), 1)
    k_shuf = max(int(k_shuf), 1)

    order = np.argsort(-finite_marg)
    pred_set = order[:k_pred].tolist()
    dist_pred = _bfs_multi_source(adjacency, pred_set, K_eff)
    pred_dists = dist_pred[syn_idx].astype(np.int64)

    shuf_dists = np.empty((R, n_syn), dtype=np.int64)
    n_c = len(contact_arr)
    replace = k_shuf > n_c
    for r in range(R):
        chosen = rng.choice(contact_arr, size=k_shuf, replace=replace)
        d = _bfs_multi_source(adjacency, chosen.tolist(), K_eff)
        shuf_dists[r] = d[syn_idx]

    return pred_dists, shuf_dists, syn_idx


def _get_parent_idx(dataset, neuron_idx, K):
    """Return ``parent_token_idx`` for ``neuron_idx``, truncated to K
    valid tokens. Handles both varlen and fixed-length datasets."""
    if (getattr(dataset, "is_varlen", False)
            and getattr(dataset, "_varlen_parent_token_idx", None) is not None):
        p = dataset._varlen_parent_token_idx[neuron_idx]
        return p.numpy() if torch.is_tensor(p) else np.asarray(p)
    if hasattr(dataset, "parent_token_idx"):
        p = dataset.parent_token_idx[neuron_idx, :K]
        return p.numpy() if torch.is_tensor(p) else np.asarray(p)
    return np.full(K, -1, dtype=np.int64)


def _per_side_metrics(marginals_1d, syn_labels_1d, adjacency, K_eff,
                      top_k_max=10):
    """Compute hop / hit / within-h metrics for one pair-side.

    ``adjacency`` is a per-neuron-cached list-of-lists; we BFS from the
    top-1 marginal token only (single-source) — orders of magnitude
    cheaper than the full all-pairs distance matrix the prior version
    built per call.
    """
    syn_idx = np.where(syn_labels_1d > 0)[0]
    syn_idx = syn_idx[syn_idx < K_eff]
    if len(syn_idx) == 0:
        return None
    if K_eff <= 0 or not np.isfinite(marginals_1d[:K_eff]).any():
        return None

    marg = marginals_1d[:K_eff]
    order = np.argsort(-marg)
    top1 = int(order[0])
    dist_from_top1 = _bfs_single_source(adjacency, top1, K_eff)
    finite = dist_from_top1[syn_idx]
    finite = finite[finite < np.iinfo(np.int64).max]
    if len(finite) == 0:
        return None
    hop_to_nearest = int(finite.min())

    out = {
        "hop_to_nearest": hop_to_nearest,
        "n_syn_tokens": int(len(syn_idx)),
        "K_eff": K_eff,
    }
    syn_set = set(syn_idx.tolist())
    for k in (1, 3, 5, 10):
        if k > top_k_max or k > K_eff:
            continue
        topk_set = set(order[:k].tolist())
        out[f"hit@{k}"] = int(bool(topk_set & syn_set))
    for h in (0, 1, 2, 3):
        out[f"within_{h}_hop"] = int(hop_to_nearest <= h)
    return out


def _aggregate(per_side_records):
    """Aggregate over a list of per-side metric dicts (already
    None-filtered). Returns medians / percentiles / fractions."""
    hops = np.array([r["hop_to_nearest"] for r in per_side_records],
                    dtype=np.int64)
    out = {
        "n_sides": int(len(per_side_records)),
        "hop_median": float(np.median(hops)),
        "hop_p10": float(np.percentile(hops, 10)),
        "hop_p90": float(np.percentile(hops, 90)),
        "hop_mean": float(hops.mean()),
    }
    for k in (1, 3, 5, 10):
        key = f"hit@{k}"
        vals = [r[key] for r in per_side_records if key in r]
        if vals:
            out[key] = float(np.mean(vals))
    for h in (0, 1, 2, 3):
        key = f"within_{h}_hop"
        vals = [r[key] for r in per_side_records if key in r]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def _aggregate_shuffle(records):
    """Aggregate shuffle-baseline records across pair-sides.

    Each record has ``model_hop`` (int) and ``shuffle_hops`` (list of R
    ints, drawn from the random-within-contacts null). Returns:

      - ``model_hop_*`` / ``shuffle_hop_*``: median/mean/p10/p90 of the
        two distributions (model = one value per pair-side, shuffle =
        all R*N pooled).
      - ``mean_pair_percentile``: per-pair percentile rank of the
        model hop in its own pair's null (mid-rank on ties).
        ``1.0`` = model strictly better than every shuffle draw.
      - ``frac_model_below_median_shuffle``: fraction of pair-sides
        where model hop < its pair's median shuffle hop.
      - ``within_h_hop_model`` / ``within_h_hop_shuffle``: matched
        relaxation table for h ∈ {0,1,2,3}.
    """
    if not records:
        return {}
    model_hops = np.array([r["model_hop"] for r in records],
                          dtype=np.int64)
    shuffle_pool = np.concatenate([
        np.asarray(r["shuffle_hops"], dtype=np.int64) for r in records])

    pair_pcts = np.empty(len(records), dtype=np.float64)
    pair_below = np.empty(len(records), dtype=np.int64)
    for i, r in enumerate(records):
        sh = np.asarray(r["shuffle_hops"], dtype=np.int64)
        m = int(r["model_hop"])
        pair_pcts[i] = (np.sum(sh > m) + 0.5 * np.sum(sh == m)) / len(sh)
        pair_below[i] = int(m < float(np.median(sh)))

    out = {
        "n_sides": int(len(records)),
        "model_hop_median": float(np.median(model_hops)),
        "model_hop_mean": float(model_hops.mean()),
        "shuffle_hop_median": float(np.median(shuffle_pool)),
        "shuffle_hop_mean": float(shuffle_pool.mean()),
        "shuffle_hop_p10": float(np.percentile(shuffle_pool, 10)),
        "shuffle_hop_p90": float(np.percentile(shuffle_pool, 90)),
        "mean_pair_percentile": float(pair_pcts.mean()),
        "frac_model_below_median_shuffle": float(pair_below.mean()),
    }
    for h in (0, 1, 2, 3):
        out[f"within_{h}_hop_model"] = float((model_hops <= h).mean())
        out[f"within_{h}_hop_shuffle"] = float((shuffle_pool <= h).mean())
    return out


def _aggregate_scatter(records):
    """Pool per-true-synapse paired hop distances across pair-sides.

    Each record has ``pred_dists`` (n_syn,) and ``shuf_dists_med``
    (n_syn,) where the latter is the per-synapse median over the R
    shuffle realizations. Returns a dict with the pooled scatter arrays
    plus headline stats:

      * ``frac_below_diag`` — fraction of true synapses where the model
        is *strictly* closer than the median shuffle (x < y).
      * ``frac_tie`` — fraction with x == y.
      * ``median_gap`` — median(y - x); positive ⇒ model closer overall.
      * ``mean_pred`` / ``mean_shuf`` — mean per-synapse hops.
    """
    if not records:
        return {}, np.zeros(0), np.zeros(0)
    x = np.concatenate([np.asarray(r["pred_dists"], dtype=np.int64)
                        for r in records])
    y = np.concatenate([np.asarray(r["shuf_dists_med"], dtype=np.float64)
                        for r in records])
    n = len(x)
    if n == 0:
        return {}, x, y
    below = float(np.mean(x < y))
    tie = float(np.mean(x == y))
    gap = float(np.median(y - x))
    out = {
        "n_synapses": int(n),
        "n_pair_sides": int(len(records)),
        "frac_below_diag": below,
        "frac_above_diag": float(np.mean(x > y)),
        "frac_tie": tie,
        "median_gap": gap,
        "mean_pred": float(x.mean()),
        "mean_shuf_med": float(y.mean()),
        "median_pred": float(np.median(x)),
        "median_shuf_med": float(np.median(y)),
    }
    return out, x, y


def _expand_scatter_with_meta(records, color_field):
    """Expand per-pair-side records into per-true-synapse arrays.

    Returns ``(x, y, cats)`` where ``x``/``y`` are pred / median-shuffle
    hops and ``cats`` is the per-synapse value of ``color_field`` from
    the side's own neuron (``self_nb`` / ``self_nt`` etc.). All true
    synapses on a pair-side share the same category value (it's a
    per-neuron attribute).
    """
    if not records:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    xs, ys, cs = [], [], []
    for r in records:
        if "pred_dists" not in r or "shuf_dists_med" not in r:
            continue
        pd = np.asarray(r["pred_dists"], dtype=np.int64)
        sd = np.asarray(r["shuf_dists_med"], dtype=np.float64)
        cat = int(r.get(color_field, -1))
        n_syn = len(pd)
        if n_syn == 0 or len(sd) != n_syn:
            continue
        xs.append(pd)
        ys.append(sd)
        cs.append(np.full(n_syn, cat, dtype=np.int64))
    if not xs:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cs)


def _plot_paired_scatter(pre_records, post_records, output_path, dpi=200,
                         color_field="self_nb", color_label="neuroblast",
                         top_n_cats=12):
    """True scatter (one dot per true synapse): x = hop to nearest model
    prediction, y = hop to nearest shuffled prediction (median over R
    shuffles).

    Each dot is colored by the per-neuron categorical value of
    ``color_field`` (default = ``self_nb``, the side's own neuroblast
    group). The ``top_n_cats`` largest categories get distinct colors;
    the remainder are pooled into 'other' (gray) and drawn first so
    bright categories sit on top.

    The full per-synapse arrays + metadata are also saved to a sidecar
    npz so you can re-color externally without rerunning the eval.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), dpi=dpi)
    palette = plt.get_cmap("tab20").colors
    rng = np.random.default_rng(0)

    for ax, recs, title in [
        (axes[0], pre_records, "Pre-side (neuron A)"),
        (axes[1], post_records, "Post-side (neuron B)"),
    ]:
        agg, _, _ = _aggregate_scatter(recs)
        x, y, cats = _expand_scatter_with_meta(recs, color_field)
        if x.size == 0:
            ax.text(0.5, 0.5, "no scatter data",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        # Jitter integer points so identical (x,y) dots fan out.
        jx = x + rng.uniform(-0.3, 0.3, size=x.size)
        jy = y + rng.uniform(-0.3, 0.3, size=y.size)
        max_v = float(max(np.max(x), np.max(y), 5))

        # Pick top-N categories by frequency; lump the rest into 'other'.
        unique, counts = np.unique(cats, return_counts=True)
        order = np.argsort(-counts)
        top_cats = unique[order[:top_n_cats]]
        is_other = ~np.isin(cats, top_cats)
        if is_other.any():
            ax.scatter(jx[is_other], jy[is_other], s=8, color="#cccccc",
                       alpha=0.35, edgecolor="none",
                       label=f"other (n={int(is_other.sum())})")
        for i, c in enumerate(top_cats):
            m = cats == c
            if not m.any():
                continue
            ax.scatter(jx[m], jy[m], s=12,
                       color=palette[i % len(palette)],
                       alpha=0.65, edgecolor="none",
                       label=f"{color_label} {int(c)} (n={int(m.sum())})")

        ax.plot([0, max_v], [0, max_v], color="#222", linestyle="--",
                linewidth=1.0, label="y = x (no skill)")
        ax.set_xlim(-0.5, max_v + 0.5)
        ax.set_ylim(-0.5, max_v + 0.5)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("hop: true synapse → nearest model prediction")
        ax.set_ylabel("hop: true synapse → nearest shuffled prediction")
        ax.set_title(
            f"{title}  |  x<y: {agg['frac_below_diag']:.2f}  "
            f"x>y: {agg['frac_above_diag']:.2f}  "
            f"med(y-x): {agg['median_gap']:+.1f}  "
            f"(n={agg['n_synapses']})", fontsize=9)
        ax.legend(loc="upper left", frameon=False, fontsize=6, ncol=2)
        ax.grid(True, alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _save_scatter_npz(pre_records, post_records, output_path):
    """Save per-true-synapse scatter arrays + per-neuron metadata so the
    figure can be recolored externally without rerunning the eval."""
    def _stack(recs):
        xs, ys, src, tgt, snb, pnb, snt, pnt = [], [], [], [], [], [], [], []
        for r in recs:
            if "pred_dists" not in r or "shuf_dists_med" not in r:
                continue
            pd = np.asarray(r["pred_dists"], dtype=np.int64)
            sd = np.asarray(r["shuf_dists_med"], dtype=np.float64)
            n = len(pd)
            if n == 0 or len(sd) != n:
                continue
            xs.append(pd); ys.append(sd)
            src.append(np.full(n, r.get("src_idx", -1), dtype=np.int64))
            tgt.append(np.full(n, r.get("tgt_idx", -1), dtype=np.int64))
            snb.append(np.full(n, r.get("self_nb", -1), dtype=np.int64))
            pnb.append(np.full(n, r.get("partner_nb", -1), dtype=np.int64))
            snt.append(np.full(n, r.get("self_nt", -1), dtype=np.int64))
            pnt.append(np.full(n, r.get("partner_nt", -1), dtype=np.int64))
        if not xs:
            empty = np.zeros(0, dtype=np.int64)
            return (empty.astype(np.int64), empty.astype(np.float64),
                    empty, empty, empty, empty, empty, empty)
        return (np.concatenate(xs), np.concatenate(ys),
                np.concatenate(src), np.concatenate(tgt),
                np.concatenate(snb), np.concatenate(pnb),
                np.concatenate(snt), np.concatenate(pnt))

    pre = _stack(pre_records)
    post = _stack(post_records)
    np.savez(
        output_path,
        pre_x=pre[0], pre_y=pre[1], pre_src=pre[2], pre_tgt=pre[3],
        pre_self_nb=pre[4], pre_partner_nb=pre[5],
        pre_self_nt=pre[6], pre_partner_nt=pre[7],
        post_x=post[0], post_y=post[1], post_src=post[2], post_tgt=post[3],
        post_self_nb=post[4], post_partner_nb=post[5],
        post_self_nt=post[6], post_partner_nt=post[7],
    )
    print(f"Saved {output_path}")


def _plot_model_vs_shuffle(pre_records, post_records, output_path, dpi=200):
    """Side-by-side model vs random-within-contacts hop histograms.

    Layout: 2 rows (pre, post) x 2 cols (model, shuffle). Same bins and
    y-axis per row so the two panels are directly comparable. Each
    panel shows its own median and the partner's median as a reference
    line, plus the headline gap stats in the row title.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=dpi,
                             sharex="row", sharey="row")
    rows = [
        (axes[0], pre_records, "Pre-side (neuron A)", "#2563eb"),
        (axes[1], post_records, "Post-side (neuron B)", "#4c8d3f"),
    ]
    for (ax_pair, recs, title, model_color) in rows:
        ax_model, ax_shuffle = ax_pair[0], ax_pair[1]
        if not recs:
            for a in (ax_model, ax_shuffle):
                a.text(0.5, 0.5, "no shuffle data",
                       ha="center", va="center", transform=a.transAxes)
            ax_model.set_title(f"{title} — model")
            ax_shuffle.set_title(f"{title} — shuffle")
            continue
        model_hops = np.array([r["model_hop"] for r in recs],
                              dtype=np.int64)
        shuffle_pool = np.concatenate([
            np.asarray(r["shuffle_hops"], dtype=np.int64) for r in recs])
        max_h = int(max(model_hops.max(), shuffle_pool.max(), 5))
        bins = np.arange(0, max_h + 2) - 0.5
        m_med = float(np.median(model_hops))
        s_med = float(np.median(shuffle_pool))

        below = float(np.mean([
            int(r["model_hop"] < float(np.median(r["shuffle_hops"])))
            for r in recs]))
        pct = float(np.mean([
            (np.sum(np.asarray(r["shuffle_hops"]) > r["model_hop"])
             + 0.5 * np.sum(np.asarray(r["shuffle_hops"]) == r["model_hop"]))
            / len(r["shuffle_hops"]) for r in recs]))

        ax_model.hist(model_hops, bins=bins, color=model_color, alpha=0.85,
                      edgecolor="black", density=True)
        ax_model.axvline(m_med, color="black", linestyle="--", linewidth=1.0,
                         label=f"model med={m_med:.1f}")
        ax_model.axvline(s_med, color="#888888", linestyle=":", linewidth=1.0,
                         label=f"shuffle med={s_med:.1f}")
        ax_model.set_title(
            f"{title} — model top-1  (n={len(model_hops)})", fontsize=10)
        ax_model.set_ylabel("density")
        ax_model.legend(loc="upper right", frameon=False, fontsize=8)
        ax_model.grid(True, alpha=0.25, linewidth=0.5)

        ax_shuffle.hist(shuffle_pool, bins=bins, color="#999999", alpha=0.85,
                        edgecolor="black", density=True)
        ax_shuffle.axvline(s_med, color="black", linestyle="--", linewidth=1.0,
                           label=f"shuffle med={s_med:.1f}")
        ax_shuffle.axvline(m_med, color=model_color, linestyle=":",
                           linewidth=1.0, label=f"model med={m_med:.1f}")
        ax_shuffle.set_title(
            f"{title} — shuffle (random ∈ contacts, n={len(shuffle_pool)})  |"
            f"  model<shuffle: {below:.2f}  rank: {pct:.2f}",
            fontsize=10)
        ax_shuffle.legend(loc="upper right", frameon=False, fontsize=8)
        ax_shuffle.grid(True, alpha=0.25, linewidth=0.5)

        # Bottom-row x-label only.
        ax_shuffle.set_xlabel(
            "hop distance to nearest true-synapse token")
        ax_model.set_xlabel(
            "hop distance to nearest true-synapse token")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _plot_hop_histograms(pre_recs, post_recs, output_path, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=dpi)
    for ax, recs, title, color in [
        (axes[0], pre_recs, "Pre-side (neuron A)", "#2563eb"),
        (axes[1], post_recs, "Post-side (neuron B)", "#4c8d3f"),
    ]:
        if not recs:
            ax.text(0.5, 0.5, "no labeled synapses",
                    ha="center", va="center", transform=ax.transAxes)
            continue
        hops = [r["hop_to_nearest"] for r in recs]
        max_h = max(max(hops), 5)
        bins = np.arange(0, max_h + 2) - 0.5
        ax.hist(hops, bins=bins, color=color, alpha=0.85, edgecolor="black")
        med = float(np.median(hops))
        p90 = float(np.percentile(hops, 90))
        ax.axvline(med, color="black", linestyle="--", linewidth=1.0,
                   label=f"median = {med:.0f}")
        ax.axvline(p90, color="gray", linestyle=":", linewidth=1.0,
                   label=f"p90 = {p90:.0f}")
        ax.set_xlabel("hop distance to nearest true-synapse token")
        ax.set_ylabel("# pair-sides")
        ax.set_title(f"{title} (n={len(recs)})", fontsize=11)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
        ax.grid(True, alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _plot_relaxation_bars(pre_agg, post_agg, output_path, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["hit@1", "hit@3", "hit@5", "hit@10",
               "within_0_hop", "within_1_hop", "within_2_hop",
               "within_3_hop"]
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=dpi)
    x = np.arange(len(metrics))
    w = 0.4
    pre = [pre_agg.get(m, np.nan) for m in metrics]
    post = [post_agg.get(m, np.nan) for m in metrics]
    ax.bar(x - w / 2, pre, w, color="#2563eb", label="Pre-side")
    ax.bar(x + w / 2, post, w, color="#4c8d3f", label="Post-side")
    for xi, p, q in zip(x, pre, post):
        if not np.isnan(p):
            ax.annotate(f"{p:.2f}", (xi - w / 2, p), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8)
        if not np.isnan(q):
            ax.annotate(f"{q:.2f}", (xi + w / 2, q), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of pair-sides")
    ax.set_title("Soft synapse-localization metrics — strict to relaxed",
                 fontsize=11)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir",
                        default="results/figures/synapse_loc_soft")
    parser.add_argument("--n-pairs", type=int, default=1000,
                        help="Test positive pairs to evaluate.")
    parser.add_argument("--encode-chunk-size", type=int, default=32,
                        help="Encode this many neurons at a time on the "
                             "GPU. Hidden states are then offloaded to "
                             "CPU and pulled back per-pair during "
                             "scoring. Lower if you OOM on the encode "
                             "pass.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("test", "train"), default="test",
                        help="Which connectivity split to sample positive "
                             "pairs from. 'train' is useful for asking "
                             "whether the model can localize within the "
                             "contact set on data it was trained on.")
    parser.add_argument("--scatter-top-cats", type=int, default=12,
                        help="Number of largest neuroblast / NT categories "
                             "to color individually in the scatter plot. "
                             "Remaining categories collapse to 'other' "
                             "(gray).")
    parser.add_argument("--max-token-distance-um", type=float, default=0.0,
                        help="If >0, mask cells (i, j) of the cross-attn "
                             "sim matrix where |pos_a[i] - pos_b[j]| > X "
                             "µm before computing marginals. Hard "
                             "physical-infeasibility post-hoc constraint "
                             "(synapses can't form between branches that "
                             "far apart). Typical value: 5.0 µm.")
    parser.add_argument("--mask-zero-arbor",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="Skip pairs where the global arbor-overlap "
                             "score is 0 (no voxel co-occupancy = no "
                             "biological possibility of contact). "
                             "Loads the precomputed CSR cache.")
    parser.add_argument("--shuffle-baseline-R", type=int, default=50,
                        help="Per pair-side, draw R random nodes from the "
                             "close-contact set (defined by "
                             "--max-token-distance-um) and compute the hop "
                             "distance from each to the nearest true-synapse "
                             "token. Builds a contact-restricted null and "
                             "reports the model's percentile rank against it. "
                             "Set 0 to disable. Requires "
                             "--max-token-distance-um > 0.")
    parser.add_argument("--shuffle-baseline-k", type=int, default=1,
                        help="How many nodes to draw per shuffle. Default 1 "
                             "matches the model's top-1 marginal headline.")
    parser.add_argument("--unit-divisor", type=float, default=1000.0,
                        help="Divide raw soma-centered position units "
                             "by this to get microns. FlyWire SWCs are "
                             "in nm so default 1000.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.checkpoint} on {device}")

    from eval.utils import load_from_checkpoint
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    cfg = bundle["cfg"]
    model = bundle["model"]
    dataset = bundle["dataset"]
    conn_target = bundle["conn_target"]

    if not getattr(cfg, "cross_attention_scorer", False) or model.cross_scorer is None:
        print("Checkpoint has no cross-attention scorer; "
              "soft-localization metrics require per-token marginals. "
              "Exiting.")
        return

    model.eval()

    # Sample test positive pairs.
    pos_src, pos_tgt, _, _ = conn_target.sample_batch(
        args.n_pairs, args.n_pairs, device=device, split=args.split)
    pos_src, pos_tgt = pos_src[:args.n_pairs], pos_tgt[:args.n_pairs]
    n_pairs = len(pos_src)
    print(f"Evaluating {n_pairs} {args.split}-split positive pairs")

    all_idx = torch.unique(torch.cat([pos_src, pos_tgt]))
    from connectoformer.visualization import _build_batch

    # Encode in chunks; offload hidden states to CPU between chunks so
    # we don't pay O(n_neurons * K_max * H) GPU memory for the whole
    # set at once. The big encoder forward (qkv_proj on the full batch)
    # was the OOM site at chunk_size = len(all_idx).
    encoded_h = {}      # global_idx -> (K_max_in_chunk, H) on CPU
    encoded_mask = {}   # global_idx -> (K_max_in_chunk,) on CPU
    chunk_size = max(1, int(args.encode_chunk_size))
    n_chunks = (len(all_idx) + chunk_size - 1) // chunk_size
    print(f"Encoding {len(all_idx)} unique neurons in {n_chunks} "
          f"chunks of {chunk_size}", flush=True)
    import time as _time
    encode_start = _time.time()
    for chunk_idx_id, ci in enumerate(range(0, len(all_idx), chunk_size)):
        t0 = _time.time()
        chunk_idx = all_idx[ci:ci + chunk_size]
        batch_c = _build_batch(dataset, chunk_idx, device)
        with torch.no_grad():
            h_c, mask_c = model._encode_hidden_states(batch_c)
        h_c = h_c.detach().cpu()
        mask_c = mask_c.detach().cpu()
        for i, gi in enumerate(chunk_idx.tolist()):
            encoded_h[gi] = h_c[i]
            encoded_mask[gi] = mask_c[i]
        del h_c, mask_c, batch_c
        if device.type == "cuda":
            torch.cuda.empty_cache()
        dt = _time.time() - t0
        # Print every chunk for the first 3, then every 5th, so logs
        # don't blow up but we always have a heartbeat.
        if (chunk_idx_id < 3 or chunk_idx_id % 5 == 0
                or chunk_idx_id == n_chunks - 1):
            elapsed = _time.time() - encode_start
            avg = elapsed / (chunk_idx_id + 1)
            eta = avg * (n_chunks - chunk_idx_id - 1)
            print(f"  chunk {chunk_idx_id + 1}/{n_chunks}: "
                  f"{dt:.1f}s  (avg {avg:.1f}s, eta {eta:.0f}s)",
                  flush=True)
    print(f"Encoding done in {_time.time() - encode_start:.1f}s",
          flush=True)
    temperature = model.cross_scorer.log_temperature.exp()

    # Synapse labels.
    from connectoformer.synapse_node_labels import (
        load_evaluation_synapse_cache, lookup_pair_node_labels)
    syn_cache = load_evaluation_synapse_cache(cfg, dataset, conn_target.neuron_ids)

    # Build neuron-level caches: adjacency lists from parent_token_idx
    # (one BFS-prep per neuron, reused across pairs) and absolute
    # token positions for the optional distance-mask filter.
    soma_positions_np = (dataset.soma_positions.cpu().numpy()
                         if torch.is_tensor(dataset.soma_positions)
                         else np.asarray(dataset.soma_positions))

    # Per-neuron categorical metadata for scatter coloring. Both are
    # optional — the eval still runs if either is absent (color falls
    # back to a single tone).
    nb_arr = None
    if hasattr(dataset, "neuroblast_ids") and dataset.neuroblast_ids is not None:
        nb_arr = (dataset.neuroblast_ids.cpu().numpy()
                  if torch.is_tensor(dataset.neuroblast_ids)
                  else np.asarray(dataset.neuroblast_ids))
    nt_arr = None
    if hasattr(dataset, "nt_probs") and dataset.nt_probs is not None:
        ntp = (dataset.nt_probs.cpu().numpy()
               if torch.is_tensor(dataset.nt_probs)
               else np.asarray(dataset.nt_probs))
        nt_arr = ntp.argmax(axis=-1).astype(np.int64)
    adjacency_cache: dict = {}
    token_pos_cache: dict = {}

    def _adjacency_for(neuron_idx, K_eff):
        if neuron_idx not in adjacency_cache:
            parent = _get_parent_idx(dataset, neuron_idx, K_eff)
            adjacency_cache[neuron_idx] = _build_adjacency(
                parent[:K_eff], K_eff)
        return adjacency_cache[neuron_idx]

    def _abs_token_positions_for(neuron_idx, K_eff):
        if neuron_idx in token_pos_cache:
            return token_pos_cache[neuron_idx]
        # Re-use the helper from the contact-distance eval.
        from eval.eval_synapse_contact_distances import (
            _token_positions_for_neuron)
        local = _token_positions_for_neuron(dataset, neuron_idx, K_eff)
        absolute = (local + soma_positions_np[neuron_idx][None, :]
                    ) / args.unit_divisor
        token_pos_cache[neuron_idx] = absolute
        return absolute

    arbor_lookup_fn = None
    if args.mask_zero_arbor:
        from connectoformer.baselines import (
            load_or_build_arbor_overlap_csr,
            make_arbor_overlap_scorer)
        from connectoformer.paths import FLYWIRE_DATA_DIR
        cache_dir = (getattr(cfg, "cache_dir", None)
                     or str(FLYWIRE_DATA_DIR))
        cache_path = os.path.join(cache_dir, "arbor_overlap_R128.pt")
        print(f"Loading arbor CSR for zero-arbor mask: {cache_path}",
              flush=True)
        csr = load_or_build_arbor_overlap_csr(
            neuron_ids=list(conn_target.neuron_ids),
            swc_dir=getattr(cfg, "swc_dir", None) or str(
                FLYWIRE_DATA_DIR / "sk_lod1_783_healed"),
            soma_positions_raw=dataset.soma_positions,
            grid_resolution=128,
            cache_path=cache_path,
            n_workers=4,
        )
        arbor_lookup_fn = make_arbor_overlap_scorer(csr)

    # We track up to two parallel result streams: ``raw`` (no
    # constraints; preserves the original eval) and ``constrained``
    # (after applying --max-token-distance-um and/or --mask-zero-arbor).
    # If neither flag is on, only ``raw`` is populated.
    have_constraints = (args.max_token_distance_um > 0
                        or args.mask_zero_arbor)
    pre_recs_raw, post_recs_raw = [], []
    pre_recs_con, post_recs_con = [], []
    # Random-within-contacts shuffle baseline: per pair-side, we draw R
    # random nodes from the close-contact set and store the resulting
    # hop distribution alongside the model's top-1 hop. Aggregated at
    # the end into a paired comparison and overlaid histogram. Only
    # populated when --max-token-distance-um > 0 (the contact set c_ab
    # is undefined otherwise).
    pre_recs_shuf, post_recs_shuf = [], []
    shuffle_enabled = (args.shuffle_baseline_R > 0
                       and args.max_token_distance_um > 0)
    shuffle_rng = np.random.default_rng(args.seed) if shuffle_enabled else None
    n_skipped_no_label = 0
    n_skipped_arbor = 0
    n_skipped_no_contacts = 0
    score_start = _time.time()

    for i in range(n_pairs):
        s_global = int(pos_src[i].item())
        t_global = int(pos_tgt[i].item())

        # Pair-level filter: drop pairs with zero arbor overlap up
        # front if requested. Saves the cross-attention pass too.
        skip_constrained_for_arbor = False
        if args.mask_zero_arbor and arbor_lookup_fn is not None:
            arbor_score = float(arbor_lookup_fn(
                np.array([s_global]), np.array([t_global]))[0])
            if arbor_score == 0.0:
                n_skipped_arbor += 1
                skip_constrained_for_arbor = True

        h_s = encoded_h[s_global].unsqueeze(0).to(device)
        h_t = encoded_h[t_global].unsqueeze(0).to(device)
        m_s = encoded_mask[s_global].unsqueeze(0).to(device)
        m_t = encoded_mask[t_global].unsqueeze(0).to(device)
        with torch.no_grad():
            h_s_ca, h_t_ca = model.cross_scorer._cross_attend_chunk(
                h_s, h_t, m_s, m_t)
            pre = torch.nn.functional.normalize(
                model.cross_scorer.pre_proj(h_s_ca), dim=-1)
            post = torch.nn.functional.normalize(
                model.cross_scorer.post_proj(h_t_ca), dim=-1)
            sim = (pre @ post.transpose(1, 2) * temperature).squeeze(0)
        K_s = int(m_s[0].sum())
        K_t = int(m_t[0].sum())
        sim_valid = sim[:K_s, :K_t].cpu().numpy()

        if K_s == 0 or K_t == 0:
            n_skipped_no_label += 1
            continue

        # Raw marginals (logsumexp over rows / columns — matches
        # train-time logmeanexp aggregation).
        pre_marg_raw = np.logaddexp.reduce(sim_valid, axis=1)
        post_marg_raw = np.logaddexp.reduce(sim_valid, axis=0)

        # Constrained marginals: mask the sim matrix by token-pair
        # spatial distance, then re-aggregate. Same masking semantics
        # as compute_arbor_masked_metrics.py: out-of-set cells get a
        # very negative sentinel so they never enter the marginal.
        pre_marg_con = pre_marg_raw
        post_marg_con = post_marg_raw
        contact_rows = None
        contact_cols = None
        if args.max_token_distance_um > 0 and not skip_constrained_for_arbor:
            pos_a = _abs_token_positions_for(s_global, K_s)
            pos_b = _abs_token_positions_for(t_global, K_t)
            if pos_a.shape[0] >= K_s and pos_b.shape[0] >= K_t:
                diff = pos_a[:K_s, None, :] - pos_b[None, :K_t, :]
                dist_um = np.linalg.norm(diff, axis=-1)
                mask = dist_um > args.max_token_distance_um
                if mask.any():
                    sim_masked = np.where(mask, -1e9, sim_valid)
                    pre_marg_con = np.logaddexp.reduce(sim_masked, axis=1)
                    post_marg_con = np.logaddexp.reduce(sim_masked, axis=0)
                # Contact sets c_ab / c_ba: rows / cols with at least
                # one in-range partner. Reused by the shuffle baseline.
                if not mask.all():
                    contact_rows = np.where(~mask.all(axis=1))[0]
                    contact_cols = np.where(~mask.all(axis=0))[0]
                else:
                    contact_rows = np.array([], dtype=np.int64)
                    contact_cols = np.array([], dtype=np.int64)

        K_label = max(K_s, K_t)
        try:
            pre_lab_b, post_lab_b, has_data = lookup_pair_node_labels(
                syn_cache,
                pos_src[i:i + 1].cpu(),
                pos_tgt[i:i + 1].cpu(),
                K=K_label,
            )
            has_label = bool(has_data[0].item())
        except Exception as e:
            if i == 0:
                print(f"  WARNING: lookup_pair_node_labels failed: {e}")
            has_label = False
        if not has_label:
            n_skipped_no_label += 1
            continue

        pre_lab = pre_lab_b[0, :K_s].cpu().numpy()
        post_lab = post_lab_b[0, :K_t].cpu().numpy()
        pre_adj = _adjacency_for(s_global, K_s)
        post_adj = _adjacency_for(t_global, K_t)

        rec_pre_raw = _per_side_metrics(
            pre_marg_raw, pre_lab, pre_adj, K_s)
        rec_post_raw = _per_side_metrics(
            post_marg_raw, post_lab, post_adj, K_t)
        if rec_pre_raw is not None:
            pre_recs_raw.append(rec_pre_raw)
        if rec_post_raw is not None:
            post_recs_raw.append(rec_post_raw)

        if have_constraints:
            if skip_constrained_for_arbor:
                # Pair was dropped by the arbor mask — the constrained
                # eval reports no synapse predictions for this pair.
                pass
            else:
                rec_pre_c = _per_side_metrics(
                    pre_marg_con, pre_lab, pre_adj, K_s)
                rec_post_c = _per_side_metrics(
                    post_marg_con, post_lab, post_adj, K_t)
                if rec_pre_c is not None:
                    pre_recs_con.append(rec_pre_c)
                if rec_post_c is not None:
                    post_recs_con.append(rec_post_c)

                # Shuffle baseline: random-within-contacts null,
                # matched against the same constrained model top-1.
                # Also computes per-true-synapse paired hop distances
                # for the (model, shuffle) scatter plot.
                if shuffle_enabled:
                    if contact_rows is None or len(contact_rows) == 0:
                        n_skipped_no_contacts += 1
                    else:
                        if rec_pre_c is not None:
                            sh_pre, _ = _pair_shuffle_baseline(
                                pre_lab, pre_adj, K_s, contact_rows,
                                args.shuffle_baseline_R,
                                args.shuffle_baseline_k, shuffle_rng)
                            pred_d, shuf_d, _ = _pair_scatter_data(
                                pre_marg_con, pre_lab, pre_adj, K_s,
                                contact_rows, args.shuffle_baseline_R,
                                shuffle_rng)
                            if sh_pre is not None:
                                rec = {
                                    "model_hop": rec_pre_c["hop_to_nearest"],
                                    "shuffle_hops": sh_pre.tolist(),
                                    "n_contacts": int(len(contact_rows)),
                                    "n_syn": int(rec_pre_c["n_syn_tokens"]),
                                    "src_idx": s_global,
                                    "tgt_idx": t_global,
                                    "self_nb": int(nb_arr[s_global])
                                        if nb_arr is not None else -1,
                                    "partner_nb": int(nb_arr[t_global])
                                        if nb_arr is not None else -1,
                                    "self_nt": int(nt_arr[s_global])
                                        if nt_arr is not None else -1,
                                    "partner_nt": int(nt_arr[t_global])
                                        if nt_arr is not None else -1,
                                }
                                if pred_d is not None:
                                    rec["pred_dists"] = pred_d.tolist()
                                    rec["shuf_dists_med"] = (
                                        np.median(shuf_d, axis=0).tolist())
                                pre_recs_shuf.append(rec)
                        if rec_post_c is not None:
                            sh_post, _ = _pair_shuffle_baseline(
                                post_lab, post_adj, K_t, contact_cols,
                                args.shuffle_baseline_R,
                                args.shuffle_baseline_k, shuffle_rng)
                            pred_d, shuf_d, _ = _pair_scatter_data(
                                post_marg_con, post_lab, post_adj, K_t,
                                contact_cols, args.shuffle_baseline_R,
                                shuffle_rng)
                            if sh_post is not None:
                                rec = {
                                    "model_hop": rec_post_c["hop_to_nearest"],
                                    "shuffle_hops": sh_post.tolist(),
                                    "n_contacts": int(len(contact_cols)),
                                    "n_syn": int(rec_post_c["n_syn_tokens"]),
                                    "src_idx": s_global,
                                    "tgt_idx": t_global,
                                    "self_nb": int(nb_arr[t_global])
                                        if nb_arr is not None else -1,
                                    "partner_nb": int(nb_arr[s_global])
                                        if nb_arr is not None else -1,
                                    "self_nt": int(nt_arr[t_global])
                                        if nt_arr is not None else -1,
                                    "partner_nt": int(nt_arr[s_global])
                                        if nt_arr is not None else -1,
                                }
                                if pred_d is not None:
                                    rec["pred_dists"] = pred_d.tolist()
                                    rec["shuf_dists_med"] = (
                                        np.median(shuf_d, axis=0).tolist())
                                post_recs_shuf.append(rec)

        if (i + 1) % 100 == 0:
            elapsed = _time.time() - score_start
            avg = elapsed / (i + 1)
            eta = avg * (n_pairs - i - 1)
            print(f"  scored {i + 1}/{n_pairs} pairs (avg "
                  f"{avg*1000:.0f}ms/pair, eta {eta:.0f}s)", flush=True)

    pre_recs = pre_recs_raw
    post_recs = post_recs_raw
    n_skipped = n_skipped_no_label

    print(f"Computed metrics on {len(pre_recs)} pre-sides + "
          f"{len(post_recs)} post-sides "
          f"(skipped {n_skipped} pairs no-label, "
          f"{n_skipped_arbor} pairs zero-arbor)", flush=True)

    pre_agg = _aggregate(pre_recs) if pre_recs else {}
    post_agg = _aggregate(post_recs) if post_recs else {}

    summary = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "n_pairs_requested": n_pairs,
        "n_pairs_skipped_no_labels": n_skipped_no_label,
        "n_pairs_skipped_zero_arbor": n_skipped_arbor,
        "max_token_distance_um": args.max_token_distance_um,
        "mask_zero_arbor": bool(args.mask_zero_arbor),
        "pre": pre_agg,
        "post": post_agg,
    }
    if have_constraints:
        summary["pre_constrained"] = (
            _aggregate(pre_recs_con) if pre_recs_con else {})
        summary["post_constrained"] = (
            _aggregate(post_recs_con) if post_recs_con else {})

    if shuffle_enabled:
        summary["shuffle_baseline_R"] = int(args.shuffle_baseline_R)
        summary["shuffle_baseline_k"] = int(args.shuffle_baseline_k)
        summary["n_pairs_skipped_no_contacts"] = int(n_skipped_no_contacts)
        summary["pre_shuffle"] = _aggregate_shuffle(pre_recs_shuf)
        summary["post_shuffle"] = _aggregate_shuffle(post_recs_shuf)
        pre_scatter_agg, _, _ = _aggregate_scatter(pre_recs_shuf)
        post_scatter_agg, _, _ = _aggregate_scatter(post_recs_shuf)
        summary["pre_scatter"] = pre_scatter_agg
        summary["post_scatter"] = post_scatter_agg

    summary_name = (
        "soft_loc_summary.json" if args.split == "test"
        else f"soft_loc_summary_{args.split}.json")
    with open(os.path.join(args.output_dir, summary_name), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {os.path.join(args.output_dir, summary_name)}")

    print("\n=== Pre-side (raw) ===")
    for k, v in pre_agg.items():
        print(f"  {k:>20}: {v}")
    print("\n=== Post-side (raw) ===")
    for k, v in post_agg.items():
        print(f"  {k:>20}: {v}")
    if have_constraints:
        print("\n=== Pre-side (constrained: "
              f"max_dist={args.max_token_distance_um}µm, "
              f"mask_zero_arbor={args.mask_zero_arbor}) ===")
        for k, v in summary.get("pre_constrained", {}).items():
            raw_v = pre_agg.get(k)
            delta = (v - raw_v) if isinstance(v, (int, float)) and isinstance(raw_v, (int, float)) else None
            delta_s = f"  Δ={delta:+.4f}" if delta is not None else ""
            print(f"  {k:>20}: {v}{delta_s}")
        print("\n=== Post-side (constrained) ===")
        for k, v in summary.get("post_constrained", {}).items():
            raw_v = post_agg.get(k)
            delta = (v - raw_v) if isinstance(v, (int, float)) and isinstance(raw_v, (int, float)) else None
            delta_s = f"  Δ={delta:+.4f}" if delta is not None else ""
            print(f"  {k:>20}: {v}{delta_s}")

    _plot_hop_histograms(
        pre_recs, post_recs,
        os.path.join(args.output_dir, "hop_histogram.png"))
    _plot_relaxation_bars(
        pre_agg, post_agg,
        os.path.join(args.output_dir, "relaxation_bars.png"))
    if shuffle_enabled and (pre_recs_shuf or post_recs_shuf):
        print("\n=== Shuffle baseline (random-within-contacts null, "
              f"R={args.shuffle_baseline_R}, k={args.shuffle_baseline_k}) ===")
        for side, agg in [("pre", summary.get("pre_shuffle", {})),
                          ("post", summary.get("post_shuffle", {}))]:
            print(f"  -- {side} --")
            for k, v in agg.items():
                print(f"  {k:>32}: {v}")
        _plot_model_vs_shuffle(
            pre_recs_shuf, post_recs_shuf,
            os.path.join(args.output_dir, "hop_histogram_vs_shuffle.png"))
        scatter_base = f"scatter_pred_vs_shuffle_{args.split}"
        _plot_paired_scatter(
            pre_recs_shuf, post_recs_shuf,
            os.path.join(args.output_dir, f"{scatter_base}_by_nb.png"),
            color_field="self_nb", color_label="NB",
            top_n_cats=args.scatter_top_cats)
        _plot_paired_scatter(
            pre_recs_shuf, post_recs_shuf,
            os.path.join(args.output_dir, f"{scatter_base}_by_nt.png"),
            color_field="self_nt", color_label="NT",
            top_n_cats=args.scatter_top_cats)
        _save_scatter_npz(
            pre_recs_shuf, post_recs_shuf,
            os.path.join(args.output_dir, f"scatter_data_{args.split}.npz"))
        print("\n=== Per-true-synapse paired scatter ===")
        for side, agg in [("pre", summary.get("pre_scatter", {})),
                          ("post", summary.get("post_scatter", {}))]:
            print(f"  -- {side} --")
            for k, v in agg.items():
                print(f"  {k:>22}: {v}")

    if have_constraints and pre_recs_con and post_recs_con:
        _plot_hop_histograms(
            pre_recs_con, post_recs_con,
            os.path.join(args.output_dir, "hop_histogram_constrained.png"))
        _plot_relaxation_bars(
            summary.get("pre_constrained", {}),
            summary.get("post_constrained", {}),
            os.path.join(args.output_dir, "relaxation_bars_constrained.png"))


if __name__ == "__main__":
    main()
