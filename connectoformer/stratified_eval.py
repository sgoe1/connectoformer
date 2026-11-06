"""Stratified evaluation metrics for Morphology Encoder.

Pure numpy functions — no torch/model dependencies. Each takes
pre-computed score arrays and returns a metric dict.

Metrics:
1. Distance-stratified AUROC — performance by soma distance quartile.
2. Cross-neuroblast AUROC — discrimination across lineage boundaries.
3. Synapse count correlation — Spearman rank correlation with log(syn_count).
4. Hard-negative AUROC — performance on spatially close negatives only.
5. Neuropil-stratified AUROC — per-brain-region performance.
6. Weak-connection AUROC — strong (5+) vs weak (1-4 synapse) discrimination.
7. Directed AUROC — correct-direction vs reversed-direction discrimination.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr


def _get_split_partition(
    conn_target,
    split: str,
):
    """Return split-aware neuron partition info for inductive eval."""
    partition_indices = None
    partition_indices_set = None
    train_idx = getattr(conn_target, "_train_neuron_indices", None)
    test_idx = getattr(conn_target, "_test_neuron_indices", None)
    if split is not None and train_idx is not None:
        if split == "train":
            partition_indices = train_idx
        elif split == "test" and test_idx is not None:
            partition_indices = test_idx
        if partition_indices is not None:
            partition_indices_set = set(np.asarray(partition_indices).tolist())
    return partition_indices, partition_indices_set


def _safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC with fallback to 0.5 on degenerate inputs."""
    if len(labels) < 2 or len(np.unique(labels)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(labels, scores))
    except ValueError:
        return 0.5


def _safe_ap(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision with fallback to 0.0 on degenerate inputs."""
    if len(labels) < 2 or len(np.unique(labels)) < 2:
        return 0.0
    try:
        return float(average_precision_score(labels, scores))
    except ValueError:
        return 0.0


def distance_stratified_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_src: np.ndarray,
    pos_tgt: np.ndarray,
    neg_src: np.ndarray,
    neg_tgt: np.ndarray,
    soma_positions: np.ndarray,
    n_bins: int = 4,
) -> dict:
    """AUROC stratified by pairwise soma distance into percentile-based bins.

    All pairs (pos + neg) are binned by soma distance, then AUROC is
    computed within each bin.

    Args:
        pos_scores: (P,) model logits for positive pairs.
        neg_scores: (N,) model logits for negative pairs.
        pos_src, pos_tgt: (P,) neuron indices.
        neg_src, neg_tgt: (N,) neuron indices.
        soma_positions: (M, 3) physical soma coordinates.
        n_bins: number of percentile-based distance bins.

    Returns:
        dict with keys like "dist_q1_auroc", "dist_q1_n", ...
    """
    # Compute distances for all pairs.
    pos_dist = np.linalg.norm(
        soma_positions[pos_src] - soma_positions[pos_tgt], axis=1)
    neg_dist = np.linalg.norm(
        soma_positions[neg_src] - soma_positions[neg_tgt], axis=1)

    all_scores = np.concatenate([pos_scores, neg_scores])
    all_labels = np.concatenate([np.ones(len(pos_scores)),
                                 np.zeros(len(neg_scores))])
    all_dist = np.concatenate([pos_dist, neg_dist])

    # Percentile-based bin edges.
    percentiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(all_dist, percentiles)

    results = {}
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (all_dist >= lo) & (all_dist < hi)
        else:
            mask = (all_dist >= lo) & (all_dist <= hi)

        bin_labels = all_labels[mask]
        bin_scores = all_scores[mask]
        q = i + 1
        results[f"dist_q{q}_auroc"] = _safe_auroc(bin_labels, bin_scores)
        results[f"dist_q{q}_ap"] = _safe_ap(bin_labels, bin_scores)
        results[f"dist_q{q}_n"] = int(mask.sum())

    return results


def cross_nb_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_src: np.ndarray,
    pos_tgt: np.ndarray,
    neg_src: np.ndarray,
    neg_tgt: np.ndarray,
    neuroblast_ids: np.ndarray,
) -> dict:
    """AUROC on cross-neuroblast pairs only (src NB != tgt NB).

    Args:
        pos_scores, neg_scores: model logits.
        pos_src, pos_tgt, neg_src, neg_tgt: neuron indices.
        neuroblast_ids: (M,) integer neuroblast assignment.

    Returns:
        dict with "cross_nb_auroc", "cross_nb_n_pos", "cross_nb_n_neg".
    """
    pos_cross = neuroblast_ids[pos_src] != neuroblast_ids[pos_tgt]
    neg_cross = neuroblast_ids[neg_src] != neuroblast_ids[neg_tgt]

    cross_pos_scores = pos_scores[pos_cross]
    cross_neg_scores = neg_scores[neg_cross]

    n_pos = len(cross_pos_scores)
    n_neg = len(cross_neg_scores)

    if n_pos == 0 or n_neg == 0:
        return {"cross_nb_auroc": 0.5, "cross_nb_n_pos": n_pos,
                "cross_nb_n_neg": n_neg}

    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    scores = np.concatenate([cross_pos_scores, cross_neg_scores])

    return {
        "cross_nb_auroc": _safe_auroc(labels, scores),
        "cross_nb_ap": _safe_ap(labels, scores),
        "cross_nb_n_pos": n_pos,
        "cross_nb_n_neg": n_neg,
    }


def synapse_count_correlation(
    pos_scores: np.ndarray,
    pos_src: np.ndarray,
    pos_tgt: np.ndarray,
    pair_syn_count: dict,
) -> dict:
    """Spearman rank correlation between model logit and log1p(syn_count).

    Only computed on positive pairs. Uses the (lo, hi) key convention.

    Args:
        pos_scores: (P,) model logits for positive pairs.
        pos_src, pos_tgt: (P,) neuron indices.
        pair_syn_count: {(lo, hi): int} synapse count per pair.

    Returns:
        dict with "syn_count_spearman", "syn_count_n".
    """
    syn_counts = np.array([
        pair_syn_count.get((min(int(s), int(t)), max(int(s), int(t))), 1)
        for s, t in zip(pos_src, pos_tgt)
    ], dtype=np.float64)

    # Skip if all syn_counts are identical (synthetic data).
    if len(np.unique(syn_counts)) < 2:
        return {"syn_count_spearman": 0.0, "syn_count_n": 0}

    log_syn = np.log1p(syn_counts)
    rho, _ = spearmanr(pos_scores, log_syn)

    # R² from log-linear regression.
    from scipy.stats import linregress
    log_scores = np.log1p(pos_scores - pos_scores.min())
    slope, intercept, r_value, p_value, std_err = linregress(log_scores, log_syn)
    r2 = float(r_value ** 2) if np.isfinite(r_value) else 0.0

    return {
        "syn_count_spearman": float(rho) if np.isfinite(rho) else 0.0,
        "syn_count_r2": r2,
        "syn_count_regression_p": float(p_value) if np.isfinite(p_value) else 1.0,
        "syn_count_n": len(pos_scores),
    }


def hard_negative_auroc(
    pos_scores: np.ndarray,
    hard_neg_scores: np.ndarray,
) -> dict:
    """AUROC using positive pairs vs KNN-based (spatially close) negatives.

    Args:
        pos_scores: (P,) model logits for positive pairs.
        hard_neg_scores: (H,) model logits for hard negatives.

    Returns:
        dict with "hard_neg_auroc", "hard_neg_n".
    """
    n_pos = len(pos_scores)
    n_neg = len(hard_neg_scores)
    if n_pos == 0 or n_neg == 0:
        return {"hard_neg_auroc": 0.5, "hard_neg_n": 0}

    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    scores = np.concatenate([pos_scores, hard_neg_scores])

    return {
        "hard_neg_auroc": _safe_auroc(labels, scores),
        "hard_neg_ap": _safe_ap(labels, scores),
        "hard_neg_n": n_pos + n_neg,
    }


def overlap_hard_negative_auroc(
    pos_scores: np.ndarray,
    overlap_hard_neg_scores: np.ndarray,
) -> dict:
    """AUROC using positives vs non-edges with highest arbor overlap."""
    n_pos = len(pos_scores)
    n_neg = len(overlap_hard_neg_scores)
    if n_pos == 0 or n_neg == 0:
        return {"overlap_hard_neg_auroc": 0.5, "overlap_hard_neg_n": 0}

    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    scores = np.concatenate([pos_scores, overlap_hard_neg_scores])

    return {
        "overlap_hard_neg_auroc": _safe_auroc(labels, scores),
        "overlap_hard_neg_ap": _safe_ap(labels, scores),
        "overlap_hard_neg_n": n_pos + n_neg,
    }


def neuropil_stratified_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_src: np.ndarray,
    pos_tgt: np.ndarray,
    pair_neuropil: dict,
    min_pairs: int = 50,
) -> dict:
    """AUROC stratified by neuropil region.

    Positive pairs are grouped by neuropil. Each neuropil's positives are
    scored against a matched-size random subset of negatives.

    Args:
        pos_scores: (P,) model logits for positive pairs.
        neg_scores: (N,) model logits for negative pairs.
        pos_src, pos_tgt: (P,) neuron indices.
        pair_neuropil: {(lo, hi): neuropil_string} mapping.
        min_pairs: minimum positive pairs per neuropil to report.

    Returns:
        dict with dynamic keys "np_{REGION}_auroc", "np_{REGION}_n".
    """
    # Group positive pairs by neuropil.
    np_groups = {}  # neuropil -> list of pos indices
    for i, (s, t) in enumerate(zip(pos_src, pos_tgt)):
        key = (min(int(s), int(t)), max(int(s), int(t)))
        np_name = pair_neuropil.get(key)
        if np_name is not None:
            np_groups.setdefault(np_name, []).append(i)

    rng = np.random.RandomState(42)
    results = {}
    for np_name, pos_indices in sorted(np_groups.items()):
        n_p = len(pos_indices)
        if n_p < min_pairs:
            continue

        region_pos_scores = pos_scores[pos_indices]
        # Sample matched-size negatives.
        n_neg_sample = min(n_p, len(neg_scores))
        if n_neg_sample == 0:
            continue
        neg_idx = rng.choice(len(neg_scores), size=n_neg_sample, replace=False)
        region_neg_scores = neg_scores[neg_idx]

        labels = np.concatenate([np.ones(n_p), np.zeros(n_neg_sample)])
        scores = np.concatenate([region_pos_scores, region_neg_scores])

        # Sanitize neuropil name for wandb key.
        safe_name = np_name.replace("(", "").replace(")", "").replace(" ", "_")
        results[f"np_{safe_name}_auroc"] = _safe_auroc(labels, scores)
        results[f"np_{safe_name}_n"] = n_p

    return results


def weak_connection_auroc(
    pos_scores: np.ndarray,
    weak_scores: np.ndarray,
) -> dict:
    """AUROC discriminating strong (5+ synapse) from weak (1-4 synapse) pairs.

    Tests whether the model captures connection *strength*, not just
    presence. Strong positives should score higher than weak connections.

    Args:
        pos_scores: (P,) model logits for strong positive pairs (5+ synapses).
        weak_scores: (W,) model logits for weak connection pairs (1-4 synapses).

    Returns:
        dict with "weak_conn_auroc", "weak_conn_n_strong", "weak_conn_n_weak".
    """
    n_strong = len(pos_scores)
    n_weak = len(weak_scores)
    if n_strong == 0 or n_weak == 0:
        return {"weak_conn_auroc": 0.5, "weak_conn_n_strong": n_strong,
                "weak_conn_n_weak": n_weak}

    labels = np.concatenate([np.ones(n_strong), np.zeros(n_weak)])
    scores = np.concatenate([pos_scores, weak_scores])

    return {
        "weak_conn_auroc": _safe_auroc(labels, scores),
        "weak_conn_n_strong": n_strong,
        "weak_conn_n_weak": n_weak,
    }


def synapse_count_binned_auroc(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    pos_src: np.ndarray,
    pos_tgt: np.ndarray,
    pair_syn_count: dict,
) -> dict:
    """AUROC stratified by synapse count bins.

    For each bin, computes AUROC using positive pairs in that bin vs all
    negatives. Shows whether the model predicts strong connections better
    than weak ones.

    Args:
        pos_scores: (P,) model logits for positive pairs.
        neg_scores: (N,) model logits for negative pairs.
        pos_src, pos_tgt: (P,) neuron indices.
        pair_syn_count: {(lo, hi): int} synapse count per pair.

    Returns:
        dict with "syn_bin_{lo}_{hi}_auroc" and "syn_bin_{lo}_{hi}_n" per bin.
    """
    syn_counts = np.array([
        pair_syn_count.get((min(int(s), int(t)), max(int(s), int(t))), 1)
        for s, t in zip(pos_src, pos_tgt)
    ], dtype=np.int64)

    bins = [(1, 1), (2, 4), (5, 9), (10, 19), (20, np.inf)]
    results = {}
    for lo, hi in bins:
        mask = (syn_counts >= lo) & (syn_counts <= hi)
        n = int(mask.sum())
        bin_label = f"{lo}_{int(hi)}" if np.isfinite(hi) else f"{lo}_inf"
        if n < 10:
            results[f"syn_bin_{bin_label}_auroc"] = 0.0
            results[f"syn_bin_{bin_label}_n"] = n
            continue
        bin_pos = pos_scores[mask]
        labels = np.concatenate([np.ones(len(bin_pos)), np.zeros(len(neg_scores))])
        scores = np.concatenate([bin_pos, neg_scores])
        results[f"syn_bin_{bin_label}_auroc"] = _safe_auroc(labels, scores)
        results[f"syn_bin_{bin_label}_n"] = n
    return results


def topk_retrieval_precision(
    scorer_fn,
    conn_target,
    device: torch.device,
    pair_syn_count: dict,
    n_query: int = 200,
    n_candidates: int = 500,
    k_values: tuple = (10, 50),
    min_syn_thresholds: tuple = (1, 5, 10),
    split: str = "test",
) -> dict:
    """Top-K retrieval precision: for each query neuron, rank candidates by
    predicted score and measure what fraction of top-K are true partners.

    Evaluates at multiple syn_count thresholds to test whether the model
    retrieves strong connections preferentially.

    Args:
        scorer_fn: callable(src_tensor, tgt_tensor) -> (P,) numpy scores.
        conn_target: connectivity target with pair data.
        device: torch device.
        pair_syn_count: {(lo, hi): int} synapse count per pair.
        n_query: number of query neurons to evaluate.
        n_candidates: candidates per query (mix of pos + random neg).
        k_values: tuple of K values for precision@K.
        min_syn_thresholds: count thresholds for "true positive" definition.
        split: "train" or "test".

    Returns:
        dict with "retrieval_p@{k}_syn{t}" for each (k, threshold) combo.
    """
    # Get split partition.
    _, partition_set = _get_split_partition(conn_target, split)
    if partition_set is None:
        partition_indices = np.arange(conn_target.M)
    else:
        partition_indices = np.array(sorted(partition_set))

    if len(partition_indices) == 0:
        return {}

    # Build adjacency with syn counts for the split.
    # adj[neuron] = {partner: syn_count, ...}
    adj = {}
    pos_pairs = (conn_target.test_pairs if split == "test"
                 else conn_target.train_pairs)
    for s, t in pos_pairs:
        sc = pair_syn_count.get((min(s, t), max(s, t)), 1)
        adj.setdefault(s, {})[t] = sc
        adj.setdefault(t, {})[s] = sc

    # Sample query neurons that have at least 5 known partners.
    rng = np.random.default_rng(43)
    candidates_for_query = [n for n in partition_indices if len(adj.get(n, {})) >= 5]
    if len(candidates_for_query) < 10:
        return {}
    n_query = min(n_query, len(candidates_for_query))
    query_neurons = rng.choice(candidates_for_query, n_query, replace=False)

    results = {f"retrieval_p@{k}_syn{t}": [] for k in k_values for t in min_syn_thresholds}

    for q in query_neurons:
        partners = adj.get(q, {})
        partner_ids = list(partners.keys())

        # Build candidate set: all known partners + random non-partners.
        n_neg_cands = max(n_candidates - len(partner_ids), 100)
        neg_pool = [n for n in partition_indices if n != q and n not in partners]
        if len(neg_pool) < n_neg_cands:
            continue
        neg_sample = rng.choice(neg_pool, n_neg_cands, replace=False)
        all_cands = np.concatenate([partner_ids, neg_sample])

        # Score all candidates.
        src = torch.full((len(all_cands),), q, dtype=torch.long, device=device)
        tgt = torch.tensor(all_cands, dtype=torch.long, device=device)
        scores = scorer_fn(src, tgt)

        # Rank by score (descending).
        rank_order = np.argsort(-scores)

        for k in k_values:
            top_k_cands = all_cands[rank_order[:k]]
            for t in min_syn_thresholds:
                n_hit = sum(1 for c in top_k_cands
                            if partners.get(c, 0) >= t)
                n_true = sum(1 for c in partners.values() if c >= t)
                if n_true > 0:
                    precision = n_hit / min(k, n_true)
                    results[f"retrieval_p@{k}_syn{t}"].append(precision)

    # Average across query neurons.
    final = {}
    for key, vals in results.items():
        if vals:
            final[key] = float(np.mean(vals))
            final[key.replace("p@", "n@")] = len(vals)
        else:
            final[key] = 0.0
    return final


def _sample_in_type_hard_negatives(
    neuroblast_ids: np.ndarray,
    knn_indices: np.ndarray,
    pos_set: set,
    rng: np.random.Generator,
    n_neg: int = 2048,
    partition_indices_set: set = None,
    directed: bool = False,
) -> list:
    """Sample same-type spatially close non-connected pairs.

    The hardest discrimination task: negatives are neurons of the SAME
    neuroblast group AND spatially close (KNN), but not connected.
    """
    hard = []
    max_attempts = n_neg * 20
    attempts = 0
    M = len(neuroblast_ids)

    while len(hard) < n_neg and attempts < max_attempts:
        i = rng.integers(0, M)
        if partition_indices_set is not None and i not in partition_indices_set:
            attempts += 1
            continue
        nb_i = neuroblast_ids[i]
        neighbors = knn_indices[i]
        same_type = [int(j) for j in neighbors
                     if neuroblast_ids[j] == nb_i
                     and (partition_indices_set is None or j in partition_indices_set)]
        if not same_type:
            attempts += 1
            continue
        j = int(rng.choice(same_type))
        if i == j:
            attempts += 1
            continue
        check_pair = (i, j) if directed else (min(i, j), max(i, j))
        if check_pair not in pos_set:
            hard.append((i, j))
        attempts += 1

    return hard


def directed_auroc(
    fwd_scores: np.ndarray,
    rev_scores: np.ndarray,
) -> dict:
    """AUROC for direction discrimination on directed connectivity.

    For each connected pair (A→B), the model should score (A→B) higher than
    (B→A). We treat forward scores as positives and reversed scores as
    negatives, then compute AUROC.

    Args:
        fwd_scores: (P,) model logits for correct-direction pairs (pre→post).
        rev_scores: (P,) model logits for reversed pairs (post→pre).

    Returns:
        dict with "directed_auroc", "directed_n".
    """
    n = len(fwd_scores)
    if n == 0:
        return {"directed_auroc": 0.5, "directed_n": 0}

    labels = np.concatenate([np.ones(n), np.zeros(n)])
    scores = np.concatenate([fwd_scores, rev_scores])

    return {
        "directed_auroc": _safe_auroc(labels, scores),
        "directed_n": n,
    }


# ---------------------------------------------------------------------------
# Unified stratified evaluation entry point
# ---------------------------------------------------------------------------

def evaluate_all_stratified(
    scorer_fn,
    conn_target,
    soma_positions: np.ndarray,
    neuroblast_ids: np.ndarray,
    device: torch.device,
    eval_n_pos: int = 8192,
    eval_n_neg: int = 8192,
    weak_pairs=None,
    split: str = "test",
    arbor_overlap_scorer_fn=None,
    overlap_candidate_multiplier: int = 32,
    eval_seed: int | None = None,
) -> dict:
    """Compute all stratified evaluation metrics for a scorer.

    This is the shared entry point used by both the Transformer trainer
    and the baselines. It samples pairs, scores them via ``scorer_fn``,
    and calls each metric function guarded by data availability.

    Args:
        scorer_fn: callable(src_tensor, tgt_tensor) -> (P,) numpy scores.
            ``src_tensor`` and ``tgt_tensor`` are long tensors on ``device``.
        conn_target: connectivity target with ``sample_batch()`` and optional
            ``_pair_syn_count``, ``_knn_indices``, ``_pair_neuropil`` attrs.
        soma_positions: (M, 3) numpy array of physical soma coordinates.
        neuroblast_ids: (M,) numpy array of integer neuroblast IDs.
        device: torch device for pair tensors.
        eval_n_pos: number of positive pairs to sample.
        eval_n_neg: number of negative pairs to sample.
        weak_pairs: optional list of (i, j) weak connection index pairs.
        split: "train" or "test".
        arbor_overlap_scorer_fn: optional callable(src, tgt) -> overlap scores
            for selecting overlap-heavy non-edge negatives.
        overlap_candidate_multiplier: how many random non-edge candidates to
            score when mining top-overlap negatives.

    Returns:
        dict with overall AUROC/AP and all computed stratified metrics.
    """
    # Sample eval pairs from a fixed seed when requested so reported metrics
    # are stable across runs, resumes, and model classes.
    if eval_seed is not None and hasattr(conn_target, "sample_batch_seeded"):
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch_seeded(
            eval_seed, eval_n_pos, eval_n_neg, device=device, split=split,
        )[:4]
    else:
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch(
            eval_n_pos, eval_n_neg, device=device, split=split,
        )[:4]

    if len(pos_src) == 0 or len(neg_src) == 0:
        return {}

    # Score all pairs once.
    pos_scores = scorer_fn(pos_src, pos_tgt)
    neg_scores = scorer_fn(neg_src, neg_tgt)

    pos_src_np = pos_src.cpu().numpy()
    pos_tgt_np = pos_tgt.cpu().numpy()
    neg_src_np = neg_src.cpu().numpy()
    neg_tgt_np = neg_tgt.cpu().numpy()
    _, partition_indices_set = _get_split_partition(conn_target, split)
    rng_seed = 41 if split == "train" else 42
    rng = np.random.default_rng(rng_seed)

    results = {}

    # Overall AUROC and AP (uses the trainer's configured
    # hard_negative_frac mixture — typically 50/50 hard+uniform).
    all_labels = np.concatenate([np.ones(len(pos_scores)),
                                 np.zeros(len(neg_scores))])
    all_scores = np.concatenate([pos_scores, neg_scores])
    results["auroc"] = _safe_auroc(all_labels, all_scores)
    results["ap"] = _safe_ap(all_labels, all_scores)

    # Uniform AUROC: same positives, same eval count, but negatives
    # drawn purely uniformly (hard_negative_frac=0). Reports the
    # population-prior eval point as a free metric so we don't have to
    # rerun a separate post-hoc job to populate the headline 'AUROC'
    # column under different hard-neg compositions. We temporarily flip
    # ``conn_target.hard_negative_frac`` and restore it afterward.
    if hasattr(conn_target, "hard_negative_frac"):
        prev_frac = conn_target.hard_negative_frac
        try:
            conn_target.hard_negative_frac = 0.0
            uniform_eval_seed = (
                eval_seed + 9001 if eval_seed is not None else None)
            if (uniform_eval_seed is not None
                    and hasattr(conn_target, "sample_batch_seeded")):
                _, _, u_neg_src, u_neg_tgt = conn_target.sample_batch_seeded(
                    uniform_eval_seed, eval_n_pos, eval_n_neg,
                    device=device, split=split,
                )[:4]
            else:
                _, _, u_neg_src, u_neg_tgt = conn_target.sample_batch(
                    eval_n_pos, eval_n_neg, device=device, split=split,
                )[:4]
        finally:
            conn_target.hard_negative_frac = prev_frac

        if len(u_neg_src) > 0:
            u_neg_scores = scorer_fn(u_neg_src, u_neg_tgt)
            u_labels = np.concatenate([np.ones(len(pos_scores)),
                                       np.zeros(len(u_neg_scores))])
            u_scores = np.concatenate([pos_scores, u_neg_scores])
            results["uniform_auroc"] = _safe_auroc(u_labels, u_scores)
            results["uniform_ap"] = _safe_ap(u_labels, u_scores)
            results["uniform_n"] = int(len(pos_scores) + len(u_neg_scores))

    # Calibration metrics.
    all_probs = 1.0 / (1.0 + np.exp(-np.clip(all_scores, -30, 30)))
    results["brier_score"] = float(np.mean((all_probs - all_labels) ** 2))
    # Expected calibration error (10 bins).
    n_cal_bins = 10
    bin_edges_cal = np.linspace(0, 1, n_cal_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges_cal[:-1], bin_edges_cal[1:]):
        mask = (all_probs >= lo) & (all_probs < hi)
        if mask.sum() > 0:
            bin_acc = all_labels[mask].mean()
            bin_conf = all_probs[mask].mean()
            ece += mask.sum() * abs(bin_acc - bin_conf)
    results["ece"] = float(ece / len(all_labels))

    # 1. Distance-stratified AUROC.
    results.update(distance_stratified_auroc(
        pos_scores, neg_scores,
        pos_src_np, pos_tgt_np, neg_src_np, neg_tgt_np,
        soma_positions,
    ))

    # 2. Cross-neuroblast AUROC.
    results.update(cross_nb_auroc(
        pos_scores, neg_scores,
        pos_src_np, pos_tgt_np, neg_src_np, neg_tgt_np,
        neuroblast_ids,
    ))

    # 3. Synapse count correlation + binned AUROC.
    pair_syn_count = getattr(conn_target, '_pair_syn_count', {})
    if pair_syn_count:
        results.update(synapse_count_correlation(
            pos_scores, pos_src_np, pos_tgt_np, pair_syn_count,
        ))
        results.update(synapse_count_binned_auroc(
            pos_scores, neg_scores,
            pos_src_np, pos_tgt_np, pair_syn_count,
        ))

    # 4. Hard-negative AUROC.
    knn_indices = getattr(conn_target, '_knn_indices', None)
    if knn_indices is not None:
        hard_neg_pairs = conn_target._sample_hard_negatives(
            eval_n_neg, rng,
            partition_indices_set=partition_indices_set,
        )
        if len(hard_neg_pairs) > 0:
            hard_neg_src = torch.tensor(
                [p[0] for p in hard_neg_pairs], device=device)
            hard_neg_tgt = torch.tensor(
                [p[1] for p in hard_neg_pairs], device=device)
            hard_neg_sc = scorer_fn(hard_neg_src, hard_neg_tgt)
            results.update(hard_negative_auroc(pos_scores, hard_neg_sc))

    # 4a. In-type hard negatives (same NB group + spatially close).
    if knn_indices is not None:
        directed = getattr(conn_target, 'directed', False)
        pos_lookup = (conn_target._pos_set_directed if directed
                      else conn_target._pos_set)
        in_type_pairs = _sample_in_type_hard_negatives(
            neuroblast_ids, knn_indices, pos_lookup, rng,
            n_neg=eval_n_neg,
            partition_indices_set=partition_indices_set,
            directed=directed,
        )
        if len(in_type_pairs) >= 50:
            in_type_src = torch.tensor(
                [p[0] for p in in_type_pairs], device=device)
            in_type_tgt = torch.tensor(
                [p[1] for p in in_type_pairs], device=device)
            in_type_sc = scorer_fn(in_type_src, in_type_tgt)
            in_type_results = hard_negative_auroc(pos_scores, in_type_sc)
            results["in_type_hard_neg_auroc"] = in_type_results["hard_neg_auroc"]
            results["in_type_hard_neg_ap"] = in_type_results["hard_neg_ap"]
            results["in_type_hard_neg_n"] = len(in_type_pairs)

    # 4b. Overlap-hard-negative AUROC.
    if arbor_overlap_scorer_fn is not None and eval_n_neg > 0:
        partition_indices, _ = _get_split_partition(conn_target, split)
        n_candidates = max(eval_n_neg * max(overlap_candidate_multiplier, 1), eval_n_neg)
        candidate_pairs = conn_target._rejection_sample_negatives(
            n_candidates, rng, partition_indices=partition_indices,
        )
        if len(candidate_pairs) > 0:
            cand_src = torch.tensor([p[0] for p in candidate_pairs], device=device)
            cand_tgt = torch.tensor([p[1] for p in candidate_pairs], device=device)
            overlap_scores = np.asarray(
                arbor_overlap_scorer_fn(cand_src, cand_tgt), dtype=np.float64)
            n_keep = min(eval_n_neg, len(overlap_scores))
            if n_keep > 0:
                if n_keep < len(overlap_scores):
                    keep_idx = np.argpartition(overlap_scores, -n_keep)[-n_keep:]
                    keep_idx = keep_idx[np.argsort(overlap_scores[keep_idx])[::-1]]
                else:
                    keep_idx = np.arange(len(overlap_scores))
                overlap_src = cand_src[keep_idx]
                overlap_tgt = cand_tgt[keep_idx]
                overlap_neg_sc = scorer_fn(overlap_src, overlap_tgt)
                results.update(
                    overlap_hard_negative_auroc(pos_scores, overlap_neg_sc))
                kept_overlap = overlap_scores[keep_idx]
                results["overlap_hard_neg_overlap_mean"] = float(
                    kept_overlap.mean()) if len(kept_overlap) > 0 else 0.0
                results["overlap_hard_neg_overlap_nonzero_frac"] = float(
                    (kept_overlap > 0).mean()) if len(kept_overlap) > 0 else 0.0

    # 5. Neuropil-stratified AUROC.
    pair_neuropil = getattr(conn_target, '_pair_neuropil', None)
    if pair_neuropil:
        results.update(neuropil_stratified_auroc(
            pos_scores, neg_scores,
            pos_src_np, pos_tgt_np,
            pair_neuropil,
        ))

    # 6. Weak connection AUROC.
    if weak_pairs is not None and len(weak_pairs) > 0:
        rng = np.random.default_rng(42)
        n_weak_sample = min(eval_n_neg, len(weak_pairs))
        weak_idx = rng.choice(len(weak_pairs), size=n_weak_sample,
                              replace=False)
        weak_sampled = [weak_pairs[i] for i in weak_idx]
        weak_src = torch.tensor(
            [p[0] for p in weak_sampled], device=device)
        weak_tgt = torch.tensor(
            [p[1] for p in weak_sampled], device=device)
        weak_sc = scorer_fn(weak_src, weak_tgt)
        results.update(weak_connection_auroc(pos_scores, weak_sc))

    # 7. Directed AUROC (requires directed=True on conn_target so pairs
    # preserve pre→post ordering; undirected pairs are (lo, hi) which
    # loses direction).
    is_directed = getattr(conn_target, 'directed', False)
    if is_directed and len(pos_src) > 0:
        rev_scores = scorer_fn(pos_tgt, pos_src)
        results.update(directed_auroc(pos_scores, rev_scores))

        # 7b. Reciprocal vs feedforward classification.
        # Reciprocal pairs (both A→B and B→A exist) should have low
        # |asymmetry|; feedforward should have high |asymmetry|.
        pos_set_dir = getattr(conn_target, '_pos_set_directed', set())
        if pos_set_dir:
            asymmetry = pos_scores - rev_scores
            is_reciprocal = np.array([
                (int(t), int(s)) in pos_set_dir
                for s, t in zip(pos_src_np, pos_tgt_np)
            ])
            n_recip = int(is_reciprocal.sum())
            n_fwd = int((~is_reciprocal).sum())
            if n_recip >= 10 and n_fwd >= 10:
                recip_auroc = _safe_auroc(
                    is_reciprocal.astype(int),
                    -np.abs(asymmetry),  # low |asymmetry| → reciprocal
                )
                results["reciprocal_auroc"] = recip_auroc
                results["reciprocal_n"] = n_recip
                results["feedforward_n"] = n_fwd
                results["mean_asymmetry_recip"] = float(
                    np.abs(asymmetry[is_reciprocal]).mean())
                results["mean_asymmetry_fwd"] = float(
                    np.abs(asymmetry[~is_reciprocal]).mean())

    # 8. Top-K retrieval precision at different synapse count thresholds.
    if pair_syn_count:
        results.update(topk_retrieval_precision(
            scorer_fn, conn_target, device, pair_syn_count,
            n_query=200, n_candidates=500,
            k_values=(10, 50), min_syn_thresholds=(1, 5, 10),
            split=split,
        ))

    return results
