"""Shared helpers for deterministic fixed-checkpoint localization panels."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_test_pairs(conn_target, n_pairs: int, seed: int) -> tuple:
    """Sample unique test positives without touching any training RNG."""
    pool = list(conn_target.test_pairs)
    if not pool:
        return (
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
        )
    n_take = min(int(n_pairs), len(pool))
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(pool), size=n_take, replace=False)
    pairs = [pool[int(index)] for index in selected]
    return (
        torch.tensor([pair[0] for pair in pairs], dtype=torch.long),
        torch.tensor([pair[1] for pair in pairs], dtype=torch.long),
    )


def load_exact_synapse_cache(cfg, neuron_ids: list) -> tuple[dict, str]:
    """Load and validate the traversal/H-specific synapse-label cache."""
    from connectoformer.paths import FLYWIRE_DATA_DIR
    from connectoformer.synapse_node_labels import (
        get_synapse_node_cache_path,
        validate_synapse_node_cache,
    )

    cache_dir = getattr(cfg, "cache_dir", "") or str(FLYWIRE_DATA_DIR)
    is_varlen = bool(getattr(cfg, "variable_length_branches", False))
    path = get_synapse_node_cache_path(
        cache_dir=cache_dir,
        k_nodes=int(getattr(cfg, "k_nodes", 128)),
        is_varlen=is_varlen,
        traversal_order=(
            getattr(cfg, "traversal_order", None) if is_varlen else None
        ),
        hierarchical_summary_tokens=(
            int(getattr(cfg, "hierarchical_summary_tokens", 0))
            if is_varlen
            else 0
        ),
    )
    if not os.path.exists(path):
        raise FileNotFoundError(f"Exact synapse-label cache not found: {path}")
    cache = torch.load(path, map_location="cpu", weights_only=False)
    ok, reason = validate_synapse_node_cache(
        cache,
        neuron_ids=neuron_ids,
        k_nodes=int(getattr(cfg, "k_nodes", 128)),
        is_varlen=is_varlen,
        traversal_order=(
            getattr(cfg, "traversal_order", None) if is_varlen else None
        ),
        hierarchical_summary_tokens=(
            int(getattr(cfg, "hierarchical_summary_tokens", 0))
            if is_varlen
            else 0
        ),
    )
    if not ok:
        raise ValueError(f"Incompatible synapse-label cache {path}: {reason}")
    return cache, path


def encode_neurons(
    model,
    dataset,
    neuron_indices: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> dict[int, torch.Tensor]:
    """Encode selected neurons once and retain only valid hidden states on CPU."""
    from connectoformer.visualization import _build_batch

    encoded: dict[int, torch.Tensor] = {}
    indices = neuron_indices.detach().cpu().long()
    for start in range(0, len(indices), max(1, int(chunk_size))):
        chunk = indices[start:start + max(1, int(chunk_size))]
        batch = _build_batch(dataset, chunk, device)
        with torch.no_grad():
            hidden, mask = model._encode_hidden_states(batch)
        hidden = hidden.detach().cpu()
        mask = mask.detach().cpu()
        for row, global_index in enumerate(chunk.tolist()):
            n_valid = int(mask[row].sum().item())
            encoded[int(global_index)] = hidden[row, :n_valid].contiguous()
        del hidden, mask, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return encoded


def normalized_token_positions(dataset, neuron_index: int, n_valid: int) -> torch.Tensor:
    """Return the exact midpoint coordinates used by scorer-side selection."""
    if getattr(dataset, "is_varlen", False):
        features = dataset._varlen_node_features[int(neuron_index)]
    else:
        features = dataset.node_features[int(neuron_index)]
    if features.shape[-1] < 18:
        raise ValueError("Token-position panel requires feature dimensions 15:18")
    return features[:n_valid, 15:18].detach().cpu().float().contiguous()


def _pad_pair(
    source: torch.Tensor,
    target: torch.Tensor,
    source_positions: torch.Tensor,
    target_positions: torch.Tensor,
    device: torch.device,
) -> tuple:
    n_source, n_target = source.shape[0], target.shape[0]
    max_tokens = max(n_source, n_target)
    hidden = torch.zeros(
        2, max_tokens, source.shape[-1], dtype=source.dtype, device=device
    )
    mask = torch.zeros(2, max_tokens, dtype=torch.bool, device=device)
    positions = torch.zeros(2, max_tokens, 3, dtype=torch.float32, device=device)
    hidden[0, :n_source] = source.to(device)
    hidden[1, :n_target] = target.to(device)
    mask[0, :n_source] = True
    mask[1, :n_target] = True
    positions[0, :n_source] = source_positions.to(device)
    positions[1, :n_target] = target_positions.to(device)
    return hidden, mask, positions


def side_localization_metrics(
    marginals: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor | None,
    full_positive_count: int,
    selected_indices: torch.Tensor | None,
) -> dict:
    """Compute strict localization and token-selection coverage metrics."""
    scores = marginals.detach().cpu().numpy().astype(np.float64)
    targets = labels.detach().cpu().numpy().astype(np.int64)
    if valid_mask is None:
        valid = np.ones(len(scores), dtype=bool)
    else:
        valid = valid_mask.detach().cpu().numpy().astype(bool)
    scores = scores[valid]
    targets = targets[valid]

    if selected_indices is None:
        selected_original = np.arange(len(targets), dtype=np.int64)
    else:
        selected_original = selected_indices.detach().cpu().numpy()[valid]
    selected_unique = len(np.unique(selected_original))
    n_positive_selected = int(targets.sum())
    positive_selected_unique = len(np.unique(
        selected_original[targets > 0]
    ))
    selection_recall = (
        positive_selected_unique / full_positive_count
        if full_positive_count
        else 0.0
    )
    result = {
        "n_tokens": int(len(targets)),
        "n_selected_unique": int(selected_unique),
        "n_positive_full": int(full_positive_count),
        "n_positive_selected": n_positive_selected,
        "n_positive_selected_unique": int(positive_selected_unique),
        "selection_recall": float(selection_recall),
        "auroc": None,
        "precision_at_10": 0.0,
        "recall_at_10": 0.0,
        "hit_at_10": 0.0,
        "reciprocal_rank": 0.0,
    }
    if len(targets) == 0:
        return result
    if 0 < n_positive_selected < len(targets):
        result["auroc"] = float(roc_auc_score(targets, scores))
    order = np.argsort(-scores, kind="mergesort")
    top_n = min(10, len(order))
    hits = int(targets[order[:top_n]].sum())
    result["precision_at_10"] = float(hits / top_n) if top_n else 0.0
    result["recall_at_10"] = (
        float(hits / full_positive_count) if full_positive_count else 0.0
    )
    result["hit_at_10"] = float(hits > 0)
    positive_ranks = np.flatnonzero(targets[order] > 0)
    if len(positive_ranks):
        result["reciprocal_rank"] = float(1.0 / (positive_ranks[0] + 1))
    return result


def _pad_pair_labels(
    labels: torch.Tensor,
    max_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Pad one neuron's labels to the shared pair tensor length."""
    labels = labels.to(device)
    if labels.ndim != 1:
        raise ValueError(f"Expected one-dimensional labels, got {labels.shape}")
    if len(labels) > max_tokens:
        raise ValueError(
            f"Label length {len(labels)} exceeds pair tensor length {max_tokens}"
        )
    padded = torch.zeros(
        1,
        max_tokens,
        dtype=labels.dtype,
        device=device,
    )
    padded[0, :len(labels)] = labels
    return padded


def score_pair_variant(
    scorer,
    source_hidden: torch.Tensor,
    target_hidden: torch.Tensor,
    source_positions: torch.Tensor,
    target_positions: torch.Tensor,
    source_labels: torch.Tensor,
    target_labels: torch.Tensor,
    device: torch.device,
    score_k: int,
    proximity: bool = False,
    proximity_mode: str = "centroid",
) -> tuple[dict, dict]:
    """Score one pair through the checkpoint's native marginal path."""
    hidden, mask, positions = _pad_pair(
        source_hidden,
        target_hidden,
        source_positions,
        target_positions,
        device,
    )
    scorer.score_k = int(score_k)
    scorer.use_proximity_sampling = bool(proximity)
    scorer.proximity_mode = str(proximity_mode)
    scorer._node_positions = positions

    with torch.no_grad():
        output = scorer.score_pairs_with_marginals(
            hidden,
            mask,
            torch.tensor([0], dtype=torch.long, device=device),
            torch.tensor([1], dtype=torch.long, device=device),
            return_selection=True,
        )
    pre_marg, post_marg = output[1], output[2]
    pre_sel, post_sel = output[3], output[4]
    pre_mask, post_mask = output[5], output[6]

    source_positive_count = int(source_labels.sum().item())
    target_positive_count = int(target_labels.sum().item())
    source_labels = _pad_pair_labels(source_labels, hidden.shape[1], device)
    target_labels = _pad_pair_labels(target_labels, hidden.shape[1], device)
    pre_lab, pre_valid = scorer._gather_label_tokens(
        source_labels, pre_sel, pre_mask
    )
    post_lab, post_valid = scorer._gather_label_tokens(
        target_labels, post_sel, post_mask
    )
    source_metrics = side_localization_metrics(
        pre_marg[0],
        pre_lab[0],
        pre_valid[0] if pre_valid is not None else None,
        source_positive_count,
        pre_sel[0] if pre_sel is not None else None,
    )
    target_metrics = side_localization_metrics(
        post_marg[0],
        post_lab[0],
        post_valid[0] if post_valid is not None else None,
        target_positive_count,
        post_sel[0] if post_sel is not None else None,
    )
    scorer._node_positions = None
    return source_metrics, target_metrics


def aggregate_side_records(records: list[dict]) -> dict:
    metrics = (
        "auroc",
        "precision_at_10",
        "recall_at_10",
        "hit_at_10",
        "reciprocal_rank",
        "selection_recall",
    )
    result = {"n_sides": int(len(records))}
    for metric in metrics:
        values = [
            float(record[metric])
            for record in records
            if record.get(metric) is not None and np.isfinite(record[metric])
        ]
        result[metric] = float(np.mean(values)) if values else None
        result[f"{metric}_n"] = int(len(values))
    return result


def paired_bootstrap_delta(
    left: np.ndarray,
    right: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    """Return right-minus-left paired mean delta and percentile CI."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    valid = np.isfinite(left) & np.isfinite(right)
    left, right = left[valid], right[valid]
    if len(left) == 0:
        return {"n": 0, "left_mean": None, "right_mean": None, "delta": None}
    delta = right - left
    result = {
        "n": int(len(delta)),
        "left_mean": float(left.mean()),
        "right_mean": float(right.mean()),
        "delta": float(delta.mean()),
    }
    if replicates > 0:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(delta), size=(int(replicates), len(delta)))
        draws = delta[indices].mean(axis=1)
        result["ci95"] = [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ]
    return result


def checkpoint_manifest(checkpoint: str, cache_path: str) -> dict:
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "synapse_cache": str(Path(cache_path).resolve()),
        "synapse_cache_sha256": sha256_file(cache_path),
    }
