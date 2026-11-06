"""Leakage-safe group definitions for lineage- and morphology-disjoint splits."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


def neuron_id_order_sha256(neuron_ids: Iterable[int]) -> str:
    """Hash an ordered neuron-id sequence for cache alignment checks."""
    payload = "\n".join(str(int(root_id)) for root_id in neuron_ids).encode()
    return hashlib.sha256(payload).hexdigest()


def balanced_group_folds(
    group_labels,
    *,
    n_folds: int,
    seed: int,
    eligible_group_ids: Iterable[int] | None = None,
) -> dict[int, int]:
    """Assign whole groups to folds while greedily balancing neuron counts.

    The assignment depends only on group labels and the prespecified seed.
    Connectivity edges are never inspected.
    """
    labels = np.asarray(group_labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"group_labels must be 1D; got shape {labels.shape}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2; got {n_folds}")

    if eligible_group_ids is None:
        eligible = sorted(int(group_id) for group_id in np.unique(labels)
                          if group_id >= 0)
    else:
        eligible = sorted({int(group_id) for group_id in eligible_group_ids
                           if int(group_id) >= 0})
    if len(eligible) < n_folds:
        raise ValueError(
            f"Need at least {n_folds} eligible groups; found {len(eligible)}")

    counts = {group_id: int(np.sum(labels == group_id))
              for group_id in eligible}
    empty = [group_id for group_id, count in counts.items() if count == 0]
    if empty:
        raise ValueError(f"Eligible groups have no neurons: {empty}")

    rng = np.random.RandomState(seed)
    tie_order = {
        group_id: rank
        for rank, group_id in enumerate(rng.permutation(eligible).tolist())
    }
    ordered = sorted(
        eligible,
        key=lambda group_id: (-counts[group_id], tie_order[group_id]),
    )

    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    fold_group_counts = np.zeros(n_folds, dtype=np.int64)
    assignment: dict[int, int] = {}
    for group_id in ordered:
        candidates = np.flatnonzero(fold_sizes == fold_sizes.min())
        if len(candidates) > 1:
            min_groups = fold_group_counts[candidates].min()
            candidates = candidates[fold_group_counts[candidates] == min_groups]
        fold = int(candidates[0])
        assignment[group_id] = fold
        fold_sizes[fold] += counts[group_id]
        fold_group_counts[fold] += 1
    return assignment


def load_or_build_morphology_motif_labels(
    *,
    neuron_ids: list[int],
    raw_feature_cache: str,
    motif_cache: str,
    n_clusters: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Cluster morphology-only summaries into deterministic motif families.

    The 25-D raw morphology summaries are used without connectivity labels.
    Invalid/missing morphologies receive label ``-1`` and are never eligible
    for held-out motif folds.
    """
    if n_clusters < 2:
        raise ValueError(f"n_clusters must be at least 2; got {n_clusters}")

    order_hash = neuron_id_order_sha256(neuron_ids)
    motif_path = Path(motif_cache)
    if motif_path.exists():
        cached = torch.load(motif_path, map_location="cpu", weights_only=False)
        labels = cached.get("labels")
        if (
            labels is not None
            and len(labels) == len(neuron_ids)
            and cached.get("neuron_id_order_sha256") == order_hash
            and int(cached.get("n_clusters", -1)) == n_clusters
            and int(cached.get("seed", -1)) == seed
        ):
            return labels.cpu().numpy().astype(np.int64), cached

    raw_path = Path(raw_feature_cache)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Morphology motif split requires raw feature cache {raw_path}")
    raw_cache = torch.load(raw_path, map_location="cpu", weights_only=False)
    raw_features = raw_cache.get("raw_features")
    valid = raw_cache.get("valid")
    if raw_features is None or valid is None:
        raise ValueError(
            f"{raw_path} lacks raw_features/valid required for motif grouping")
    if raw_features.shape[0] != len(neuron_ids) or len(valid) != len(neuron_ids):
        raise ValueError(
            "Morphology motif cache is not aligned to the current neuron order: "
            f"features={raw_features.shape[0]}, valid={len(valid)}, "
            f"neurons={len(neuron_ids)}")

    valid_np = valid.cpu().numpy().astype(bool)
    features_np = raw_features.cpu().numpy().astype(np.float64)
    if int(valid_np.sum()) < n_clusters:
        raise ValueError(
            f"Only {int(valid_np.sum())} valid morphologies for {n_clusters} motifs")

    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler

    standardized = StandardScaler().fit_transform(features_np[valid_np])
    clusterer = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=min(4096, max(256, int(valid_np.sum()))),
        n_init=10,
        max_iter=200,
        reassignment_ratio=0.0,
    )
    valid_labels = clusterer.fit_predict(standardized).astype(np.int64)
    labels_np = np.full(len(neuron_ids), -1, dtype=np.int64)
    labels_np[valid_np] = valid_labels
    cluster_counts = np.bincount(valid_labels, minlength=n_clusters)

    artifact = {
        "labels": torch.from_numpy(labels_np),
        "valid": torch.from_numpy(valid_np),
        "cluster_counts": torch.from_numpy(cluster_counts),
        "n_clusters": int(n_clusters),
        "seed": int(seed),
        "feature_dim": int(features_np.shape[1]),
        "neuron_id_order_sha256": order_hash,
        "definition": (
            "MiniBatchKMeans on standardized raw 25-D morphology summaries; "
            "no connectivity edges or labels used"
        ),
    }
    motif_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = motif_path.with_name(
        f".{motif_path.name}.{os.getpid()}.tmp")
    torch.save(artifact, tmp_path)
    os.replace(tmp_path, motif_path)
    return labels_np, artifact
