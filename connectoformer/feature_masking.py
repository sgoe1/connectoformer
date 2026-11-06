"""Utilities for reversible fixed-checkpoint feature-family masking."""

from __future__ import annotations

from typing import Any


def snapshot_dataset(dataset) -> dict[str, Any]:
    """Capture mutable model inputs so every intervention has one baseline."""

    snapshot = {
        "node_features": dataset.node_features.clone(),
        "path_depths": (
            dataset.path_depths.clone() if dataset.path_depths is not None else None
        ),
        "path_child_indices": (
            dataset.path_child_indices.clone()
            if dataset.path_child_indices is not None
            else None
        ),
        "morpho_features": (
            dataset.morpho_features.clone()
            if dataset.morpho_features is not None
            else None
        ),
    }
    if dataset.is_varlen:
        snapshot.update(
            {
                "varlen_node_features": [
                    features.clone() for features in dataset._varlen_node_features
                ],
                "varlen_path_depths": [
                    values.clone() for values in dataset._varlen_path_depths
                ],
                "varlen_path_child_indices": [
                    values.clone()
                    for values in dataset._varlen_path_child_indices
                ],
            }
        )
    return snapshot


def restore_dataset(dataset, snapshot: dict[str, Any]) -> None:
    dataset.node_features = snapshot["node_features"].clone()
    dataset.path_depths = (
        snapshot["path_depths"].clone()
        if snapshot["path_depths"] is not None
        else None
    )
    dataset.path_child_indices = (
        snapshot["path_child_indices"].clone()
        if snapshot["path_child_indices"] is not None
        else None
    )
    dataset.morpho_features = (
        snapshot["morpho_features"].clone()
        if snapshot["morpho_features"] is not None
        else None
    )
    if dataset.is_varlen:
        dataset._varlen_node_features = [
            features.clone() for features in snapshot["varlen_node_features"]
        ]
        dataset._varlen_path_depths = [
            values.clone() for values in snapshot["varlen_path_depths"]
        ]
        dataset._varlen_path_child_indices = [
            values.clone()
            for values in snapshot["varlen_path_child_indices"]
        ]


def feature_dim(dataset) -> int:
    if dataset.is_varlen:
        return int(dataset._varlen_node_features[0].shape[-1])
    return int(dataset.node_features.shape[-1])


def zero_feature_dims(dataset, dims: tuple[int, ...]) -> None:
    max_dim = feature_dim(dataset)
    missing = [dim for dim in dims if dim < 0 or dim >= max_dim]
    if missing:
        raise ValueError(
            f"Feature dimensions {missing} unavailable for feature width {max_dim}"
        )
    if dataset.is_varlen:
        for features in dataset._varlen_node_features:
            features[:, list(dims)] = 0.0
    else:
        dataset.node_features[:, :, list(dims)] = 0.0


def apply_ablation(dataset, ablation: dict[str, Any]) -> None:
    kind = ablation["kind"]
    if kind == "identity":
        return
    if kind == "composite":
        for component in ablation["components"]:
            apply_ablation(dataset, component)
        return
    if kind == "feature_dims":
        zero_feature_dims(dataset, tuple(ablation["dims"]))
        return
    if kind == "tree_path":
        if dataset.is_varlen:
            for values in dataset._varlen_path_depths:
                values.zero_()
            for values in dataset._varlen_path_child_indices:
                values.zero_()
        else:
            if dataset.path_depths is not None:
                dataset.path_depths.zero_()
            if dataset.path_child_indices is not None:
                dataset.path_child_indices.zero_()
        return
    if kind == "morpho_summary":
        if dataset.morpho_features is None:
            raise ValueError("Checkpoint does not use morphology-summary conditioning")
        dataset.morpho_features.zero_()
        return
    raise ValueError(f"Unknown ablation kind: {kind}")
