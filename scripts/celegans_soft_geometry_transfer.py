"""Locked low-capacity and soft-geometry C. elegans transfer panel.

This panel asks a narrower question than zero-shot transfer: after freezing a
Drosophila representation, does a low-capacity worm-specific scorer use it
more effectively than raw morphology, random-init features, or continuous
geometry? Hyperparameter selection is confined to the outer training neurons.

The submitted checkpoint at 10% labels is confirmatory. The updated checkpoint,
the remaining label fractions, and Hard Neg K sensitivity are secondary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.celegans.connectivity_target import CelegansConnectivityTarget
from eval.celegans.evaluate import (
    _load_celegans_morpho_summary,
    build_config,
    encode_all,
    load_checkpoint,
)
from eval.celegans.plot_peters_rule import parse_swc, voxelize_skeleton
from eval.celegans.probe import build_kfold_splits, _subsample_train_split
from connectoformer.data import (
    MorphologyDataset,
    build_branch_sequences,
    build_branch_sequences_varlen,
    build_growth_ordered_sequences,
)
from connectoformer.model import MorphologyTransformer


PANEL = "neurips_rebuttal_celegans_soft_geometry_v1"
SPLIT_SEEDS = (42, 256, 512, 1024, 2048)
TRAIN_PAIR_FRACS = (0.05, 0.10, 0.25, 0.50, 1.00)
HARD_NEG_KS = (1, 2, 4, 8, 16)
C_GRID = (0.01, 0.1, 1.0)
PRIMARY_FRAC = 0.10
GEOMETRY_RESOLUTION = 96

CHECKPOINTS = (
    {
        "label": "submitted_pareto_v17",
        "path": "results/6750024_pareto_v17/bidir_hybrid/best.pt",
        "role": "confirmatory",
    },
    {
        "label": "updated_pareto_v28",
        "path": (
            "results/7397288_pareto_v28/"
            "prox_hybrid_dense_k256_hier16_synsoft_sharp_rank01/best.pt"
        ),
        "role": "secondary",
    },
)

METHODS = (
    "raw_linear",
    "pretrained_linear",
    "random_init_linear",
    "geometry_linear",
    "raw_plus_geometry_linear",
    "pretrained_plus_geometry_linear",
    "random_init_plus_geometry_linear",
)

PRIMARY_COMPARISONS = (
    ("pretrained_linear", "raw_linear"),
    ("pretrained_linear", "random_init_linear"),
    ("pretrained_plus_geometry_linear", "geometry_linear"),
    ("pretrained_plus_geometry_linear", "raw_plus_geometry_linear"),
    ("pretrained_plus_geometry_linear", "random_init_plus_geometry_linear"),
)


def git_head(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_neuron_ids(data_dir: Path) -> list[str]:
    with (data_dir / "neuron_names.csv").open() as handle:
        return [row["name"] for row in csv.DictReader(handle)]


def _read_soma_positions(data_dir: Path, neuron_ids: list[str]) -> np.ndarray:
    by_name = {}
    with (data_dir / "coordinates.csv").open() as handle:
        for row in csv.DictReader(handle):
            by_name[row["name"]] = (
                float(row["x"]),
                float(row["y"]),
                float(row["z"]),
            )
    missing = [name for name in neuron_ids if name not in by_name]
    if missing:
        raise ValueError(f"Missing soma coordinates for {missing[:5]}")
    return np.asarray([by_name[name] for name in neuron_ids], dtype=np.float64)


def _build_dataset(
    cfg,
    neuron_ids: list[str],
    data_dir: Path,
    device: torch.device,
    n_workers: int,
) -> tuple[MorphologyDataset, torch.Tensor, np.ndarray]:
    swc_dir = data_dir / "swc"
    n_neurons = len(neuron_ids)
    varlen_data = None
    if cfg.use_branch_tokens and cfg.variable_length_branches:
        varlen_data = build_branch_sequences_varlen(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            max_segments=cfg.max_branch_segments,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_workers,
            traversal_order=cfg.traversal_order,
            hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
        )
        seq_data = {
            "node_features": torch.zeros(
                n_neurons, 0, cfg.branch_feat_dim
            ),
            "node_mask": torch.zeros(n_neurons, 0, dtype=torch.bool),
            "cable_lengths": varlen_data["cable_lengths"],
        }
    elif cfg.use_branch_tokens:
        seq_data = build_branch_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_branches=cfg.k_branches,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_workers,
            traversal_order=cfg.traversal_order,
        )
    else:
        seq_data = build_growth_ordered_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_nodes=cfg.k_nodes,
            node_feat_dim=cfg.node_feat_dim,
            n_workers=n_workers,
        )

    morpho_features = None
    if cfg.include_morpho_summary:
        morpho_features = _load_celegans_morpho_summary(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            n_workers=n_workers,
        )

    dataset = MorphologyDataset(
        node_features=seq_data["node_features"],
        node_mask=seq_data["node_mask"],
        cable_lengths=seq_data["cable_lengths"],
        neuroblast_ids=torch.zeros(n_neurons, dtype=torch.long),
        nt_probs=torch.zeros(n_neurons, 6),
        soma_positions=torch.zeros(n_neurons, 3),
        path_depths=seq_data.get("path_depths"),
        path_child_indices=seq_data.get("path_child_indices"),
        parent_token_idx=seq_data.get("parent_token_idx"),
        morpho_features=morpho_features,
    )
    if varlen_data is not None:
        dataset.setup_varlen(varlen_data, sort_by_length=False)
        valid_mask = dataset.seq_lengths > 0
        feat_dim = dataset._varlen_node_features[0].shape[-1]
        raw_pooled = torch.zeros(n_neurons, feat_dim)
        for index, features in enumerate(dataset._varlen_node_features):
            if features.numel():
                raw_pooled[index] = features.float().mean(dim=0)
    else:
        valid_mask = seq_data["node_mask"].any(dim=1)
        features = seq_data["node_features"]
        mask = seq_data["node_mask"].unsqueeze(-1).float()
        raw_pooled = (
            (features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        )
    dataset.to_device(device)
    return dataset, valid_mask, raw_pooled.numpy().astype(np.float32)


def prepare_representations(
    checkpoint: Path,
    source_embeddings: Path,
    data_dir: Path,
    device: torch.device,
    n_workers: int,
    random_init_seed: int,
) -> dict[str, np.ndarray]:
    neuron_ids = _read_neuron_ids(data_dir)
    cfg = build_config("configs/celegans_eval_config.py")
    pretrained_model, cfg = load_checkpoint(
        str(checkpoint), cfg, device, eval_mode="faithful"
    )
    del pretrained_model

    dataset, valid_mask, raw_pooled = _build_dataset(
        cfg, neuron_ids, data_dir, device, n_workers
    )

    saved = np.load(source_embeddings)
    observed_ids = saved["neuron_ids"].astype(str).tolist()
    if observed_ids != neuron_ids:
        raise ValueError("Saved pretrained embeddings use a different neuron order")
    pretrained = saved["embeddings"].astype(np.float32)
    saved_valid = saved["valid_mask"].astype(bool)
    if not np.array_equal(saved_valid, valid_mask.cpu().numpy()):
        raise ValueError("Saved pretrained valid mask does not match rebuilt data")

    torch.manual_seed(int(random_init_seed))
    random_model = MorphologyTransformer(cfg).to(device)
    random_model.eval()
    random_embeddings, _, _, _ = encode_all(
        random_model, dataset, device, cfg
    )
    del random_model

    return {
        "raw": raw_pooled,
        "pretrained": pretrained,
        "random_init": random_embeddings.cpu().numpy().astype(np.float32),
        "valid_mask": valid_mask.cpu().numpy().astype(bool),
        "neuron_ids": np.asarray(neuron_ids),
    }


def compute_soft_geometry(
    data_dir: Path,
    neuron_ids: list[str],
    resolution: int = GEOMETRY_RESOLUTION,
    query_workers: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return symmetric continuous pair geometry without a tuned threshold."""
    parsed = []
    all_positions = []
    for name in neuron_ids:
        positions, parents = parse_swc(data_dir / "swc" / f"{name}.swc")
        parsed.append((positions, parents))
        if len(positions):
            all_positions.append(positions)
    if not all_positions:
        raise ValueError("No valid SWC positions found")

    all_positions_array = np.concatenate(all_positions)
    bbox_min = all_positions_array.min(axis=0).astype(np.float64)
    bbox_max = all_positions_array.max(axis=0).astype(np.float64)
    voxel_size = float((bbox_max - bbox_min).max() / resolution)
    n_neurons = len(neuron_ids)

    occupancy = np.zeros(
        (n_neurons, resolution ** 3), dtype=np.bool_
    )
    dilated = np.zeros_like(occupancy)
    voxel_coords = []
    structure = ndimage.generate_binary_structure(3, 1)
    for index, (positions, parents) in enumerate(parsed):
        flat = voxelize_skeleton(
            positions, parents, bbox_min, voxel_size, resolution
        )
        occupancy[index] = flat
        grid = flat.reshape(resolution, resolution, resolution)
        dilated[index] = ndimage.binary_dilation(
            grid, structure=structure, iterations=1
        ).ravel()
        voxel_coords.append(np.argwhere(grid))

    counts = occupancy.sum(axis=1).astype(np.float64)
    dilated_counts = dilated.sum(axis=1).astype(np.float64)
    trees = [
        cKDTree(coords) if len(coords) else None
        for coords in voxel_coords
    ]
    soma = _read_soma_positions(data_dir, neuron_ids)
    geometry = np.zeros((n_neurons, n_neurons, 4), dtype=np.float32)

    for source in range(n_neurons):
        for target in range(source + 1, n_neurons):
            overlap = np.logical_and(
                occupancy[source], occupancy[target]
            ).sum()
            overlap_den = max(min(counts[source], counts[target]), 1.0)
            overlap_frac = float(overlap / overlap_den)

            dilated_overlap = np.logical_and(
                dilated[source], dilated[target]
            ).sum()
            dilated_den = max(
                min(dilated_counts[source], dilated_counts[target]), 1.0
            )
            dilated_frac = float(dilated_overlap / dilated_den)

            coords_source = voxel_coords[source]
            tree_target = trees[target]
            if len(coords_source) and tree_target is not None:
                nearest = tree_target.query(
                    coords_source, k=1, workers=query_workers
                )[0]
                min_arbor_distance = float(nearest.min() * voxel_size)
            else:
                min_arbor_distance = float("nan")

            soma_distance = float(
                np.linalg.norm(soma[source] - soma[target])
            )
            features = np.asarray(
                [
                    np.log1p(soma_distance / 1000.0),
                    np.log1p(min_arbor_distance / 100.0),
                    np.log1p(overlap_frac / 1e-4),
                    np.log1p(dilated_frac / 1e-4),
                ],
                dtype=np.float32,
            )
            geometry[source, target] = features
            geometry[target, source] = features

    if not np.isfinite(geometry).all():
        raise ValueError("Non-finite soft-geometry feature")
    metadata = {
        "feature_names": [
            "log1p_soma_distance_um",
            "log1p_min_arbor_distance_100nm",
            "log1p_overlap_fraction_over_1e-4",
            "log1p_one_voxel_dilated_overlap_fraction_over_1e-4",
        ],
        "resolution": int(resolution),
        "voxel_size_nm": voxel_size,
        "dilation": "one face-connected voxel",
        "thresholding": "none",
    }
    return geometry, metadata


def representation_pair_features(
    representation: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    src = representation[source]
    tgt = representation[target]
    return np.concatenate(
        [src, tgt, np.abs(src - tgt), src * tgt], axis=1
    ).astype(np.float32)


def method_pair_features(
    method: str,
    representations: dict[str, np.ndarray],
    geometry: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    geometry_features = geometry[source, target]
    if method == "geometry_linear":
        return geometry_features

    prefix = method.removesuffix("_plus_geometry_linear").removesuffix(
        "_linear"
    )
    key = {
        "raw": "raw",
        "pretrained": "pretrained",
        "random_init": "random_init",
    }.get(prefix)
    if key is None:
        raise ValueError(f"Unknown method: {method}")
    features = representation_pair_features(
        representations[key], source, target
    )
    if "_plus_geometry_" in method:
        features = np.concatenate([features, geometry_features], axis=1)
    return features


def inner_neuron_masks(
    source: np.ndarray,
    target: np.ndarray,
    labels: np.ndarray,
    seed: int,
    validation_fraction: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build inner masks with no neuron shared across train and validation."""
    neurons = np.unique(np.concatenate([source, target]))
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(neurons)
    n_validation = max(2, int(round(len(shuffled) * validation_fraction)))
    validation_neurons = set(shuffled[:n_validation].tolist())
    is_validation_source = np.fromiter(
        (int(value) in validation_neurons for value in source),
        dtype=bool,
        count=len(source),
    )
    is_validation_target = np.fromiter(
        (int(value) in validation_neurons for value in target),
        dtype=bool,
        count=len(target),
    )
    validation_mask = is_validation_source & is_validation_target
    train_mask = (~is_validation_source) & (~is_validation_target)
    if (
        train_mask.sum() == 0
        or validation_mask.sum() == 0
        or len(np.unique(labels[train_mask])) < 2
        or len(np.unique(labels[validation_mask])) < 2
    ):
        return np.ones(len(source), dtype=bool), np.zeros(
            len(source), dtype=bool
        )
    return train_mask, validation_mask


def _make_classifier(c_value: float, seed: int):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=float(c_value),
            solver="liblinear",
            max_iter=1000,
            random_state=int(seed),
        ),
    )


def fit_nested_logistic(
    train_features: np.ndarray,
    train_source: np.ndarray,
    train_target: np.ndarray,
    train_labels: np.ndarray,
    seed: int,
) -> tuple[Any, float, dict[str, float]]:
    train_mask, validation_mask = inner_neuron_masks(
        train_source, train_target, train_labels, seed
    )
    validation_scores = {}
    selected_c = 1.0
    if validation_mask.any():
        best_auroc = -math.inf
        for c_value in C_GRID:
            classifier = _make_classifier(c_value, seed)
            classifier.fit(
                train_features[train_mask], train_labels[train_mask]
            )
            scores = classifier.decision_function(
                train_features[validation_mask]
            )
            auroc = float(
                roc_auc_score(train_labels[validation_mask], scores)
            )
            validation_scores[str(c_value)] = auroc
            if auroc > best_auroc:
                best_auroc = auroc
                selected_c = float(c_value)
    else:
        validation_scores["fallback"] = float("nan")

    classifier = _make_classifier(selected_c, seed)
    classifier.fit(train_features, train_labels)
    return classifier, selected_c, validation_scores


def _all_pair_arrays(conn_target) -> tuple[np.ndarray, ...]:
    pos_source, pos_target, neg_source, neg_target = (
        conn_target.get_all_pairs()
    )
    return tuple(
        value.cpu().numpy().astype(np.int64)
        for value in (pos_source, pos_target, neg_source, neg_target)
    )


def _score_hard_neg(
    classifier,
    method: str,
    representations: dict[str, np.ndarray],
    geometry: np.ndarray,
    test_neurons: set[int],
    all_pairs: tuple[np.ndarray, ...],
    hard_neg_masks: dict[int, np.ndarray],
) -> dict[str, dict[str, float]]:
    pos_source, pos_target, neg_source, neg_target = all_pairs
    pos_keep = np.fromiter(
        (
            int(source) in test_neurons and int(target) in test_neurons
            for source, target in zip(pos_source, pos_target)
        ),
        dtype=bool,
        count=len(pos_source),
    )
    if not pos_keep.any():
        return {}
    positive_features = method_pair_features(
        method,
        representations,
        geometry,
        pos_source[pos_keep],
        pos_target[pos_keep],
    )
    positive_scores = classifier.decision_function(positive_features)

    output = {}
    for k_value, hard_mask in hard_neg_masks.items():
        neg_keep = hard_mask & np.fromiter(
            (
                int(source) in test_neurons and int(target) in test_neurons
                for source, target in zip(neg_source, neg_target)
            ),
            dtype=bool,
            count=len(neg_source),
        )
        if not neg_keep.any():
            continue
        negative_features = method_pair_features(
            method,
            representations,
            geometry,
            neg_source[neg_keep],
            neg_target[neg_keep],
        )
        negative_scores = classifier.decision_function(negative_features)
        labels = np.concatenate(
            [np.ones(len(positive_scores)), np.zeros(len(negative_scores))]
        )
        scores = np.concatenate([positive_scores, negative_scores])
        output[str(k_value)] = {
            "auroc": float(roc_auc_score(labels, scores)),
            "ap": float(average_precision_score(labels, scores)),
            "n_pos": int(len(positive_scores)),
            "n_neg": int(len(negative_scores)),
        }
    return output


def run_split_seed(
    split_seed: int,
    conn_target,
    representations: dict[str, np.ndarray],
    geometry: np.ndarray,
    soma_positions: np.ndarray,
    n_folds: int,
) -> dict[str, Any]:
    splits = build_kfold_splits(
        conn_target,
        device=torch.device("cpu"),
        valid_mask=torch.from_numpy(representations["valid_mask"]),
        n_folds=n_folds,
        seed=split_seed,
        verbose=False,
    )
    all_pairs = _all_pair_arrays(conn_target)
    hard_neg_masks = {
        int(k): conn_target.get_hard_neg_mask(soma_positions, knn_k=int(k))
        for k in HARD_NEG_KS
    }
    pooled: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {}
    hard_neg: dict[str, dict[str, list[dict[str, float]]]] = {}
    fold_records = []

    for fold_index, base_split in enumerate(splits):
        for fraction in TRAIN_PAIR_FRACS:
            split = _subsample_train_split(
                base_split,
                train_pair_frac=fraction,
                seed=split_seed + fold_index,
            )
            train_source = split["train_src"].cpu().numpy()
            train_target = split["train_tgt"].cpu().numpy()
            train_labels = split["train_labels"].cpu().numpy()
            test_source = split["test_src"].cpu().numpy()
            test_target = split["test_tgt"].cpu().numpy()
            test_labels = split["test_labels"].cpu().numpy()
            test_neurons = set(
                np.unique(np.concatenate([test_source, test_target])).tolist()
            )

            for method in METHODS:
                train_features = method_pair_features(
                    method,
                    representations,
                    geometry,
                    train_source,
                    train_target,
                )
                test_features = method_pair_features(
                    method,
                    representations,
                    geometry,
                    test_source,
                    test_target,
                )
                fit_seed = split_seed * 100 + fold_index
                classifier, selected_c, inner_scores = fit_nested_logistic(
                    train_features,
                    train_source,
                    train_target,
                    train_labels,
                    fit_seed,
                )
                test_scores = classifier.decision_function(test_features)
                fraction_key = str(float(fraction))
                method_pool = pooled.setdefault(method, {}).setdefault(
                    fraction_key, {"labels": [], "scores": []}
                )
                method_pool["labels"].append(test_labels)
                method_pool["scores"].append(test_scores)

                fold_record = {
                    "fold": int(fold_index),
                    "fraction": float(fraction),
                    "method": method,
                    "selected_c": selected_c,
                    "inner_validation_auroc": inner_scores,
                    "test_auroc": float(
                        roc_auc_score(test_labels, test_scores)
                    ),
                    "test_ap": float(
                        average_precision_score(test_labels, test_scores)
                    ),
                    "n_train": int(len(train_labels)),
                    "n_test": int(len(test_labels)),
                }
                if math.isclose(fraction, 1.0):
                    fold_hard_neg = _score_hard_neg(
                        classifier,
                        method,
                        representations,
                        geometry,
                        test_neurons,
                        all_pairs,
                        hard_neg_masks,
                    )
                    fold_record["hard_neg"] = fold_hard_neg
                    for k_value, metrics in fold_hard_neg.items():
                        hard_neg.setdefault(method, {}).setdefault(
                            k_value, []
                        ).append(metrics)
                fold_records.append(fold_record)

    seed_metrics = {}
    for method, fractions in pooled.items():
        seed_metrics[method] = {}
        for fraction, values in fractions.items():
            labels = np.concatenate(values["labels"])
            scores = np.concatenate(values["scores"])
            seed_metrics[method][fraction] = {
                "auroc": float(roc_auc_score(labels, scores)),
                "ap": float(average_precision_score(labels, scores)),
                "n_pairs": int(len(labels)),
            }

    seed_hard_neg = {}
    for method, by_k in hard_neg.items():
        seed_hard_neg[method] = {}
        for k_value, rows in by_k.items():
            seed_hard_neg[method][k_value] = {
                "auroc": float(np.mean([row["auroc"] for row in rows])),
                "ap": float(np.mean([row["ap"] for row in rows])),
                "n_folds": len(rows),
            }
    return {
        "split_seed": int(split_seed),
        "metrics": seed_metrics,
        "hard_neg": seed_hard_neg,
        "fold_records": fold_records,
    }


def _mean_ci(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) > 1:
        se = float(stats.sem(array))
        low, high = stats.t.interval(
            0.95, len(array) - 1, loc=mean, scale=se
        )
    else:
        se = 0.0
        low = high = mean
    return {
        "n": int(len(array)),
        "mean": mean,
        "se": se,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "values": array.tolist(),
    }


def paired_comparison(
    left_values: list[float], right_values: list[float]
) -> dict[str, Any]:
    left = np.asarray(left_values, dtype=np.float64)
    right = np.asarray(right_values, dtype=np.float64)
    delta = left - right
    result = _mean_ci(delta.tolist())
    result["p_value"] = float(stats.ttest_rel(left, right).pvalue)
    return result


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    n_values = len(p_values)
    for rank, index in enumerate(order):
        candidate = (n_values - rank) * float(p_values[index])
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def aggregate_cell(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    methods = {}
    for method in METHODS:
        methods[method] = {}
        for fraction in TRAIN_PAIR_FRACS:
            key = str(float(fraction))
            values = [
                row["metrics"][method][key]["auroc"]
                for row in seed_results
            ]
            methods[method][key] = _mean_ci(values)

    hard_neg = {}
    for method in METHODS:
        hard_neg[method] = {}
        for k_value in HARD_NEG_KS:
            key = str(k_value)
            values = [
                row["hard_neg"][method][key]["auroc"]
                for row in seed_results
                if key in row["hard_neg"].get(method, {})
            ]
            hard_neg[method][key] = _mean_ci(values) if values else {}

    comparisons = {}
    for left, right in PRIMARY_COMPARISONS:
        comparisons[f"{left}_minus_{right}"] = {}
        for fraction in TRAIN_PAIR_FRACS:
            key = str(float(fraction))
            left_values = methods[left][key]["values"]
            right_values = methods[right][key]["values"]
            comparisons[f"{left}_minus_{right}"][key] = paired_comparison(
                left_values, right_values
            )
    return {
        "methods": methods,
        "hard_neg": hard_neg,
        "comparisons": comparisons,
        "seed_results": seed_results,
    }


def add_primary_holm(summary: dict[str, Any]) -> None:
    cell = summary["cells"]["submitted_pareto_v17"]
    fraction_key = str(float(PRIMARY_FRAC))
    rows = [
        cell["comparisons"][f"{left}_minus_{right}"][fraction_key]
        for left, right in PRIMARY_COMPARISONS
    ]
    adjusted = holm_adjust([row["p_value"] for row in rows])
    for row, adjusted_p in zip(rows, adjusted):
        row["holm_p"] = float(adjusted_p)


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# C. elegans Low-Capacity and Soft-Geometry Transfer Panel",
        "",
        (
            "Confirmatory endpoint: submitted checkpoint at 10% labels. "
            "All tuning is neuron-disjoint and confined to outer training neurons."
        ),
        "",
    ]
    fraction_key = str(float(PRIMARY_FRAC))
    for label, cell in summary["cells"].items():
        role = next(
            checkpoint["role"]
            for checkpoint in CHECKPOINTS
            if checkpoint["label"] == label
        )
        lines.extend(
            [
                f"## {label} ({role})",
                "",
                "| Method | 10% AUROC | 95% CI | 100% AUROC |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for method in METHODS:
            primary = cell["methods"][method][fraction_key]
            full = cell["methods"][method]["1.0"]
            lines.append(
                f"| {method} | {primary['mean']:.4f} | "
                f"[{primary['ci95_low']:.4f}, {primary['ci95_high']:.4f}] | "
                f"{full['mean']:.4f} |"
            )
        lines.extend(
            [
                "",
                "| Locked comparison at 10% | Delta | 95% CI | p | Holm p |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for left, right in PRIMARY_COMPARISONS:
            comparison = cell["comparisons"][
                f"{left}_minus_{right}"
            ][fraction_key]
            holm = comparison.get("holm_p")
            holm_text = f"{holm:.4g}" if holm is not None else "secondary"
            lines.append(
                f"| {left} - {right} | {comparison['mean']:+.4f} | "
                f"[{comparison['ci95_low']:+.4f}, "
                f"{comparison['ci95_high']:+.4f}] | "
                f"{comparison['p_value']:.4g} | {holm_text} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument(
        "--source-result-root",
        default="results/neurips_rebuttal_celegans_v1",
    )
    parser.add_argument(
        "--output-root",
        default=f"results/{PANEL}",
    )
    parser.add_argument("--data-dir", default=os.environ.get("CONNECTOFORMER_CELEGANS_DIR", "data/celegans_witvliet"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--random-init-seed", type=int, default=0)
    parser.add_argument("--describe", action="store_true")
    return parser.parse_args()


def _resolve_under(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def main() -> None:
    args = parse_args()
    if args.describe:
        print(
            json.dumps(
                {
                    "panel": PANEL,
                    "checkpoints": CHECKPOINTS,
                    "methods": METHODS,
                    "split_seeds": SPLIT_SEEDS,
                    "train_pair_fracs": TRAIN_PAIR_FRACS,
                    "hard_neg_ks": HARD_NEG_KS,
                    "c_grid": C_GRID,
                    "primary_fraction": PRIMARY_FRAC,
                    "primary_comparisons": PRIMARY_COMPARISONS,
                    "geometry_resolution": GEOMETRY_RESOLUTION,
                },
                indent=2,
            )
        )
        return

    repo_dir = Path(args.repo_dir).expanduser().resolve()
    artifact_root = (
        Path(args.artifact_root).expanduser().resolve()
        if args.artifact_root
        else repo_dir
    )
    source_result_root = _resolve_under(repo_dir, args.source_result_root)
    output_root = _resolve_under(repo_dir, args.output_root)
    data_dir = _resolve_under(repo_dir, args.data_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    neuron_ids = _read_neuron_ids(data_dir)
    geometry, geometry_metadata = compute_soft_geometry(
        data_dir,
        neuron_ids,
        resolution=GEOMETRY_RESOLUTION,
        query_workers=max(1, args.n_workers),
    )
    soma_positions = _read_soma_positions(data_dir, neuron_ids)
    conn_target = CelegansConnectivityTarget(str(data_dir))

    summary: dict[str, Any] = {
        "panel": PANEL,
        "git_commit": git_head(repo_dir),
        "protocol": {
            "confirmatory_checkpoint": "submitted_pareto_v17",
            "confirmatory_fraction": PRIMARY_FRAC,
            "primary_comparisons": PRIMARY_COMPARISONS,
            "holm_family_size": len(PRIMARY_COMPARISONS),
            "split_seeds": SPLIT_SEEDS,
            "n_folds": int(args.n_folds),
            "train_pair_fracs": TRAIN_PAIR_FRACS,
            "hard_neg_ks": HARD_NEG_KS,
            "c_grid": C_GRID,
            "inner_validation": "20% neurons within outer training neurons",
            "outer_evaluation": "five-fold neuron-disjoint CV",
        },
        "geometry": geometry_metadata,
        "cells": {},
    }

    for checkpoint_spec in CHECKPOINTS:
        label = checkpoint_spec["label"]
        checkpoint = artifact_root / checkpoint_spec["path"]
        source_embeddings = (
            source_result_root
            / f"{label}__faithful__split42"
            / "embeddings.npz"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not source_embeddings.is_file():
            raise FileNotFoundError(source_embeddings)

        print(f"\n=== {label} ===", flush=True)
        representations = prepare_representations(
            checkpoint=checkpoint,
            source_embeddings=source_embeddings,
            data_dir=data_dir,
            device=device,
            n_workers=max(0, args.n_workers),
            random_init_seed=args.random_init_seed,
        )
        if representations["neuron_ids"].astype(str).tolist() != neuron_ids:
            raise ValueError("Prepared representation neuron order mismatch")

        seed_results = []
        for split_seed in SPLIT_SEEDS:
            print(f"  split seed {split_seed}", flush=True)
            seed_results.append(
                run_split_seed(
                    split_seed=split_seed,
                    conn_target=conn_target,
                    representations=representations,
                    geometry=geometry,
                    soma_positions=soma_positions,
                    n_folds=args.n_folds,
                )
            )
        cell = aggregate_cell(seed_results)
        cell["role"] = checkpoint_spec["role"]
        cell["checkpoint"] = str(checkpoint)
        cell["checkpoint_sha256"] = sha256_file(checkpoint)
        cell["source_embeddings"] = str(source_embeddings)
        summary["cells"][label] = cell

        partial_path = output_root / f"{label}_partial.json"
        partial_path.write_text(json.dumps(cell, indent=2))

    add_primary_holm(summary)
    summary_path = output_root / "summary.json"
    markdown_path = output_root / "summary.md"
    summary_path.write_text(json.dumps(summary, indent=2))
    write_markdown(summary, markdown_path)
    print(f"\nWrote {summary_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
