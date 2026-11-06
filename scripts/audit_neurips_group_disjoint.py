#!/usr/bin/env python3
"""Audit fold support and whole-group leakage before GPU submission."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from connectoformer.paths import FLYWIRE_DATA_DIR, FLYWIRE_FILES
from connectoformer.loaders import load_connections, load_neuron_coordinates
from connectoformer.group_splits import (
    balanced_group_folds,
    load_or_build_morphology_motif_labels,
    neuron_id_order_sha256,
)
from connectoformer.neuroblast import _build_neuroblast_assignments


N_FOLDS = 5
GROUP_SEED = 20260726
OPTIMIZATION_SEED = 42
N_MOTIFS = 32
VAL_FRAC = 0.10


def _unique_directed_pairs(connections, neuron_ids):
    rid_to_idx = {root_id: idx for idx, root_id in enumerate(neuron_ids)}
    pre = connections["pre_root_id"].map(rid_to_idx)
    post = connections["post_root_id"].map(rid_to_idx)
    valid = pre.notna() & post.notna()
    pair_array = np.column_stack([
        pre[valid].astype(np.int64).to_numpy(),
        post[valid].astype(np.int64).to_numpy(),
    ])
    pair_array = pair_array[pair_array[:, 0] != pair_array[:, 1]]
    return np.unique(pair_array, axis=0)


def _audit_definition(name, labels, eligible_group_ids, pairs):
    labels = np.asarray(labels, dtype=np.int64)
    assignment = balanced_group_folds(
        labels,
        n_folds=N_FOLDS,
        seed=GROUP_SEED,
        eligible_group_ids=eligible_group_ids,
    )
    folds = []
    held_out_union = set()
    for fold in range(N_FOLDS):
        test_groups = {
            group_id
            for group_id, assigned_fold in assignment.items()
            if assigned_fold == fold
        }
        held_out_union.update(test_groups)
        test_mask = np.isin(labels, sorted(test_groups))
        train_pool = np.flatnonzero(~test_mask)
        val_rng = np.random.RandomState(
            OPTIMIZATION_SEED + 9_973 + fold * 31)
        val_count = int(len(train_pool) * VAL_FRAC)
        val_indices = set(
            train_pool[val_rng.permutation(len(train_pool))[:val_count]].tolist()
        )
        val_mask = np.zeros(len(labels), dtype=bool)
        if val_indices:
            val_mask[list(val_indices)] = True
        train_mask = ~test_mask & ~val_mask

        src = pairs[:, 0]
        tgt = pairs[:, 1]
        train_pairs = int(np.sum(train_mask[src] & train_mask[tgt]))
        val_pairs = int(np.sum(val_mask[src] & val_mask[tgt]))
        test_pairs = int(np.sum(test_mask[src] & test_mask[tgt]))
        cross_pairs = int(len(pairs) - train_pairs - val_pairs - test_pairs)
        folds.append({
            "fold": fold,
            "heldout_group_ids": sorted(test_groups),
            "n_heldout_groups": len(test_groups),
            "train_neurons": int(train_mask.sum()),
            "val_neurons": int(val_mask.sum()),
            "test_neurons": int(test_mask.sum()),
            "train_positive_pairs": train_pairs,
            "val_positive_pairs": val_pairs,
            "test_positive_pairs": test_pairs,
            "cross_positive_pairs": cross_pairs,
        })

    expected_groups = set(assignment)
    if held_out_union != expected_groups:
        raise RuntimeError(f"{name}: not every eligible group is held out")
    if any(fold["test_positive_pairs"] == 0 for fold in folds):
        raise RuntimeError(f"{name}: at least one fold has no positive test pairs")
    return {
        "name": name,
        "n_eligible_groups": len(assignment),
        "fold_assignment": {
            str(group_id): int(fold)
            for group_id, fold in sorted(assignment.items())
        },
        "folds": folds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--cache-dir", default=str(FLYWIRE_DATA_DIR))
    args = parser.parse_args()

    coordinates = load_neuron_coordinates()
    connections = load_connections(use_threshold=True)
    connected_ids = (
        set(connections["pre_root_id"]) | set(connections["post_root_id"])
    )
    neuron_ids = sorted(set(coordinates.index) & connected_ids)
    filtered = connections[
        connections["pre_root_id"].isin(neuron_ids)
        & connections["post_root_id"].isin(neuron_ids)
    ]
    pairs = _unique_directed_pairs(filtered, neuron_ids)

    classification = pd.read_csv(FLYWIRE_FILES["classification"])
    neurons = pd.read_csv(FLYWIRE_FILES["neurons"])
    lineage_labels, _, group_names = _build_neuroblast_assignments(
        neuron_ids, classification, neurons)
    lineage_eligible = [
        group_id
        for group_id, group_name in enumerate(group_names)
        if group_name.startswith("hemi:")
    ]

    cache_dir = Path(args.cache_dir)
    motif_labels, motif_metadata = load_or_build_morphology_motif_labels(
        neuron_ids=neuron_ids,
        raw_feature_cache=str(cache_dir / "morpho_summary_features.pt"),
        motif_cache=str(
            cache_dir
            / f"morphology_motif_labels_K{N_MOTIFS}_seed{GROUP_SEED}.pt"
        ),
        n_clusters=N_MOTIFS,
        seed=GROUP_SEED,
    )
    motif_eligible = sorted(
        int(group_id)
        for group_id in np.unique(motif_labels)
        if group_id >= 0
    )

    result = {
        "definition": {
            "n_folds": N_FOLDS,
            "group_seed": GROUP_SEED,
            "optimization_seed": OPTIMIZATION_SEED,
            "motif_n_clusters": N_MOTIFS,
            "val_frac": VAL_FRAC,
            "directed": True,
            "neuron_id_order_sha256": neuron_id_order_sha256(neuron_ids),
            "n_neurons": len(neuron_ids),
            "n_unique_directed_positive_pairs": len(pairs),
            "motif_definition": motif_metadata["definition"],
        },
        "lineage": _audit_definition(
            "lineage",
            lineage_labels.numpy(),
            lineage_eligible,
            pairs,
        ),
        "motif": _audit_definition(
            "motif",
            motif_labels,
            motif_eligible,
            pairs,
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output.with_suffix(".pt"))
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
