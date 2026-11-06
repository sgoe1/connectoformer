"""Leakage and determinism tests for whole-group rebuttal controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from connectoformer.conn_target import FlyWireConnectivityTarget
from connectoformer.group_splits import (
    balanced_group_folds,
    load_or_build_morphology_motif_labels,
)


def test_balanced_group_folds_are_deterministic_and_cover_groups_once():
    labels = np.repeat(np.arange(10), np.arange(1, 11))
    first = balanced_group_folds(labels, n_folds=5, seed=17)
    second = balanced_group_folds(labels, n_folds=5, seed=17)

    assert first == second
    assert set(first) == set(range(10))
    assert set(first.values()) == set(range(5))

    fold_sizes = [
        sum(int(np.sum(labels == group_id))
            for group_id, fold_id in first.items() if fold_id == fold)
        for fold in range(5)
    ]
    assert max(fold_sizes) - min(fold_sizes) <= labels.max() + 1


def test_motif_labels_are_connectivity_blind_cached_and_aligned(tmp_path):
    neuron_ids = list(range(100, 112))
    raw = torch.tensor([
        [float(index), float(index % 3), float(index // 3)]
        for index in range(len(neuron_ids))
    ])
    raw_cache = tmp_path / "raw.pt"
    motif_cache = tmp_path / "motifs.pt"
    torch.save({
        "raw_features": raw,
        "valid": torch.ones(len(neuron_ids), dtype=torch.bool),
    }, raw_cache)

    labels, metadata = load_or_build_morphology_motif_labels(
        neuron_ids=neuron_ids,
        raw_feature_cache=str(raw_cache),
        motif_cache=str(motif_cache),
        n_clusters=3,
        seed=23,
    )
    cached_labels, cached_metadata = load_or_build_morphology_motif_labels(
        neuron_ids=neuron_ids,
        raw_feature_cache=str(raw_cache),
        motif_cache=str(motif_cache),
        n_clusters=3,
        seed=23,
    )

    assert np.array_equal(labels, cached_labels)
    assert set(labels) == {0, 1, 2}
    assert metadata["definition"] == cached_metadata["definition"]
    assert "connectivity" in metadata["definition"]


def test_group_kfold_target_has_no_test_family_in_fit_partitions():
    group_labels = np.repeat(np.arange(5), 4)
    neuron_ids = list(range(len(group_labels)))
    rows = []
    for group_id in range(5):
        members = np.flatnonzero(group_labels == group_id)
        for source, target in zip(members[:-1], members[1:]):
            rows.append({
                "pre_root_id": neuron_ids[int(source)],
                "post_root_id": neuron_ids[int(target)],
                "syn_count": 1,
            })
    connections = pd.DataFrame(rows)
    heldout_across_folds = set()

    for fold in range(5):
        target = FlyWireConnectivityTarget(
            connections_df=connections,
            neuron_ids=neuron_ids,
            soma_positions=torch.arange(
                len(neuron_ids) * 3, dtype=torch.float32).reshape(-1, 3),
            split_mode="lineage_kfold",
            directed=True,
            group_labels=group_labels,
            eligible_group_ids=range(5),
            group_n_folds=5,
            group_fold=fold,
            group_seed=31,
            val_frac=0.0,
        )
        heldout = set(target._heldout_group_ids)
        heldout_across_folds.update(heldout)
        train_groups = set(group_labels[target._train_neuron_indices])
        test_groups = set(group_labels[target._test_neuron_indices])

        assert heldout == test_groups
        assert train_groups.isdisjoint(test_groups)
        assert target.test_pairs
        assert all(
            group_labels[source] in heldout
            and group_labels[target_idx] in heldout
            for source, target_idx in target.test_pairs
        )

    assert heldout_across_folds == set(range(5))
