from types import SimpleNamespace

import pytest
import torch

from connectoformer.feature_masking import (
    apply_ablation,
    restore_dataset,
    snapshot_dataset,
)


def _fixed_dataset():
    return SimpleNamespace(
        node_features=torch.ones(2, 3, 18),
        path_depths=torch.ones(2, 3, dtype=torch.long),
        path_child_indices=torch.ones(2, 3, dtype=torch.long),
        morpho_features=torch.ones(2, 25),
        is_varlen=False,
    )


def _varlen_dataset():
    return SimpleNamespace(
        node_features=torch.ones(2, 1, 18),
        path_depths=torch.ones(2, 1, dtype=torch.long),
        path_child_indices=torch.ones(2, 1, dtype=torch.long),
        morpho_features=torch.ones(2, 25),
        is_varlen=True,
        _varlen_node_features=[torch.ones(2, 18), torch.ones(3, 18)],
        _varlen_path_depths=[
            torch.ones(2, dtype=torch.long),
            torch.ones(3, dtype=torch.long),
        ],
        _varlen_path_child_indices=[
            torch.ones(2, dtype=torch.long),
            torch.ones(3, dtype=torch.long),
        ],
    )


@pytest.mark.parametrize("dataset_factory", [_fixed_dataset, _varlen_dataset])
def test_composite_mask_and_restore(dataset_factory):
    dataset = dataset_factory()
    snapshot = snapshot_dataset(dataset)

    apply_ablation(
        dataset,
        {
            "kind": "composite",
            "components": (
                {"kind": "feature_dims", "dims": tuple(range(3, 15))},
                {"kind": "morpho_summary"},
                {"kind": "tree_path"},
            ),
        },
    )

    features = (
        dataset._varlen_node_features[0]
        if dataset.is_varlen
        else dataset.node_features[0]
    )
    assert torch.count_nonzero(features[:, 3:15]) == 0
    assert torch.count_nonzero(dataset.morpho_features) == 0
    if dataset.is_varlen:
        assert torch.count_nonzero(dataset._varlen_path_depths[0]) == 0
    else:
        assert torch.count_nonzero(dataset.path_depths) == 0

    restore_dataset(dataset, snapshot)
    features = (
        dataset._varlen_node_features[0]
        if dataset.is_varlen
        else dataset.node_features[0]
    )
    assert torch.all(features == 1)
    assert torch.all(dataset.morpho_features == 1)


def test_mask_rejects_missing_dimension():
    dataset = _fixed_dataset()
    with pytest.raises(ValueError, match="unavailable"):
        apply_ablation(dataset, {"kind": "feature_dims", "dims": (18,)})
