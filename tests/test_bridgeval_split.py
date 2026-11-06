"""The Region split (spatial_inverse_bridgeval) keeps the spatial_inverse test
set and holds out the optic/central bridge classes as validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from connectoformer.conn_target import FlyWireConnectivityTarget

BRIDGE = {"visual_projection", "visual_centrifugal"}


def _target(split_mode):
    rng = np.random.RandomState(0)
    labels = (["optic"] * 30 + ["visual_projection"] * 12 + ["visual_centrifugal"] * 6
              + ["central"] * 40 + ["sensory"] * 8 + ["unknown"] * 4)
    ids = list(range(1000, 1000 + len(labels)))
    pre, post = rng.randint(0, len(ids), 3000), rng.randint(0, len(ids), 3000)
    keep = pre != post
    df = pd.DataFrame({"pre_root_id": np.asarray(ids)[pre[keep]],
                       "post_root_id": np.asarray(ids)[post[keep]],
                       "syn_count": 5, "neuropil": "ME_L"})
    target = FlyWireConnectivityTarget(
        df, ids, torch.randn(len(ids), 3), split_mode=split_mode,
        neuron_labels=dict(enumerate(labels)), directed=True, val_frac=0.1)
    return target, np.asarray(labels)


def test_bridgeval_keeps_spatial_inverse_test_set():
    base, _ = _target("spatial_inverse")
    bridge, _ = _target("spatial_inverse_bridgeval")
    np.testing.assert_array_equal(base._test_neuron_indices,
                                  bridge._test_neuron_indices)
    assert sorted(base.test_pairs) == sorted(bridge.test_pairs)


def test_bridgeval_partitions_are_class_defined_and_disjoint():
    bridge, labels = _target("spatial_inverse_bridgeval")
    assert set(labels[bridge._val_neuron_indices]) == BRIDGE
    assert len(bridge._val_neuron_indices) == 18
    assert set(labels[bridge._train_neuron_indices]) == {"central", "sensory", "unknown"}
    assert len(bridge._train_neuron_indices) == 52
    assert set(labels[bridge._test_neuron_indices]) == {"optic"}

    parts = {s: set(getattr(bridge, f"_{s}_neuron_indices").tolist())
             for s in ("train", "val", "test")}
    assert not (parts["train"] & parts["val"])
    assert not (parts["train"] & parts["test"])
    assert not (parts["val"] & parts["test"])
    for split, keep in parts.items():
        assert all(i in keep and j in keep
                   for i, j in getattr(bridge, f"{split}_pairs"))


def test_bridgeval_ignores_val_frac_carve():
    # The val partition is the bridge classes, whatever val_frac says.
    bridge, labels = _target("spatial_inverse_bridgeval")
    assert set(labels[bridge._val_neuron_indices]) == BRIDGE
    assert not BRIDGE & set(labels[bridge._train_neuron_indices])


def test_bridge_val_requires_inverse():
    target = object.__new__(FlyWireConnectivityTarget)
    target.M = 0
    with pytest.raises(ValueError, match="inverse"):
        target._split_spatial({}, inverse=False, bridge_val=True)
