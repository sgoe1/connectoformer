from types import SimpleNamespace

import torch

from eval.eval_coordinate_frame import (
    apply_coordinate_variant,
    coordinate_variants,
    snapshot_midpoints,
)


def _fake_dataset():
    fixed = torch.zeros(2, 3, 18)
    fixed[0, 0, 15:18] = torch.tensor([1.0, 2.0, 3.0])
    fixed[1, 0, 15:18] = torch.tensor([-4.0, 5.0, -6.0])
    varlen = [
        torch.zeros(2, 18),
        torch.zeros(1, 18),
    ]
    varlen[0][0, 15:18] = torch.tensor([2.0, 3.0, 4.0])
    varlen[1][0, 15:18] = torch.tensor([-1.0, 4.0, 7.0])
    return SimpleNamespace(
        node_features=fixed,
        _varlen_node_features=varlen,
    )


def test_axis_swap_resets_from_original_for_fixed_and_varlen():
    dataset = _fake_dataset()
    snapshot = snapshot_midpoints(dataset)
    variants = coordinate_variants()

    apply_coordinate_variant(dataset, snapshot, variants["sign_flip_xyz"])
    apply_coordinate_variant(dataset, snapshot, variants["axis_swap_xy"])

    assert torch.equal(
        dataset.node_features[0, 0, 15:18],
        torch.tensor([2.0, 1.0, 3.0]),
    )
    assert torch.equal(
        dataset._varlen_node_features[0][0, 15:18],
        torch.tensor([3.0, 2.0, 4.0]),
    )


def test_no_position_zeros_only_midpoint_dimensions():
    dataset = _fake_dataset()
    dataset.node_features[..., 3] = 9.0
    snapshot = snapshot_midpoints(dataset)

    apply_coordinate_variant(
        dataset,
        snapshot,
        coordinate_variants()["no_position"],
    )

    assert torch.count_nonzero(dataset.node_features[..., 15:18]) == 0
    assert torch.count_nonzero(
        dataset._varlen_node_features[0][..., 15:18]
    ) == 0
    assert torch.all(dataset.node_features[..., 3] == 9.0)


def test_proper_rotation_variants_are_orthogonal():
    variants = coordinate_variants()
    for name in (
        "rotation_z_90",
        "rotation_dorsoventral_z_180",
        "rotation_oblique_60",
    ):
        matrix = variants[name]
        assert torch.allclose(matrix @ matrix.T, torch.eye(3), atol=1e-6)
        assert torch.isclose(torch.det(matrix), torch.tensor(1.0), atol=1e-6)


def test_dorsoventral_yaw_180_flips_xy_and_preserves_z():
    dataset = _fake_dataset()
    snapshot = snapshot_midpoints(dataset)

    apply_coordinate_variant(
        dataset,
        snapshot,
        coordinate_variants()["rotation_dorsoventral_z_180"],
    )

    assert torch.equal(
        dataset.node_features[0, 0, 15:18],
        torch.tensor([-1.0, -2.0, 3.0]),
    )
