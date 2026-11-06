import numpy as np
import torch

from eval.celegans.witvliet_dataset import (
    EXPECTED_SHA256,
    NATURE2021_REVISION,
    SKEL_URL_TEMPLATE,
    SYN_URL_TEMPLATE,
)
from eval.celegans.probe import _subsample_train_split
from scripts.celegans_feature_attribution import (
    FEATURE_NAMES,
    PRIMARY_FAMILY_ABLATIONS,
    apply_ablation,
    build_ablation_panel,
    restore_dataset,
    snapshot_dataset,
    weighted_auroc_batch,
)
from scripts.neurips_rebuttal_celegans_sweep import ARMS, SPLIT_SEEDS
from scripts.celegans_soft_geometry_transfer import (
    C_GRID,
    HARD_NEG_KS,
    METHODS,
    PRIMARY_COMPARISONS,
    PRIMARY_FRAC,
    TRAIN_PAIR_FRACS,
    holm_adjust,
    inner_neuron_masks,
    method_pair_features,
    representation_pair_features,
)
from connectoformer.data import MorphologyDataset


def _toy_split():
    labels = torch.cat([torch.ones(20), torch.zeros(60)])
    ids = torch.arange(len(labels))
    return {
        "train_src_full": ids,
        "train_tgt_full": ids + 100,
        "train_labels_full": labels,
        "test_src": torch.tensor([0, 1]),
        "test_tgt": torch.tensor([2, 3]),
        "test_labels": torch.tensor([1.0, 0.0]),
        "n_test_pos": 1,
        "n_test_neg": 1,
    }


def test_few_shot_subsets_are_nested_for_fixed_seed():
    split = _toy_split()
    small = _subsample_train_split(split, train_pair_frac=0.25, seed=42)
    large = _subsample_train_split(split, train_pair_frac=0.50, seed=42)

    assert set(small["train_src"].tolist()) <= set(large["train_src"].tolist())


def test_celegans_rebuttal_panel_is_locked():
    faithful = [arm for arm in ARMS if arm["eval_mode"] == "faithful"]
    diagnostics = [arm for arm in ARMS if arm["eval_mode"] == "pure-token"]

    assert len(ARMS) == 11
    assert len(faithful) == 2 * len(SPLIT_SEEDS)
    assert len(diagnostics) == 1
    assert {arm["split_seed"] for arm in faithful} == set(SPLIT_SEEDS)
    assert sum(arm["confirmatory"] for arm in faithful) == len(SPLIT_SEEDS)


def test_witvliet_dataset_source_is_content_pinned():
    assert len(NATURE2021_REVISION) == 40
    assert NATURE2021_REVISION in SKEL_URL_TEMPLATE
    assert NATURE2021_REVISION in SYN_URL_TEMPLATE
    assert "master" not in SKEL_URL_TEMPLATE
    assert "master" not in SYN_URL_TEMPLATE
    assert len(EXPECTED_SHA256[(8, "skeletons")]) == 64
    assert len(EXPECTED_SHA256[(8, "synapses")]) == 64


def _toy_morphology_dataset():
    dataset = MorphologyDataset(
        node_features=torch.ones(2, 3, len(FEATURE_NAMES)),
        node_mask=torch.ones(2, 3, dtype=torch.bool),
        cable_lengths=torch.ones(2),
        neuroblast_ids=torch.zeros(2, dtype=torch.long),
        nt_probs=torch.zeros(2, 6),
        soma_positions=torch.zeros(2, 3),
        path_depths=torch.tensor([[0, 1, 2], [0, 1, 1]]),
        path_child_indices=torch.tensor([[0, 0, 1], [0, 1, 0]]),
        morpho_features=torch.ones(2, 25),
    )
    return dataset


def test_celegans_attribution_family_groups_cover_expected_inputs():
    by_name = {arm["name"]: arm for arm in PRIMARY_FAMILY_ABLATIONS}

    assert tuple(by_name["local_direction"]["dims"]) == (0, 1, 2)
    assert tuple(by_name["scalar_morphometrics"]["dims"]) == tuple(range(3, 15))
    assert tuple(by_name["absolute_midpoint"]["dims"]) == (15, 16, 17)
    assert by_name["tree_path_encoding"]["kind"] == "tree_path"


def test_celegans_attribution_ablation_is_restorable():
    dataset = _toy_morphology_dataset()
    snapshot = snapshot_dataset(dataset)
    apply_ablation(dataset, PRIMARY_FAMILY_ABLATIONS[1])
    apply_ablation(dataset, PRIMARY_FAMILY_ABLATIONS[3])

    assert torch.count_nonzero(dataset.node_features[:, :, 3:15]) == 0
    assert torch.count_nonzero(dataset.path_depths) == 0
    assert torch.count_nonzero(dataset.path_child_indices) == 0

    restore_dataset(dataset, snapshot)
    assert torch.all(dataset.node_features == 1)
    assert torch.equal(
        dataset.path_depths, torch.tensor([[0, 1, 2], [0, 1, 1]])
    )
    assert torch.equal(
        dataset.path_child_indices, torch.tensor([[0, 0, 1], [0, 1, 0]])
    )


def test_celegans_attribution_has_targeted_interaction():
    dataset = _toy_morphology_dataset()
    panel = build_ablation_panel({"run_dimensions": False}, dataset)
    interaction = next(
        arm for arm in panel if arm["name"] == "absolute_midpoint_plus_tree_path"
    )

    apply_ablation(dataset, interaction)

    assert torch.count_nonzero(dataset.node_features[:, :, 15:18]) == 0
    assert torch.count_nonzero(dataset.path_depths) == 0
    assert torch.count_nonzero(dataset.path_child_indices) == 0


def test_weighted_auroc_batch_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score

    scores = torch.tensor([0.1, 0.2, 0.2, 0.9]).numpy()
    labels = torch.tensor([0, 1, 0, 1]).numpy()
    weights = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],
        [2.0, 0.5, 3.0, 1.5],
    ]).numpy()

    observed = weighted_auroc_batch(scores, labels, weights)
    expected = [
        roc_auc_score(labels, scores, sample_weight=row)
        for row in weights
    ]
    np.testing.assert_allclose(observed, expected, atol=1e-12)


def test_soft_geometry_transfer_panel_is_locked():
    assert PRIMARY_FRAC == 0.10
    assert TRAIN_PAIR_FRACS == (0.05, 0.10, 0.25, 0.50, 1.00)
    assert HARD_NEG_KS == (1, 2, 4, 8, 16)
    assert C_GRID == (0.01, 0.1, 1.0)
    assert len(METHODS) == 7
    assert len(PRIMARY_COMPARISONS) == 5


def test_representation_pair_features_preserve_direction():
    representation = torch.tensor(
        [[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]]
    ).numpy()
    source = torch.tensor([0, 1]).numpy()
    target = torch.tensor([1, 2]).numpy()

    observed = representation_pair_features(
        representation, source, target
    )

    assert observed.shape == (2, 8)
    assert observed[0].tolist() == [
        1.0, 2.0, 3.0, 5.0, 2.0, 3.0, 3.0, 10.0
    ]


def test_geometry_fusion_adds_only_locked_pair_features():
    representations = {
        "raw": torch.arange(12, dtype=torch.float32).reshape(3, 4).numpy(),
        "pretrained": torch.arange(
            12, dtype=torch.float32
        ).reshape(3, 4).numpy(),
        "random_init": torch.arange(
            12, dtype=torch.float32
        ).reshape(3, 4).numpy(),
    }
    geometry = torch.zeros(3, 3, 4).numpy()
    geometry[0, 1] = torch.tensor([1.0, 2.0, 3.0, 4.0]).numpy()
    source = torch.tensor([0]).numpy()
    target = torch.tensor([1]).numpy()

    geometry_only = method_pair_features(
        "geometry_linear", representations, geometry, source, target
    )
    fused = method_pair_features(
        "pretrained_plus_geometry_linear",
        representations,
        geometry,
        source,
        target,
    )

    assert geometry_only.shape == (1, 4)
    assert fused.shape == (1, 20)
    assert fused[0, -4:].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_inner_probe_tuning_has_no_shared_neurons():
    pairs = [(i, j) for i in range(40) for j in range(40) if i != j]
    source = np.asarray([i for i, _ in pairs], dtype=np.int64)
    target = np.asarray([j for _, j in pairs], dtype=np.int64)
    labels = np.asarray(
        [float((i + j) % 3 == 0) for i, j in pairs],
        dtype=np.float64,
    )

    train_mask, validation_mask = inner_neuron_masks(
        source, target, labels, seed=42
    )
    train_neurons = set(source[train_mask]) | set(target[train_mask])
    validation_neurons = (
        set(source[validation_mask]) | set(target[validation_mask])
    )

    assert train_neurons
    assert validation_neurons
    assert train_neurons.isdisjoint(validation_neurons)


def test_holm_adjust_is_monotone_in_sorted_order():
    p_values = [0.04, 0.001, 0.02, 0.20]
    adjusted = holm_adjust(p_values)
    ordered = sorted(zip(p_values, adjusted))

    assert all(
        ordered[index][1] <= ordered[index + 1][1]
        for index in range(len(ordered) - 1)
    )
    assert all(p <= q <= 1.0 for p, q in zip(p_values, adjusted))
