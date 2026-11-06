from types import SimpleNamespace

import numpy as np
import torch

from eval.eval_neurips_projection_control import (
    build_restriction_panel,
    choose_cache_orientations,
    filter_orientations_with_swc,
    projection_stats,
    resolve_swc_dir,
)
from eval.neurips_fixed_localization import (
    paired_bootstrap_delta,
    score_pair_variant,
    side_localization_metrics,
)


def test_side_metrics_count_unique_proximity_selections():
    metrics = side_localization_metrics(
        marginals=torch.tensor([0.9, 0.8, 0.7, 0.6]),
        labels=torch.tensor([1.0, 1.0, 0.0, 0.0]),
        valid_mask=torch.ones(4, dtype=torch.bool),
        full_positive_count=2,
        selected_indices=torch.tensor([3, 3, 5, 8]),
    )

    assert metrics["n_selected_unique"] == 3
    assert metrics["n_positive_selected"] == 2
    assert metrics["n_positive_selected_unique"] == 1
    assert metrics["selection_recall"] == 0.5


def test_cache_orientation_prefers_forward_and_falls_back_to_reverse():
    cache = {
        "M_MAX": 10,
        "pair_keys": torch.tensor([12, 34, 65], dtype=torch.long),
        "pair_offsets": torch.tensor([0, 2, 5, 6], dtype=torch.long),
    }
    choices = choose_cache_orientations(
        cache,
        torch.tensor([1, 5]),
        torch.tensor([2, 6]),
    )

    assert choices[0]["directed_key"] == 12
    assert choices[0]["reversed"] is False
    assert choices[0]["cache_range"] == (0, 2)
    assert choices[1]["directed_key"] == 65
    assert choices[1]["reversed"] is True


def test_projection_filter_excludes_pairs_with_missing_swc(tmp_path):
    neuron_ids = [101, 202, 303]
    (tmp_path / "101.swc").touch()
    (tmp_path / "202.swc").touch()
    orientations = [
        {"source": 0, "target": 1},
        {"source": 1, "target": 2},
    ]

    filtered, missing = filter_orientations_with_swc(
        orientations, neuron_ids, tmp_path
    )

    assert filtered == [orientations[0]]
    assert missing == {2}


def test_projection_swc_dir_falls_back_when_checkpoint_value_is_empty(tmp_path):
    default = tmp_path / "default"
    override = tmp_path / "override"

    assert resolve_swc_dir("", "", default) == default
    assert resolve_swc_dir(override, "", default) == override


def test_pair_scoring_pads_labels_when_budget_exceeds_shorter_side():
    class FakeScorer:
        def score_pairs_with_marginals(self, *args, **kwargs):
            del args, kwargs
            return (
                torch.tensor([0.0]),
                torch.tensor([[0.9, 0.2, 0.0, 0.0]]),
                torch.tensor([[0.8, 0.1, 0.0, 0.0]]),
                None,
                None,
                torch.tensor([[True, True, True, True]]),
                torch.tensor([[True, True, False, False]]),
            )

        def _gather_label_tokens(self, labels, selection_idx, selection_mask):
            assert selection_idx is None
            return labels, selection_mask

    pre, post = score_pair_variant(
        FakeScorer(),
        source_hidden=torch.zeros(4, 2),
        target_hidden=torch.zeros(2, 2),
        source_positions=torch.zeros(4, 3),
        target_positions=torch.zeros(2, 3),
        source_labels=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        target_labels=torch.tensor([1.0, 0.0]),
        device=torch.device("cpu"),
        score_k=512,
    )

    assert pre["n_tokens"] == 4
    assert post["n_tokens"] == 2
    assert post["n_positive_full"] == 1


def test_projection_stats_use_assigned_token_and_summary_type():
    stats = projection_stats(
        raw_coordinates=np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0]]),
        token_indices=np.array([0, 1]),
        token_positions=np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        token_scales=np.array([100.0, 300.0]),
        token_types=np.array([0, 1]),
    )

    assert stats["projection_nm_median"] == 1.5
    assert stats["segment_scale_nm_median"] == 200.0
    assert stats["summary_assignment_fraction"] == 0.5


def test_paired_bootstrap_reports_right_minus_left():
    result = paired_bootstrap_delta(
        np.array([0.2, 0.4]),
        np.array([0.3, 0.7]),
        replicates=100,
        seed=3,
    )

    assert result["n"] == 2
    assert np.isclose(result["delta"], 0.2)
    assert result["ci95"][0] <= result["delta"] <= result["ci95"][1]


def test_projection_panel_applies_both_side_common_support():
    def record(pre_projection, post_projection, value):
        side = {
            "projection_nm_p90": pre_projection,
            "segment_scale_nm_median": 100.0,
            "auroc": value,
            "precision_at_10": value,
            "recall_at_10": value,
            "hit_at_10": value,
            "reciprocal_rank": value,
        }
        other = dict(side)
        other["projection_nm_p90"] = post_projection
        other["auroc"] = value + 0.1
        return {"pre": side, "post": other}

    panel = build_restriction_panel(
        [record(100.0, 200.0, 0.5), record(300.0, 600.0, 0.4)],
        bootstrap_replicates=0,
        seed=1,
    )

    restricted = panel["physical_projection_thresholds_nm"]["500"]
    assert restricted["n_pairs"] == 1
    assert np.isclose(restricted["metrics"]["auroc"]["delta"], 0.1)
