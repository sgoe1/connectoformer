import json

import pytest

from scripts.aggregate_neurips_paired_inference import aggregate_summaries


def _write_summary(path, seed, fold, direction_delta, grid_delta=0.1):
    summary = {
        "manifest": {
            "git_head": "abc123",
            "transformer_checkpoint": f"transformer-{seed}-{fold}.pt",
            "mlp_checkpoint": f"mlp-{seed}-{fold}.pt",
            "matched_config": {
                "random_seed": {"transformer": seed, "mlp": seed},
                "cv_fold": {"transformer": fold, "mlp": fold},
            },
        },
        "direction_discrimination": {
            "transformer_minus_mlp": {
                "pooled_directed_auroc": direction_delta,
                "pairwise_direction_accuracy": direction_delta / 2,
                "pairwise_mean_margin": direction_delta * 2,
            }
        },
        "beta_tau_grid": {
            "rows": [
                {
                    "negative_stratum": "hard_negative",
                    "beta": 1.0,
                    "tau": 1e-4,
                    "transformer_minus_mlp_auroc": grid_delta,
                    "transformer_minus_mlp_average_precision": (
                        grid_delta / 2
                    ),
                }
            ]
        },
    }
    path.write_text(json.dumps(summary))
    return path


def test_partial_partitions_are_diagnostic_only(tmp_path):
    paths = [
        _write_summary(tmp_path / f"summary-{fold}.json", 42, fold, 0.01)
        for fold in (0, 1, 2)
    ]
    result = aggregate_summaries(paths, (42, 137), (0, 1, 2, 3))

    assert result["release_status"] == "insufficient_no_complete_seed"
    assert result["n_partitions"] == 3
    assert result["n_complete_seeds"] == 0
    assert result["complete_seed_aggregate"] == {}
    assert result["missing_folds_by_seed"]["42"] == [3]


def test_balances_folds_within_seed_before_seed_aggregate(tmp_path):
    paths = []
    for seed, deltas in (
        (42, (0.0, 0.0, 0.0, 0.4)),
        (137, (0.2, 0.2, 0.2, 0.2)),
    ):
        for fold, delta in enumerate(deltas):
            paths.append(
                _write_summary(
                    tmp_path / f"summary-{seed}-{fold}.json",
                    seed,
                    fold,
                    delta,
                    grid_delta=delta,
                )
            )

    result = aggregate_summaries(paths, (42, 137), (0, 1, 2, 3))
    endpoint = result["complete_seed_aggregate"][
        "direction/pooled_directed_auroc_delta"
    ]

    assert result["release_status"] == "complete_repeated_seed_panel"
    assert result["complete_seed_means"]["42"][
        "direction/pooled_directed_auroc_delta"
    ] == pytest.approx(0.1)
    assert result["complete_seed_means"]["137"][
        "direction/pooled_directed_auroc_delta"
    ] == pytest.approx(0.2)
    assert endpoint["mean"] == pytest.approx(0.15)
    assert endpoint["ci_95"] is not None


def test_rejects_duplicate_partition(tmp_path):
    first = _write_summary(tmp_path / "first.json", 42, 0, 0.1)
    second = _write_summary(tmp_path / "second.json", 42, 0, 0.2)

    with pytest.raises(ValueError, match="duplicate"):
        aggregate_summaries([first, second], (42,), (0, 1, 2, 3))
