import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.neurips_beta_tau_ordering import (
    _require_checkpoint_epoch,
    _require_wandb_completion_evidence,
    directed_beta_tau_grid,
    direction_metrics,
    paired_beta_tau_grid,
    paired_direction_comparison,
    summarize_ordering,
    verify_matched_configs,
)


def test_verify_matched_configs_rejects_split_mismatch():
    transformer = SimpleNamespace(
        conn_split_mode="cv_4fold",
        cv_fold=3,
        random_seed=256,
        directed=True,
        hard_negative_frac=0.5,
    )
    mlp = SimpleNamespace(**vars(transformer))
    verify_matched_configs(transformer, mlp)

    mlp.cv_fold = 2
    with pytest.raises(ValueError, match="cv_fold"):
        verify_matched_configs(transformer, mlp)


def test_require_checkpoint_epoch_rejects_unfinished(tmp_path):
    checkpoint = tmp_path / "latest.pt"
    import torch

    torch.save({"epoch": 12}, checkpoint)
    with pytest.raises(ValueError, match="unfinished"):
        _require_checkpoint_epoch(str(checkpoint), 99, "Transformer")

    record = _require_checkpoint_epoch(str(checkpoint), 12, "Transformer")
    assert record["epoch"] == 12
    assert record["minimum_epoch"] == 12


def test_require_wandb_completion_evidence_matches_checkpoint_config(tmp_path):
    config = SimpleNamespace(
        wandb_run_name="matched-run",
        conn_split_mode="cv_4fold",
        cv_fold=3,
        random_seed=256,
        directed=True,
        hard_negative_frac=0.5,
        baseline_mode="mlp_token_stats_morpho",
    )
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "info": {
                            "id": "run-id",
                            "name": "matched-run",
                            "state": "finished",
                        },
                        "config": {
                            key: getattr(config, key)
                            for key in (
                                "conn_split_mode",
                                "cv_fold",
                                "random_seed",
                                "directed",
                                "hard_negative_frac",
                                "baseline_mode",
                            )
                        },
                        "summary": {"epoch": 575},
                    }
                ]
            }
        )
    )

    record = _require_wandb_completion_evidence(
        str(evidence),
        "matched-run",
        config,
    )
    assert record["state"] == "finished"
    assert record["reported_epoch"] == 575


def test_require_wandb_completion_evidence_accepts_complete_crashed_run(
    tmp_path,
):
    config = SimpleNamespace(
        wandb_run_name="transformer-run",
        conn_split_mode="cv_4fold",
        cv_fold=2,
        random_seed=1024,
        directed=True,
        hard_negative_frac=0.5,
        baseline_mode="",
    )
    required_metrics = (
        "eval/test_auroc",
        "eval/stratified/hard_neg_auroc",
        "eval/stratified/in_type_hard_neg_auroc",
    )
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "info": {
                            "id": "run-id",
                            "name": "transformer-run",
                            "state": "crashed",
                        },
                        "config": {
                            key: getattr(config, key)
                            for key in (
                                "conn_split_mode",
                                "cv_fold",
                                "random_seed",
                                "directed",
                                "hard_negative_frac",
                                "baseline_mode",
                            )
                        },
                        "summary": {
                            "epoch": 1000,
                            **{key: 0.8 for key in required_metrics},
                        },
                    }
                ]
            }
        )
    )

    record = _require_wandb_completion_evidence(
        str(evidence),
        "transformer-run",
        config,
        require_finished_state=False,
        minimum_reported_epoch=1000,
        required_summary_keys=required_metrics,
    )
    assert record["state"] == "crashed"
    assert record["reported_epoch"] == 1000


def test_require_wandb_completion_evidence_rejects_nonfinished(tmp_path):
    config = SimpleNamespace(
        wandb_run_name="matched-run",
        conn_split_mode="cv_4fold",
        cv_fold=3,
        random_seed=256,
        directed=True,
        hard_negative_frac=0.5,
        baseline_mode="mlp_token_stats_morpho",
    )
    evidence = tmp_path / "evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "info": {
                            "id": "run-id",
                            "name": "matched-run",
                            "state": "crashed",
                        },
                        "config": {},
                    }
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="state"):
        _require_wandb_completion_evidence(
            str(evidence),
            "matched-run",
            config,
        )


def test_direction_metrics_exclude_reciprocals_from_pairwise_statistic():
    metrics = direction_metrics(
        np.asarray([3.0, 1.0, 10.0]),
        np.asarray([1.0, 2.0, -10.0]),
        np.asarray([False, False, True]),
    )

    assert metrics["n_directed_edges"] == 3
    assert metrics["n_nonreciprocal_edges"] == 2
    assert metrics["n_reciprocal_edges"] == 1
    assert metrics["pairwise_direction_accuracy"] == 0.5


def test_symmetric_pair_offset_preserves_pairwise_but_can_change_pooled_auroc():
    forward = np.asarray([0.9, 0.8])
    reverse = np.asarray([0.7, 0.1])
    reciprocal = np.asarray([False, False])
    baseline = direction_metrics(forward, reverse, reciprocal)
    shifted = direction_metrics(
        forward + np.asarray([0.0, 100.0]),
        reverse + np.asarray([0.0, 100.0]),
        reciprocal,
    )

    assert shifted["pairwise_direction_accuracy"] == baseline[
        "pairwise_direction_accuracy"
    ]
    assert shifted["pairwise_mean_margin"] == pytest.approx(
        baseline["pairwise_mean_margin"]
    )
    assert shifted["pooled_directed_auroc"] != baseline["pooled_directed_auroc"]


def test_direction_beta_tau_grid_preserves_pairwise_accuracy():
    rows = directed_beta_tau_grid(
        np.asarray([2.0, 1.0]),
        np.asarray([1.0, 2.0]),
        np.asarray([0.01, 0.9]),
        np.asarray([False, False]),
        betas=(0.0, 1.0),
        taus=(1e-4,),
    )

    assert len(rows) == 2
    assert rows[0]["pairwise_direction_accuracy"] == 0.5
    assert rows[1]["pairwise_direction_accuracy"] == 0.5


def test_paired_direction_comparison_reports_architecture_delta():
    result = paired_direction_comparison(
        np.asarray([2.0, 2.0]),
        np.asarray([1.0, 1.0]),
        np.asarray([2.0, 0.0]),
        np.asarray([1.0, 1.0]),
        np.asarray([False, False]),
    )

    assert result["transformer"]["pairwise_direction_accuracy"] == 1.0
    assert result["mlp"]["pairwise_direction_accuracy"] == 0.5
    assert result["transformer_minus_mlp"]["pairwise_direction_accuracy"] == 0.5


def test_paired_grid_reports_transformer_minus_mlp_and_sign_change():
    labels = np.array([1, 1, 0, 0, 0, 0])
    strata = np.array(
        [
            "positive",
            "positive",
            "uniform_negative",
            "uniform_negative",
            "hard_negative",
            "hard_negative",
        ]
    )
    transformer = np.array([2.0, 1.0, 0.0, -1.0, 3.0, 2.0])
    mlp = np.array([1.0, 0.5, 0.0, -1.0, 0.0, -1.0])
    overlap = np.array([1e-3, 1e-5, 1e-3, 1e-5, 1e-3, 1e-5])

    rows = paired_beta_tau_grid(
        labels,
        transformer,
        mlp,
        overlap,
        strata,
        betas=(0.0, 1.0),
        taus=(1e-4,),
    )

    assert len(rows) == 4
    for row in rows:
        assert row["transformer_minus_mlp_auroc"] == pytest.approx(
            row["transformer_auroc"] - row["mlp_auroc"]
        )

    summaries = summarize_ordering(
        paired_beta_tau_grid(
            labels,
            transformer,
            mlp,
            overlap,
            strata,
        )
    )
    assert {row["negative_stratum"] for row in summaries} == {
        "uniform_negative",
        "hard_negative",
    }
