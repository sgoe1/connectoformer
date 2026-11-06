import math

import pytest

from scripts.eval_neurips_checkpoint import build_eval_log, resolve_sweep_arm


def test_resolve_sweep_arm_preserves_sweep_state_namespace():
    sweep_name, arm_name = resolve_sweep_arm(
        "configs/neurips_group_disjoint_sweep.py",
        25,
    )

    assert sweep_name == "neurips_group_disjoint_v1"
    assert arm_name == "parallel_head__motif__fold0"


def test_build_eval_log_marks_checkpoint_only_full_eval():
    log = build_eval_log(
        checkpoint_epoch=999,
        test_metrics={"auroc": 0.8, "ap": 0.7, "loss": 0.4},
        stratified_metrics={
            "hard_neg_auroc": 0.75,
            "hard_neg_ap": 0.72,
            "in_type_hard_neg_auroc": 0.73,
            "in_type_hard_neg_ap": 0.71,
            "ignored_detail": 123,
        },
    )

    assert log["epoch"] == 1000
    assert log["eval/is_full"] == 1.0
    assert log["eval/checkpoint_only_repair"] == 1.0
    assert log["eval/stratified/hard_neg_auroc"] == 0.75
    assert "eval/stratified/ignored_detail" not in log


def test_build_eval_log_rejects_missing_or_nonfinite_endpoint():
    metrics = {
        "hard_neg_auroc": 0.75,
        "hard_neg_ap": 0.72,
        "in_type_hard_neg_auroc": math.nan,
        "in_type_hard_neg_ap": 0.71,
    }
    with pytest.raises(RuntimeError, match="not finite"):
        build_eval_log(
            checkpoint_epoch=949,
            test_metrics={"auroc": 0.8, "ap": 0.7, "loss": 0.4},
            stratified_metrics=metrics,
        )
