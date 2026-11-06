"""Statistics and loading tests for the camera-ready Table 2 aggregator."""

from __future__ import annotations

import json
import math

import pytest
from scipy.stats import ttest_rel

from scripts.aggregate_camera_ready_table2 import (
    CONTRASTS, ENDPOINTS, _load_study, holm, load_runs, mean_se, paired_effect,
    render_markdown, replicate_values, summarize,
)

STUDY = _load_study()
SEEDS = STUDY.SEEDS


def test_random_units_average_folds_within_seed():
    rows = [{"series": "m", "split": "random", "endpoint": "hard", "seed": seed,
             "fold": fold, "value": i + fold}
            for i, seed in enumerate(SEEDS) for fold in range(4)]
    assert replicate_values(rows, "m", "random", "hard", SEEDS) == [1.5, 2.5, 3.5, 4.5, 5.5]
    summary = mean_se([1.5, 2.5, 3.5, 4.5, 5.5])
    assert summary["se"] == pytest.approx(math.sqrt(2.5) / math.sqrt(5))
    with pytest.raises(ValueError):
        replicate_values(rows[:-1], "m", "random", "hard", SEEDS)
    with pytest.raises(ValueError):
        replicate_values(rows[:-1] + [rows[0]], "m", "random", "hard", SEEDS)


def test_paired_effect_matches_paired_t_test():
    a = [0.81, 0.83, 0.80, 0.84, 0.82]
    b = [0.79, 0.80, 0.80, 0.81, 0.78]
    effect = paired_effect(a, b)
    assert effect["p"] == pytest.approx(ttest_rel(a, b).pvalue)
    assert effect["mean"] == pytest.approx(0.024)
    assert effect["ci_low"] < effect["mean"] < effect["ci_high"]
    assert effect["a_wins"] == 4


def test_holm_step_down():
    # Sorted p = .01, .02, .04 -> 3*.01, 2*.02, 1*.04, made monotone.
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def _write_endpoints(root, rule_offset=0.0):
    for arm in STUDY.SWEEP:
        base = 0.6 + 0.01 * list(STUDY.RECIPES).index(arm["recipe"]) + 0.001 * SEEDS.index(arm["seed"])
        metrics = {e: {"auroc": base + 0.002 * i, "ap": base} for i, e in enumerate(ENDPOINTS)}
        rules = {rule: {e: {"auroc": 0.5 + 0.01 * j
                            + (rule_offset if arm["recipe"] == "tokens" else 0.0),
                            "ap": 0.5}
                        for e in ENDPOINTS}
                 for j, rule in enumerate(("hemilineage", "soma_proximity", "arbor_overlap"))}
        path = root / arm["name"]
        path.mkdir(parents=True)
        (path / "endpoint.json").write_text(json.dumps(
            {"arm": arm, "selection": "val_auroc", "metrics": metrics, "rules": rules}))


def test_end_to_end_on_synthetic_endpoints(tmp_path):
    _write_endpoints(tmp_path)
    rows = load_runs(tmp_path, STUDY.SWEEP)
    summary = summarize(rows, SEEDS)
    # 13 table rows x 3 splits x 3 endpoints; 7 contrasts x 3 splits x 3 endpoints.
    assert len(summary["cells"]) == 13 * 9
    assert len(summary["paired_effects"]) == len(CONTRASTS) * 9
    cell = summary["cells"]["conditioned|ball|hard"]
    assert cell["mean"] == pytest.approx(0.6 + 0.04 + 0.002 + 0.002)
    assert "Tokens only - 54-D MLP" in render_markdown(summary, "auroc")


def test_rule_baselines_must_agree_across_recipes(tmp_path):
    _write_endpoints(tmp_path, rule_offset=0.01)
    with pytest.raises(ValueError, match="differs across recipes"):
        load_runs(tmp_path, STUDY.SWEEP)


def test_missing_arms_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_runs(tmp_path, STUDY.SWEEP)
