import numpy as np
import pytest

from scripts.neurips_exact_type_paired import summarize_exact_type_pairs


def _panel():
    return {
        "labels": np.asarray([1, 1, 0, 0] * 3),
        "source_types": np.asarray([1] * 4 + [2] * 4 + [3] * 4),
        "target_types": np.asarray([4] * 4 + [5] * 4 + [6] * 4),
        "connectoformer_scores": np.asarray(
            [0.9, 0.8, 0.2, 0.1, 0.9, 0.8, 0.2, 0.1, 0.9, 0.8, 0.2, 0.1]
        ),
        "mlp_scores": np.asarray(
            [0.9, 0.8, 0.2, 0.1, 0.9, 0.4, 0.8, 0.1, 0.6, 0.5, 0.4, 0.3]
        ),
    }


def test_exact_type_summary_reports_paired_macro_difference():
    panel = _panel()
    summary = summarize_exact_type_pairs(**panel)

    assert summary["n_type_pairs"] == 3
    assert summary["macro"]["connectoformer_auroc"] == 1.0
    assert summary["macro"]["mlp_auroc"] < 1.0
    assert summary["macro"]["connectoformer_minus_mlp_auroc"] > 0.0
    assert summary["macro"]["n_connectoformer_better"] == 1
    assert summary["macro"]["n_tied"] == 2
    assert summary["macro"]["paired_interval"]["lower"] is not None


def test_exact_type_summary_rejects_unpaired_arrays():
    panel = _panel()
    panel["mlp_scores"] = panel["mlp_scores"][:-1]

    with pytest.raises(ValueError, match="not aligned"):
        summarize_exact_type_pairs(**panel)


def test_exact_type_summary_rejects_cell_missing_a_class():
    panel = _panel()
    panel["labels"][:4] = 1

    with pytest.raises(ValueError, match="lacks one class"):
        summarize_exact_type_pairs(**panel)
