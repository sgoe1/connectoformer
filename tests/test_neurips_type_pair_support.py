import numpy as np

from scripts.audit_neurips_type_pair_support import audit_type_pair_support


def _artifact():
    return {
        "stratum": np.asarray(
            [
                "type_positive",
                "type_positive",
                "type_negative",
                "type_negative",
                "type_positive",
                "type_positive",
                "type_negative",
                "type_negative",
                "positive",
            ]
        ),
        "label": np.asarray([1, 1, 0, 0, 1, 1, 0, 0, 1]),
        "source_type_id": np.asarray([1, 1, 1, 1, 2, 2, 2, 2, -1]),
        "target_type_id": np.asarray([3, 3, 3, 3, 4, 4, 4, 4, -1]),
        "arbor_overlap": np.asarray(
            [0.8, 0.7, 0.0, 0.0, 0.6, 0.4, 0.3, 0.2, 0.9]
        ),
        "morphology_logit": np.asarray(
            [0.8, 0.7, 0.2, 0.1, 0.6, 0.4, 0.5, 0.3, 0.9]
        ),
    }


def test_support_audit_separates_type_rows_and_reports_zero_overlap():
    summary = audit_type_pair_support(
        _artifact(),
        min_restricted_per_class=1,
        thresholds=(0.0, 0.05),
        support_cuts=(1, 2, 3),
    )

    assert summary["n_rows"] == 8
    assert summary["n_evaluable_type_pairs"] == 2
    assert summary["macro"]["arbor_auroc"] == 1.0
    assert summary["pooled"]["negative_overlap"]["zero_fraction"] == 0.5
    assert summary["support_sensitivity"][1]["n_evaluable_type_pairs"] == 2
    assert summary["support_sensitivity"][2]["n_evaluable_type_pairs"] == 0


def test_nonzero_overlap_restriction_exposes_supported_cells_only():
    summary = audit_type_pair_support(
        _artifact(),
        min_restricted_per_class=1,
        thresholds=(0.0,),
        support_cuts=(1,),
    )

    restricted = summary["restricted_overlap_sensitivity"][0]
    assert restricted["n_evaluable_type_pairs"] == 1
    assert restricted["macro_auroc"] == 1.0
    assert restricted["rows"][0]["source_type_id"] == 2
