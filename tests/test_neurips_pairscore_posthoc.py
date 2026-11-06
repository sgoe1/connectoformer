import numpy as np

from scripts.neurips_pairscore_posthoc import (
    apply_log_barrier_numpy,
    prior_shift_probabilities,
    weighted_review_points,
)


def test_log_barrier_is_zero_above_tau_and_penalizes_below():
    logits = np.array([1.0, 1.0, 1.0])
    overlap = np.array([1e-3, 1e-4, 1e-5])
    fused = apply_log_barrier_numpy(logits, overlap, beta=2.0, tau=1e-4)
    np.testing.assert_allclose(fused[:2], [1.0, 1.0])
    assert fused[2] < 1.0


def test_prior_shift_maps_zero_logit_to_population_prior():
    probs = prior_shift_probabilities(np.array([0.0]), 0.00019)
    np.testing.assert_allclose(probs, [0.00019], rtol=1e-10)


def test_weighted_review_precision_respects_population_prior():
    labels = np.array([1, 1, 0, 0])
    perfect = weighted_review_points(labels, [4, 3, 2, 1], 0.01, (0.01,))
    assert perfect[0]["precision"] == 1.0
    assert perfect[0]["recall"] == 1.0

    reversed_rows = weighted_review_points(labels, [1, 2, 3, 4], 0.01, (0.5,))
    assert reversed_rows[0]["precision"] == 0.0
