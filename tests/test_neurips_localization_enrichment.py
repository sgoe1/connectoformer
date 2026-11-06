import numpy as np

from scripts.summarize_neurips_localization_enrichment import (
    random_hit_probability,
    summarize_side,
)


def _record(pair_index, hit, precision, n_tokens, n_positive):
    metrics = {
        "n_tokens": n_tokens,
        "n_selected_unique": n_tokens,
        "n_positive_selected": n_positive,
        "hit_at_10": hit,
        "precision_at_10": precision,
    }
    return {
        "pair_index": pair_index,
        "source_index": pair_index,
        "target_index": pair_index + 10,
        "pre": metrics,
        "post": metrics,
    }


def test_random_hit_probability_matches_simple_cases():
    assert random_hit_probability(10, 1, 10) == 1.0
    assert random_hit_probability(100, 0, 10) == 0.0
    assert np.isclose(random_hit_probability(4, 1, 2), 0.5)


def test_summary_uses_pair_conditional_null():
    summary = summarize_side(
        [
            _record(0, 1.0, 0.1, 100, 1),
            _record(1, 0.0, 0.0, 100, 2),
        ],
        "pre",
        bootstrap_replicates=0,
        seed=1,
    )

    expected_hit = np.mean([
        random_hit_probability(100, 1),
        random_hit_probability(100, 2),
    ])
    assert summary["n_pairs"] == 2
    assert summary["hit_at_10"]["observed"] == 0.5
    assert np.isclose(
        summary["hit_at_10"]["conditional_random"],
        expected_hit,
    )
    assert np.isclose(
        summary["precision_at_10"]["conditional_random"],
        0.015,
    )
