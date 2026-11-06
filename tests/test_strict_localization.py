import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from scripts.summarize_strict_localization import (
    build_tables,
    dyadic_variance,
    format_tables,
    random_hit_probability,
    select_populations,
    summarize_population,
)


def _brute_force_hit(n_tokens, positives, k):
    hits = [bool(set(top) & positives)
            for top in combinations(range(n_tokens), k)]
    return sum(hits) / len(hits)


def test_random_hit_matches_enumeration_and_closed_form():
    for n_tokens, n_positive, k in [(6, 1, 1), (6, 2, 3), (7, 3, 2), (5, 0, 2)]:
        expected = _brute_force_hit(n_tokens, set(range(n_positive)), k)
        assert np.isclose(random_hit_probability(n_tokens, n_positive, k), expected)
        closed = 1 - math.comb(n_tokens - n_positive, k) / math.comb(n_tokens, k)
        assert np.isclose(random_hit_probability(n_tokens, n_positive, k), closed)
    # Fewer negatives than k guarantees a hit.
    assert random_hit_probability(10, 8, 3) == 1.0
    with pytest.raises(ValueError):
        random_hit_probability(5, 1, 6)
    with pytest.raises(ValueError):
        random_hit_probability(5.0, 1, 1)


def test_dyadic_variance_reduces_to_row_variance_without_shared_neurons():
    values = np.array([1.0, 0.0, 1.0, 1.0])
    influence = (values - values.mean()) / len(values)
    src, tgt = np.array([1, 3, 5, 7]), np.array([2, 4, 6, 8])
    assert np.isclose(dyadic_variance(influence, src, tgt), influence @ influence)


def test_dyadic_variance_groups_reciprocal_dyads_and_shared_endpoints():
    influence = np.array([0.1, 0.2, -0.3])
    # Rows 0 and 1 are reciprocal (one dyad); row 2 shares neuron 1.
    src, tgt = np.array([1, 2, 1]), np.array([2, 1, 3])
    node = {1: 0.1 + 0.2 - 0.3, 2: 0.1 + 0.2, 3: -0.3}
    pair = {(1, 2): 0.3, (1, 3): -0.3}
    expected = sum(v * v for v in node.values()) - sum(v * v for v in pair.values())
    assert np.isclose(dyadic_variance(influence, src, tgt), expected)
    with pytest.raises(ValueError):
        dyadic_variance(influence[:1], np.array([4]), np.array([4]))


def _side(hit, k_eff, n_syn):
    out = {"hop_to_nearest": 0 if hit else 2, "n_syn_tokens": n_syn, "K_eff": k_eff}
    for k in (1, 3, 5, 10):
        if k <= k_eff:
            out[f"hit@{k}"] = int(hit)
    for h in range(4):
        out[f"within_{h}_hop"] = int(out["hop_to_nearest"] <= h)
    return out


def _rows():
    spec = [  # (src, tgt, src_len, tgt_len, pre_hit, post_hit)
        (1, 2, 20, 30, 1, 0), (1, 3, 20, 3000, 1, 1), (4, 5, 12, 40, 0, 0),
        (6, 2, 2500, 30, 1, 0), (7, 8, 50, 8, 0, 1), (9, 10, 15, 25, 1, 0),
    ]
    return [{"source_index": s, "target_index": t, "source_root_id": 100 + s,
             "target_root_id": 100 + t, "source_length": ls, "target_length": lt,
             "pre": _side(a, ls, 2), "post": _side(b, lt, 1), "has_pair_labels": True}
            for s, t, ls, lt, a, b in spec]


def test_populations_and_population_summary():
    rows = _rows()
    panels = select_populations(rows, token_cap=2048)
    assert len(panels["legacy_full"]) == 6
    assert len(panels["eligible_only"]) == 4

    result = summarize_population(rows)
    hit1 = result["metrics"]["hit@1"]
    assert np.isclose(hit1["pre"]["observed"], 4 / 6)
    assert np.isclose(hit1["post"]["observed"], 2 / 6)
    expected_random = np.mean([2 / r["source_length"] for r in rows])
    assert np.isclose(hit1["pre"]["random"], expected_random)
    assert np.isclose(hit1["pre"]["excess_over_random"], 4 / 6 - expected_random)
    lo, hi = hit1["pre"]["observed_interval"]
    assert lo < hit1["pre"]["observed"] < hi
    assert np.isclose(hit1["pre_minus_post"]["observed"], 2 / 6)
    # Hit@10 is undefined for the 8-token side, so that row is excluded.
    assert result["metrics"]["hit@10"]["n_pairs"] == 5


def test_missing_labels_require_explicit_treatment():
    rows = _rows()
    rows[0]["post"] = None
    with pytest.raises(ValueError):
        summarize_population(rows)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_build_tables_from_rescoring_directory(tmp_path):
    rows = _rows()
    keys = ("source_index", "target_index", "source_root_id", "target_root_id",
            "source_length", "target_length")
    np.savez_compressed(tmp_path / "panel.npz",
                        **{key: np.array([r[key] for r in rows]) for key in keys})
    (tmp_path / "pair_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"checkpoint_sha256": "c" * 64, "label_cache_sha256": "l" * 64,
                "panel_sha256": _sha(tmp_path / "panel.npz")}
    summary = {side: {"n_sides": 6, **{
        f"hit@{k}": float(np.mean([r[side][f"hit@{k}"] for r in rows
                                   if f"hit@{k}" in r[side]])) for k in (1, 3, 5, 10)}}
        for side in ("pre", "post")}
    summary.update(n_pairs=6, records_sha256=_sha(tmp_path / "pair_records.jsonl"),
                   manifest=manifest)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "summary.json").write_text(json.dumps(summary))

    result = build_tables(tmp_path)
    assert result["n_above_cap"] == 2
    assert result["panels"]["eligible_only"]["n_pairs"] == 4
    assert "Presynaptic" in format_tables(result)

    # Any edit to the records after rescoring is rejected.
    (tmp_path / "pair_records.jsonl").write_text("")
    with pytest.raises(ValueError):
        build_tables(tmp_path)
