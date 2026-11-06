#!/usr/bin/env python3
"""Hit@k tables for strict full-sequence synapse localization.

Consumes an ``eval/eval_strict_localization.py`` output directory (no
inference) and derives the values reported in the paper's strict retrieval
table (Table 4) and the appendix full-sequence localization table:

- observed Hit@k per pair side (pre/post) for k in {1, 3, 5, 10};
- an unadjusted 95% interval that accounts for neurons shared between
  sampled pairs (dyadic sandwich variance; duplicate and reciprocal dyads are
  grouped), conditional on the fixed model and sampled panel;
- the exact chance comparator: the expected Hit@k under a uniformly random
  token order, conditional on each pair side's token count N and number of
  labeled synaptic tokens m, i.e. ``1 - C(N-m, k) / C(N, k)``, averaged over
  the same rows.

Two populations are reported, both declared before inspecting scores: all
sampled rows (``legacy_full``, the Table 4 population) and the
training-eligible subset where both neurons have at most 2,048 tokens
(``eligible_only``).

Usage:
    python scripts/summarize_strict_localization.py results/strict_localization
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


KS = (1, 3, 5, 10)
SIDES = ("pre", "post")
TRAINING_TOKEN_CAP = 2048
Z_95 = 1.959963984540054
PANEL_KEYS = ("source_index", "target_index", "source_root_id", "target_root_id",
              "source_length", "target_length")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Chance comparator and dependence-aware intervals
# ---------------------------------------------------------------------------

def random_hit_probability(n_tokens: int, n_positive: int, k: int) -> float:
    """P(any of k uniformly ranked tokens is positive) = 1 - C(N-m,k)/C(N,k)."""
    if any(not isinstance(x, (int, np.integer)) for x in (n_tokens, n_positive, k)):
        raise ValueError("Counts must be integers")
    if not (0 <= n_positive <= n_tokens and 1 <= k <= n_tokens):
        raise ValueError("Invalid token/positive/rank counts")
    if k > n_tokens - n_positive:
        return 1.0
    return 1.0 - math.prod((n_tokens - n_positive - j) / (n_tokens - j)
                           for j in range(k))


def endpoint_indices(src, tgt) -> tuple:
    """Map aligned (src, tgt) neuron IDs to shared endpoint indices."""
    src, tgt = np.asarray(src), np.asarray(tgt)
    if src.shape != tgt.shape or src.ndim != 1 or (src == tgt).any():
        raise ValueError("Aligned, non-self dyads required")
    ids, inv = np.unique(np.r_[src, tgt], return_inverse=True)
    return ids, inv[:len(src)], inv[len(src):]


def dyadic_variance(influence, src, tgt) -> float:
    """Sandwich variance of a mean whose rows share neuron endpoints.

    Sums row influences per neuron (rows sharing a neuron covary), then
    removes the double-counted within-dyad terms; rows for the same unordered
    pair (duplicates or reciprocal dyads) form one group.
    """
    ids, a, b = endpoint_indices(src, tgt)
    node = np.bincount(a, influence, len(ids)) + np.bincount(b, influence, len(ids))
    unordered = np.sort(np.column_stack((a, b)), axis=1)
    _, group = np.unique(unordered, axis=0, return_inverse=True)
    pair = np.bincount(group.reshape(-1), influence)
    return float(node @ node - pair @ pair)


def normal_interval(point: float, variance: float) -> dict:
    """Normal-approximation 95% interval; a negative variance is not clipped."""
    if variance < 0:
        return {"variance": variance, "se": None, "interval": None,
                "warning": "Negative sandwich estimate; not clipped"}
    se = float(np.sqrt(variance))
    return {"variance": variance, "se": se,
            "interval": [point - Z_95 * se, point + Z_95 * se]}


def mean_with_interval(values, src, tgt) -> tuple:
    """Mean of per-row values and its dyadic-sensitivity interval."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    return mean, normal_interval(
        mean, dyadic_variance((values - mean) / len(values), src, tgt))


# ---------------------------------------------------------------------------
# Loading and validating rescoring outputs
# ---------------------------------------------------------------------------

def validate_records(rows: list, panel, summary: dict) -> None:
    """Check pair records against the saved panel and per-side summary."""
    if len(rows) != summary["n_pairs"]:
        raise ValueError("Incomplete record set")
    for key in PANEL_KEYS:
        if not np.array_equal([r[key] for r in rows], panel[key]):
            raise ValueError(f"Pair manifest mismatch: {key}")
    for side in SIDES:
        valid = [r[side] for r in rows if r[side] is not None]
        if len(valid) != summary[side]["n_sides"]:
            raise ValueError("Side count does not reproduce")
        for k in KS:
            values = [r[f"hit@{k}"] for r in valid if f"hit@{k}" in r]
            if values and not np.isclose(np.mean(values), summary[side][f"hit@{k}"],
                                         rtol=0, atol=1e-12):
                raise ValueError("Hit metric does not reproduce")


def load_results(results_dir) -> tuple:
    """Load and integrity-check (rows, summary, manifest) from a rescoring dir."""
    root = Path(results_dir)
    summary = json.loads((root / "summary.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest != summary["manifest"]:
        raise ValueError("manifest.json differs from the manifest in summary.json")
    if sha256_file(root / "panel.npz") != manifest["panel_sha256"]:
        raise ValueError("panel.npz hash does not match the manifest")
    if sha256_file(root / "pair_records.jsonl") != summary["records_sha256"]:
        raise ValueError("pair_records.jsonl hash does not match the summary")
    rows = [json.loads(line)
            for line in (root / "pair_records.jsonl").read_text().splitlines()]
    with np.load(root / "panel.npz", allow_pickle=False) as panel:
        validate_records(rows, panel, summary)
    return rows, summary, manifest


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def select_populations(rows: list, token_cap: int = TRAINING_TOKEN_CAP) -> dict:
    """The two declared populations: all rows, and both neurons <= token_cap."""
    return {
        "legacy_full": rows,
        "eligible_only": [r for r in rows
                          if max(r["source_length"], r["target_length"]) <= token_cap],
    }


def summarize_population(rows: list, ks=KS) -> dict:
    """Observed / chance Hit@k with dyadic intervals for one population."""
    if any(r["pre"] is None or r["post"] is None for r in rows):
        raise ValueError("Rows without labels on both sides need an explicit "
                         "missing-label treatment")
    metrics = {}
    for k in ks:
        metric = f"hit@{k}"
        # Hit@k is undefined for a side with fewer than k tokens.
        selected = [r for r in rows if all(metric in r[s] for s in SIDES)]
        if len(selected) < 2:
            continue
        src = np.array([r["source_root_id"] for r in selected], dtype=np.int64)
        tgt = np.array([r["target_root_id"] for r in selected], dtype=np.int64)
        observed = {s: np.array([r[s][metric] for r in selected], dtype=float)
                    for s in SIDES}
        cell = {"n_pairs": len(selected)}
        for side in SIDES:
            values = observed[side]
            random = np.array([random_hit_probability(
                r[side]["K_eff"], r[side]["n_syn_tokens"], k) for r in selected])
            mean, interval = mean_with_interval(values, src, tgt)
            excess, excess_interval = mean_with_interval(values - random, src, tgt)
            cell[side] = {"observed": mean, "random": float(random.mean()),
                          "observed_interval": interval["interval"],
                          "observed_sensitivity": interval,
                          "excess_over_random": excess,
                          "excess_sensitivity": excess_interval}
        delta, delta_interval = mean_with_interval(
            observed["pre"] - observed["post"], src, tgt)
        cell["pre_minus_post"] = {"observed": delta,
                                  "observed_sensitivity": delta_interval}
        metrics[metric] = cell
    return {"n_pairs": len(rows), "metrics": metrics}


def build_tables(results_dir, token_cap: int = TRAINING_TOKEN_CAP) -> dict:
    rows, summary, manifest = load_results(results_dir)
    return {
        "results_dir": str(Path(results_dir).resolve()),
        "records_sha256": summary["records_sha256"],
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "label_cache_sha256": manifest["label_cache_sha256"],
        "random_method": "Exact 1 - choose(N-m,k)/choose(N,k), averaged over pair-sides",
        "interval_scope": "Unadjusted 95% shared-neuron dyadic sensitivity, fixed model",
        "token_cap": token_cap,
        "n_above_cap": sum(max(r["source_length"], r["target_length"]) > token_cap
                           for r in rows),
        "summary": {side: summary[side] for side in SIDES},
        "panels": {name: summarize_population(selected)
                   for name, selected in select_populations(rows, token_cap).items()},
    }


def _pct(value: float) -> str:
    return f"{100 * value:.1f}"


def _observed(cell: dict) -> str:
    lo, hi = cell["observed_interval"] or (float("nan"), float("nan"))
    return f"{_pct(cell['observed'])} [{_pct(lo)}, {_pct(hi)}]"


def format_tables(result: dict) -> str:
    """Plain-text Table 4 and appendix strict-localization table (percent)."""
    full = result["panels"]["legacy_full"]
    lines = [f"Table 4: strict full-sequence retrieval ({full['n_pairs']} pairs, "
             f"{result['n_above_cap']} with a neuron above "
             f"{result['token_cap']} tokens)",
             f"{'Pair side':<14}{'Hit@1':>8}{'Hit@10 [95%]':>24}{'Chance Hit@10':>16}"]
    for side, name in (("pre", "Presynaptic"), ("post", "Postsynaptic")):
        hit1 = full["metrics"]["hit@1"][side]
        hit10 = full["metrics"]["hit@10"][side]
        lines.append(f"{name:<14}{_pct(hit1['observed']):>8}{_observed(hit10):>24}"
                     f"{_pct(hit10['random']):>16}")
    lines += ["", "Appendix: full-sequence localization, observed [95%] and random (percent)",
              f"{'Metric':<8}{'Pre observed':>22}{'Pre random':>12}"
              f"{'Post observed':>22}{'Post random':>12}"]
    for name, title in (("legacy_full", "Full sampled panel"),
                        ("eligible_only", "Training-eligible subset")):
        panel = result["panels"][name]
        lines.append(f"{title}: {panel['n_pairs']} pairs")
        for metric, cell in panel["metrics"].items():
            lines.append(f"{metric.capitalize():<8}"
                         f"{_observed(cell['pre']):>22}{_pct(cell['pre']['random']):>12}"
                         f"{_observed(cell['post']):>22}{_pct(cell['post']['random']):>12}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir",
                        help="Output directory of eval/eval_strict_localization.py")
    parser.add_argument("--output", default=None,
                        help="JSON output (default: RESULTS_DIR/"
                             "strict_localization_tables.json)")
    parser.add_argument("--token-cap", type=int, default=TRAINING_TOKEN_CAP,
                        help="Training-time sequence limit defining the "
                             "training-eligible subset.")
    args = parser.parse_args()

    result = build_tables(args.results_dir, token_cap=args.token_cap)
    output = Path(args.output or Path(args.results_dir) / "strict_localization_tables.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(format_tables(result))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
