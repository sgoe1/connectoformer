#!/usr/bin/env python3
"""Compare fixed-checkpoint localization retrieval with conditional chance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_VARIANTS = ("uniform_k256", "uniform_k512", "uniform_k768")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def random_hit_probability(n_tokens: int, n_positive: int, k: int = 10) -> float:
    """Probability that a uniform top-k contains at least one positive."""
    if n_tokens <= 0 or n_positive <= 0:
        return 0.0
    if n_positive >= n_tokens:
        return 1.0
    k = min(int(k), int(n_tokens))
    if k > n_tokens - n_positive:
        return 1.0
    miss = 1.0
    for offset in range(k):
        miss *= (n_tokens - n_positive - offset) / (n_tokens - offset)
    return 1.0 - miss


def _endpoint_bootstrap_mean(
    values: np.ndarray,
    records: list[dict],
    replicates: int,
    seed: int,
) -> tuple[list[float], int]:
    source = np.asarray(
        [int(record["source_index"]) for record in records],
        dtype=np.int64,
    )
    target = np.asarray(
        [int(record["target_index"]) for record in records],
        dtype=np.int64,
    )
    endpoints, inverse = np.unique(
        np.concatenate([source, target]),
        return_inverse=True,
    )
    if replicates <= 0:
        return [], int(len(endpoints))
    source_codes = inverse[:len(source)]
    target_codes = inverse[len(source):]
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    chunk_size = max(1, min(replicates, 2000))
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        counts = rng.multinomial(
            len(endpoints),
            np.full(len(endpoints), 1.0 / len(endpoints)),
            size=stop - start,
        )
        weights = counts[:, source_codes] * counts[:, target_codes]
        draws[start:stop] = (
            (weights * values).sum(axis=1) / weights.sum(axis=1)
        )
    return (
        [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        int(len(endpoints)),
    )


def summarize_side(
    records: list[dict],
    side: str,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    observed_hit = []
    expected_hit = []
    observed_precision = []
    expected_precision = []

    for record in records:
        metrics = record[side]
        n_tokens = int(metrics["n_tokens"])
        n_positive = int(metrics["n_positive_selected"])
        if int(metrics["n_selected_unique"]) != n_tokens:
            raise ValueError(
                "Conditional ranking null requires unique selected candidates; "
                f"pair {record['pair_index']} {side} has "
                f"{metrics['n_selected_unique']} unique of {n_tokens}"
            )
        top_k = min(10, n_tokens)
        observed_hit.append(float(metrics["hit_at_10"]))
        expected_hit.append(random_hit_probability(n_tokens, n_positive, top_k))
        observed_precision.append(float(metrics["precision_at_10"]))
        expected_precision.append(
            float(n_positive / n_tokens) if n_tokens else 0.0
        )

    observed_hit_array = np.asarray(observed_hit, dtype=np.float64)
    expected_hit_array = np.asarray(expected_hit, dtype=np.float64)
    observed_precision_array = np.asarray(observed_precision, dtype=np.float64)
    expected_precision_array = np.asarray(expected_precision, dtype=np.float64)
    hit_delta = observed_hit_array - expected_hit_array
    precision_delta = observed_precision_array - expected_precision_array
    hit_ci, n_unique_endpoints = _endpoint_bootstrap_mean(
        hit_delta,
        records,
        bootstrap_replicates,
        seed,
    )
    precision_ci, _ = _endpoint_bootstrap_mean(
        precision_delta,
        records,
        bootstrap_replicates,
        seed + 1,
    )

    observed_hit_mean = float(observed_hit_array.mean())
    expected_hit_mean = float(expected_hit_array.mean())
    observed_precision_mean = float(observed_precision_array.mean())
    expected_precision_mean = float(expected_precision_array.mean())
    return {
        "n_pairs": int(len(records)),
        "n_unique_endpoints": n_unique_endpoints,
        "hit_at_10": {
            "observed": observed_hit_mean,
            "conditional_random": expected_hit_mean,
            "observed_minus_random": float(hit_delta.mean()),
            "observed_minus_random_ci95": hit_ci,
            "observed_over_random": (
                observed_hit_mean / expected_hit_mean
                if expected_hit_mean > 0
                else None
            ),
        },
        "precision_at_10": {
            "observed": observed_precision_mean,
            "conditional_random": expected_precision_mean,
            "observed_minus_random": float(precision_delta.mean()),
            "observed_minus_random_ci95": precision_ci,
            "observed_over_random": (
                observed_precision_mean / expected_precision_mean
                if expected_precision_mean > 0
                else None
            ),
        },
    }


def paired_variant_delta(
    baseline: list[dict],
    variant: list[dict],
    side: str,
    metric: str,
    *,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    baseline_keys = [
        (record["pair_index"], record["source_index"], record["target_index"])
        for record in baseline
    ]
    variant_keys = [
        (record["pair_index"], record["source_index"], record["target_index"])
        for record in variant
    ]
    if baseline_keys != variant_keys:
        raise ValueError("Variant records are not aligned to the baseline panel")
    left = np.asarray(
        [float(record[side][metric]) for record in baseline],
        dtype=np.float64,
    )
    right = np.asarray(
        [float(record[side][metric]) for record in variant],
        dtype=np.float64,
    )
    delta = right - left
    ci, n_unique_endpoints = _endpoint_bootstrap_mean(
        delta,
        baseline,
        bootstrap_replicates,
        seed,
    )
    return {
        "n_pairs": int(len(delta)),
        "n_unique_endpoints": n_unique_endpoints,
        "baseline_mean": float(left.mean()),
        "variant_mean": float(right.mean()),
        "variant_minus_baseline": float(delta.mean()),
        "variant_minus_baseline_ci95": ci,
    }


def build_summary(
    records: dict[str, list[dict]],
    *,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    bootstrap_replicates: int = 5000,
    seed: int = 20260728,
) -> dict:
    missing = [variant for variant in variants if variant not in records]
    if missing:
        raise ValueError(f"Missing token-resolution variants: {missing}")
    summary = {
        "analysis": "conditional_random_localization_enrichment",
        "interpretation": (
            "Post-hoc, inference-only retrieval audit on a fixed checkpoint and "
            "pair panel. Chance is conditioned on each side's selected candidate "
            "count and selected-positive count; it tests ranking enrichment, not "
            "precise localization or biological mechanism."
        ),
        "null": (
            "Uniformly random ordering of the selected candidates within each "
            "pair side. Hit@10 uses the exact hypergeometric probability of at "
            "least one positive; expected precision@10 equals the selected "
            "positive fraction."
        ),
        "bootstrap": {
            "unit": "neuron_endpoint",
            "replicates": int(bootstrap_replicates),
            "seed": int(seed),
            "interval": "percentile_95",
            "method": (
                "Multinomial endpoint resampling; each pair receives the product "
                "of its sampled source and target multiplicities."
            ),
        },
        "variants": {},
    }
    baseline = records[variants[0]]
    for variant_index, variant in enumerate(variants):
        variant_summary = {
            side: summarize_side(
                records[variant],
                side,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed + 100 * variant_index + 10 * side_index,
            )
            for side_index, side in enumerate(("pre", "post"))
        }
        if variant != variants[0]:
            variant_summary["paired_delta_vs_uniform_k256"] = {
                side: {
                    "hit_at_10": paired_variant_delta(
                        baseline,
                        records[variant],
                        side,
                        "hit_at_10",
                        bootstrap_replicates=bootstrap_replicates,
                        seed=seed + 1000 * variant_index + side_index,
                    )
                }
                for side_index, side in enumerate(("pre", "post"))
            }
        summary["variants"][variant] = variant_summary
    return summary


def render_markdown(summary: dict) -> str:
    lines = [
        "# Conditional-random localization enrichment",
        "",
        "Post-hoc, fixed-checkpoint retrieval audit. Values compare the learned "
        "ranking with a uniform ordering of the same selected candidates.",
        "",
        "| Variant | Side | Hit@10 | Random Hit@10 | Delta [95% CI] | "
        "Precision@10 | Random Precision@10 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant, variant_summary in summary["variants"].items():
        for side in ("pre", "post"):
            hit = variant_summary[side]["hit_at_10"]
            precision = variant_summary[side]["precision_at_10"]
            ci = hit["observed_minus_random_ci95"]
            lines.append(
                f"| {variant} | {side} | {hit['observed']:.4f} | "
                f"{hit['conditional_random']:.4f} | "
                f"{hit['observed_minus_random']:+.4f} "
                f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                f"{precision['observed']:.4f} | "
                f"{precision['conditional_random']:.4f} |"
            )
    lines.extend([
        "",
        "This establishes candidate-ranking enrichment only. It does not make "
        "the attention marginals a precise synapse localizer.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
    )
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()

    if args.bootstrap_replicates < 0:
        raise SystemExit("--bootstrap-replicates must be nonnegative")
    records = json.loads(args.records.read_text())
    summary = build_summary(
        records,
        variants=tuple(args.variants),
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    summary["source_records"] = str(args.records.resolve())
    summary["source_records_sha256"] = sha256_file(args.records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "localization_enrichment_summary.json"
    markdown_path = args.output_dir / "localization_enrichment_summary.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    markdown_path.write_text(render_markdown(summary))
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
