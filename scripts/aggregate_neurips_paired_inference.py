#!/usr/bin/env python3
"""Aggregate matched beta/tau and direction panels without partial-seed bias.

Per-partition diagnostics are retained for auditing. Inferential summaries are
computed only after averaging all required folds within each complete seed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


def _matched_value(summary: dict, key: str):
    values = summary["manifest"]["matched_config"][key]
    transformer = values["transformer"]
    mlp = values["mlp"]
    if transformer != mlp:
        raise ValueError(
            f"matched_config unexpectedly differs for {key}: {values}"
        )
    return transformer


def _endpoint_values(summary: dict) -> dict[str, float]:
    direction = summary["direction_discrimination"]["transformer_minus_mlp"]
    values = {
        "direction/pooled_directed_auroc_delta": float(
            direction["pooled_directed_auroc"]
        ),
        "direction/pairwise_accuracy_delta": float(
            direction["pairwise_direction_accuracy"]
        ),
        "direction/pairwise_mean_margin_delta": float(
            direction["pairwise_mean_margin"]
        ),
    }
    for row in summary["beta_tau_grid"]["rows"]:
        prefix = (
            f"beta_tau/{row['negative_stratum']}/"
            f"beta={float(row['beta']):g}/tau={float(row['tau']):g}"
        )
        values[f"{prefix}/auroc_delta"] = float(
            row["transformer_minus_mlp_auroc"]
        )
        values[f"{prefix}/average_precision_delta"] = float(
            row["transformer_minus_mlp_average_precision"]
        )
    return values


def _mean_ci_95(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    result = {
        "n_seeds": int(len(array)),
        "mean": float(np.mean(array)),
        "standard_deviation": (
            float(np.std(array, ddof=1)) if len(array) >= 2 else None
        ),
        "ci_95": None,
    }
    if len(array) >= 2:
        standard_error = float(np.std(array, ddof=1) / math.sqrt(len(array)))
        half_width = float(
            student_t.ppf(0.975, df=len(array) - 1) * standard_error
        )
        result["ci_95"] = [
            result["mean"] - half_width,
            result["mean"] + half_width,
        ]
    return result


def aggregate_summaries(
    summary_paths: list[Path],
    expected_seeds: tuple[int, ...],
    expected_folds: tuple[int, ...],
) -> dict:
    partitions = {}
    endpoint_names = None
    git_heads = set()
    for path in summary_paths:
        summary = json.loads(path.read_text())
        seed = int(_matched_value(summary, "random_seed"))
        fold = int(_matched_value(summary, "cv_fold"))
        key = (seed, fold)
        if key in partitions:
            raise ValueError(
                f"duplicate seed/fold partition {key}: "
                f"{partitions[key]['summary_path']} and {path}"
            )
        endpoints = _endpoint_values(summary)
        if endpoint_names is None:
            endpoint_names = set(endpoints)
        elif set(endpoints) != endpoint_names:
            raise ValueError(f"endpoint grid mismatch in {path}")
        git_heads.add(summary["manifest"]["git_head"])
        partitions[key] = {
            "seed": seed,
            "fold": fold,
            "summary_path": str(path.resolve()),
            "transformer_checkpoint": summary["manifest"][
                "transformer_checkpoint"
            ],
            "mlp_checkpoint": summary["manifest"]["mlp_checkpoint"],
            "endpoints": endpoints,
        }

    expected_seed_set = set(expected_seeds)
    expected_fold_set = set(expected_folds)
    unexpected = sorted(
        key
        for key in partitions
        if key[0] not in expected_seed_set or key[1] not in expected_fold_set
    )
    if unexpected:
        raise ValueError(f"unexpected seed/fold partitions: {unexpected}")

    folds_by_seed = defaultdict(set)
    for seed, fold in partitions:
        folds_by_seed[seed].add(fold)
    complete_seeds = [
        seed
        for seed in expected_seeds
        if folds_by_seed[seed] == expected_fold_set
    ]
    missing_by_seed = {
        str(seed): sorted(expected_fold_set - folds_by_seed[seed])
        for seed in expected_seeds
    }

    seed_means = {}
    if endpoint_names is not None:
        for seed in complete_seeds:
            seed_means[str(seed)] = {
                endpoint: float(
                    np.mean(
                        [
                            partitions[(seed, fold)]["endpoints"][endpoint]
                            for fold in expected_folds
                        ]
                    )
                )
                for endpoint in sorted(endpoint_names)
            }

    aggregate = {}
    if complete_seeds:
        for endpoint in sorted(endpoint_names or ()):
            aggregate[endpoint] = _mean_ci_95(
                [seed_means[str(seed)][endpoint] for seed in complete_seeds]
            )

    if len(complete_seeds) == len(expected_seeds):
        release_status = "complete_repeated_seed_panel"
    elif complete_seeds:
        release_status = "interim_complete_seed_subset"
    else:
        release_status = "insufficient_no_complete_seed"

    return {
        "schema_version": 1,
        "analysis": "balanced paired inference aggregate",
        "scope": (
            "Fold effects are averaged within seed before seed-level "
            "aggregation. Per-partition rows are audit-only; confidence "
            "intervals require at least two complete seeds."
        ),
        "release_status": release_status,
        "expected_seeds": list(expected_seeds),
        "expected_folds": list(expected_folds),
        "n_partitions": len(partitions),
        "n_complete_seeds": len(complete_seeds),
        "complete_seeds": complete_seeds,
        "missing_folds_by_seed": missing_by_seed,
        "analysis_git_heads": sorted(git_heads),
        "partition_diagnostics": [
            partitions[key] for key in sorted(partitions)
        ],
        "complete_seed_means": seed_means,
        "complete_seed_aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summaries",
        nargs="+",
        help="beta_tau_ordering_summary.json files",
    )
    parser.add_argument(
        "--expected-seeds",
        nargs="+",
        type=int,
        default=(42, 137, 256, 512, 1024),
    )
    parser.add_argument(
        "--expected-folds",
        nargs="+",
        type=int,
        default=(0, 1, 2, 3),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result = aggregate_summaries(
        [Path(path) for path in args.summaries],
        tuple(args.expected_seeds),
        tuple(args.expected_folds),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
