#!/usr/bin/env python3
"""Audit support and overlap separation in the exact type-pair panel.

This analysis consumes the immutable ``pair_scores.npz`` artifact from
``neurips_pairscore_posthoc.py``. It does not score a model or resample pairs.
The goal is to determine whether the very high within-type-pair arbor AUROC is
robust to support and nonzero-overlap restrictions or is primarily driven by
sampled negatives with zero overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


TYPE_STRATA = ("type_positive", "type_negative")
DEFAULT_THRESHOLDS = (0.0, 0.05)
DEFAULT_SUPPORT_CUTS = (20, 32, 64, 96, 128)


def _distribution(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {
            "n": 0,
            "zero_fraction": None,
            "positive_fraction": None,
            "above_0_05_fraction": None,
            "quantiles": None,
        }
    quantiles = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    return {
        "n": int(len(values)),
        "zero_fraction": float(np.mean(values == 0.0)),
        "positive_fraction": float(np.mean(values > 0.0)),
        "above_0_05_fraction": float(np.mean(values > 0.05)),
        "quantiles": {
            "min": float(quantiles[0]),
            "q25": float(quantiles[1]),
            "median": float(quantiles[2]),
            "q75": float(quantiles[3]),
            "q90": float(quantiles[4]),
            "q95": float(quantiles[5]),
            "max": float(quantiles[6]),
        },
    }


def _safe_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def _restricted_cell_summary(
    labels: np.ndarray,
    overlap: np.ndarray,
    source_types: np.ndarray,
    target_types: np.ndarray,
    threshold: float,
    min_per_class: int,
) -> dict:
    rows = []
    keys = sorted(set(zip(source_types.tolist(), target_types.tolist())))
    for source_type, target_type in keys:
        cell = (source_types == source_type) & (target_types == target_type)
        keep = cell & (overlap > threshold)
        cell_labels = labels[keep]
        n_positive = int(np.sum(cell_labels == 1))
        n_negative = int(np.sum(cell_labels == 0))
        if n_positive < min_per_class or n_negative < min_per_class:
            continue
        rows.append(
            {
                "source_type_id": int(source_type),
                "target_type_id": int(target_type),
                "n_positive": n_positive,
                "n_negative": n_negative,
                "arbor_auroc": float(roc_auc_score(cell_labels, overlap[keep])),
            }
        )
    aurocs = np.asarray([row["arbor_auroc"] for row in rows], dtype=np.float64)
    weights = np.asarray(
        [row["n_positive"] + row["n_negative"] for row in rows],
        dtype=np.float64,
    )
    return {
        "overlap_strictly_greater_than": float(threshold),
        "min_per_class": int(min_per_class),
        "n_evaluable_type_pairs": int(len(rows)),
        "macro_auroc": float(aurocs.mean()) if len(rows) else None,
        "pair_weighted_auroc": (
            float(np.average(aurocs, weights=weights)) if len(rows) else None
        ),
        "rows": rows,
    }


def audit_type_pair_support(
    arrays: dict[str, np.ndarray],
    min_restricted_per_class: int = 5,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    support_cuts: tuple[int, ...] = DEFAULT_SUPPORT_CUTS,
) -> dict:
    strata = np.asarray(arrays["stratum"]).astype(str)
    type_mask = np.isin(strata, TYPE_STRATA)
    labels = np.asarray(arrays["label"], dtype=np.int8)[type_mask]
    overlap = np.asarray(arrays["arbor_overlap"], dtype=np.float64)[type_mask]
    model_scores = np.asarray(
        arrays.get("morphology_logit", np.full(len(strata), np.nan)),
        dtype=np.float64,
    )[type_mask]
    source_types = np.asarray(arrays["source_type_id"], dtype=np.int32)[type_mask]
    target_types = np.asarray(arrays["target_type_id"], dtype=np.int32)[type_mask]

    if len(labels) == 0:
        raise ValueError("pair artifact contains no exact type-pair rows")
    if np.any(source_types < 0) or np.any(target_types < 0):
        raise ValueError("exact type-pair rows must have annotated type IDs")

    cell_rows = []
    keys = sorted(set(zip(source_types.tolist(), target_types.tolist())))
    for source_type, target_type in keys:
        cell = (source_types == source_type) & (target_types == target_type)
        cell_labels = labels[cell]
        positive = cell & (labels == 1)
        negative = cell & (labels == 0)
        n_positive = int(np.sum(positive))
        n_negative = int(np.sum(negative))
        if n_positive == 0 or n_negative == 0:
            continue
        cell_rows.append(
            {
                "source_type_id": int(source_type),
                "target_type_id": int(target_type),
                "n_positive": n_positive,
                "n_negative": n_negative,
                "available_pairs": n_positive + n_negative,
                "arbor_auroc": float(roc_auc_score(cell_labels, overlap[cell])),
                "model_auroc": _safe_auroc(cell_labels, model_scores[cell]),
                "positive_overlap": _distribution(overlap[positive]),
                "negative_overlap": _distribution(overlap[negative]),
            }
        )

    arbor_aurocs = np.asarray(
        [row["arbor_auroc"] for row in cell_rows], dtype=np.float64
    )
    model_aurocs = np.asarray(
        [
            row["model_auroc"]
            for row in cell_rows
            if row["model_auroc"] is not None
        ],
        dtype=np.float64,
    )
    supports = np.asarray(
        [min(row["n_positive"], row["n_negative"]) for row in cell_rows],
        dtype=np.float64,
    )
    if (
        len(supports) >= 2
        and np.ptp(supports) > 0
        and np.ptp(arbor_aurocs) > 0
    ):
        support_correlation = spearmanr(supports, arbor_aurocs)
        support_correlation_summary = {
            "spearman_rho": float(support_correlation.statistic),
            "p_value": float(support_correlation.pvalue),
        }
    else:
        support_correlation_summary = {
            "spearman_rho": None,
            "p_value": None,
        }

    support_sensitivity = []
    for support_cut in support_cuts:
        selected = [
            row
            for row in cell_rows
            if min(row["n_positive"], row["n_negative"]) >= support_cut
        ]
        selected_aurocs = np.asarray(
            [row["arbor_auroc"] for row in selected], dtype=np.float64
        )
        support_sensitivity.append(
            {
                "min_per_class": int(support_cut),
                "n_evaluable_type_pairs": int(len(selected)),
                "macro_arbor_auroc": (
                    float(selected_aurocs.mean()) if len(selected) else None
                ),
            }
        )

    restricted = [
        _restricted_cell_summary(
            labels,
            overlap,
            source_types,
            target_types,
            threshold=threshold,
            min_per_class=min_restricted_per_class,
        )
        for threshold in thresholds
    ]

    return {
        "schema_version": 1,
        "analysis": "exact type-pair support and arbor-overlap audit",
        "scope": (
            "Diagnostic of a fixed, balanced post-hoc type-pair panel. "
            "It does not estimate population precision or causal effects."
        ),
        "n_rows": int(len(labels)),
        "n_positive": int(np.sum(labels == 1)),
        "n_negative": int(np.sum(labels == 0)),
        "n_evaluable_type_pairs": int(len(cell_rows)),
        "pooled": {
            "arbor_auroc": _safe_auroc(labels, overlap),
            "model_auroc": _safe_auroc(labels, model_scores),
            "positive_overlap": _distribution(overlap[labels == 1]),
            "negative_overlap": _distribution(overlap[labels == 0]),
        },
        "macro": {
            "arbor_auroc": float(arbor_aurocs.mean()) if len(cell_rows) else None,
            "model_auroc": float(model_aurocs.mean()) if len(model_aurocs) else None,
        },
        "support_vs_arbor_auroc": support_correlation_summary,
        "support_sensitivity": support_sensitivity,
        "restricted_overlap_sensitivity": restricted,
        "type_pair_rows": cell_rows,
    }


def render_markdown(summary: dict) -> str:
    pooled = summary["pooled"]
    lines = [
        "# Exact Type-Pair Support Audit",
        "",
        summary["scope"],
        "",
        (
            f"Panel: {summary['n_evaluable_type_pairs']} type pairs, "
            f"{summary['n_positive']:,} positives, "
            f"{summary['n_negative']:,} negatives."
        ),
        "",
        (
            "Pooled model/arbor AUROC: "
            f"{pooled['model_auroc']:.3f}/{pooled['arbor_auroc']:.3f}; "
            "macro model/arbor AUROC: "
            f"{summary['macro']['model_auroc']:.3f}/"
            f"{summary['macro']['arbor_auroc']:.3f}."
        ),
        "",
        "| Restriction | Evaluable type pairs | Macro arbor AUROC |",
        "| --- | ---: | ---: |",
    ]
    for row in summary["restricted_overlap_sensitivity"]:
        threshold = row["overlap_strictly_greater_than"]
        value = row["macro_auroc"]
        rendered = "n/a" if value is None else f"{value:.3f}"
        lines.append(
            f"| overlap > {threshold:g}, >= {row['min_per_class']}/class | "
            f"{row['n_evaluable_type_pairs']} | {rendered} |"
        )
    lines.extend(
        [
            "",
            (
                "Positive/negative zero-overlap fractions: "
                f"{pooled['positive_overlap']['zero_fraction']:.1%}/"
                f"{pooled['negative_overlap']['zero_fraction']:.1%}."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-scores", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-restricted-per-class", type=int, default=5)
    args = parser.parse_args()

    with np.load(args.pair_scores, allow_pickle=False) as artifact:
        arrays = {key: artifact[key] for key in artifact.files}
    summary = audit_type_pair_support(
        arrays,
        min_restricted_per_class=args.min_restricted_per_class,
    )
    summary["pair_score_artifact"] = str(Path(args.pair_scores).resolve())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "type_pair_support_summary.json"
    report_path = output_dir / "type_pair_support_report.md"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_path.write_text(render_markdown(summary))
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
