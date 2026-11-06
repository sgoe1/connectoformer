#!/usr/bin/env python3
"""Score a matched MLP on the fixed exact-type Connectoformer panel.

This is a checkpoint-only analysis. It reuses the immutable pair panel and
Connectoformer logits written by ``neurips_pairscore_posthoc.py``, scores the
same ordered rows with a matched 79-D MLP checkpoint, and computes paired
source-type/target-type AUROC contrasts. No model is trained or selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score


TYPE_STRATA = ("type_positive", "type_negative")
MATCH_KEYS = (
    "conn_split_mode",
    "cv_fold",
    "random_seed",
    "directed",
    "hard_negative_frac",
)
REQUIRED_ARRAYS = (
    "source_index",
    "target_index",
    "label",
    "stratum",
    "source_type_id",
    "target_type_id",
    "morphology_logit",
    "arbor_overlap",
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(repo_dir: str | Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()


def verify_matched_configs(transformer_cfg, mlp_cfg) -> dict:
    """Require all split-defining checkpoint settings to agree exactly."""

    compared = {}
    mismatches = {}
    for key in MATCH_KEYS:
        transformer_value = getattr(transformer_cfg, key, None)
        mlp_value = getattr(mlp_cfg, key, None)
        compared[key] = {
            "connectoformer": transformer_value,
            "mlp": mlp_value,
        }
        if transformer_value != mlp_value:
            mismatches[key] = compared[key]
    if mismatches:
        raise ValueError(f"checkpoint split/config mismatch: {mismatches}")
    return compared


def _paired_interval(differences: np.ndarray, confidence: float = 0.95) -> dict:
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) == 0:
        raise ValueError("paired differences must be a nonempty vector")

    mean = float(np.mean(differences))
    if len(differences) < 2:
        return {
            "confidence": confidence,
            "method": "paired t interval across type-pair cells",
            "lower": None,
            "upper": None,
            "sample_standard_deviation": None,
            "standard_error": None,
            "t_statistic": None,
            "two_sided_p_value": None,
        }

    standard_deviation = float(np.std(differences, ddof=1))
    standard_error = standard_deviation / np.sqrt(len(differences))
    if standard_error == 0.0:
        lower = upper = mean
        t_statistic = None if mean == 0.0 else float(np.sign(mean) * np.inf)
        p_value = 1.0 if mean == 0.0 else 0.0
    else:
        critical = float(
            stats.t.ppf(0.5 + confidence / 2.0, df=len(differences) - 1)
        )
        lower = mean - critical * standard_error
        upper = mean + critical * standard_error
        test = stats.ttest_1samp(differences, popmean=0.0)
        t_statistic = float(test.statistic)
        p_value = float(test.pvalue)
    return {
        "confidence": confidence,
        "method": "paired t interval across type-pair cells",
        "lower": float(lower),
        "upper": float(upper),
        "sample_standard_deviation": standard_deviation,
        "standard_error": float(standard_error),
        "t_statistic": t_statistic,
        "two_sided_p_value": p_value,
    }


def summarize_exact_type_pairs(
    labels: np.ndarray,
    connectoformer_scores: np.ndarray,
    mlp_scores: np.ndarray,
    source_types: np.ndarray,
    target_types: np.ndarray,
) -> dict:
    """Compute per-cell AUROCs and their paired macro contrast."""

    arrays = {
        "labels": np.asarray(labels, dtype=np.int8),
        "connectoformer_scores": np.asarray(
            connectoformer_scores, dtype=np.float64
        ),
        "mlp_scores": np.asarray(mlp_scores, dtype=np.float64),
        "source_types": np.asarray(source_types, dtype=np.int32),
        "target_types": np.asarray(target_types, dtype=np.int32),
    }
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"exact-type arrays are not aligned: {lengths}")
    if lengths["labels"] == 0:
        raise ValueError("exact-type panel is empty")
    if not np.all(np.isin(arrays["labels"], (0, 1))):
        raise ValueError("labels must be binary")
    if np.any(arrays["source_types"] < 0) or np.any(arrays["target_types"] < 0):
        raise ValueError("exact-type rows must have nonnegative type IDs")
    for name in ("connectoformer_scores", "mlp_scores"):
        if not np.all(np.isfinite(arrays[name])):
            raise ValueError(f"{name} contains non-finite values")

    rows = []
    keys = sorted(
        set(
            zip(
                arrays["source_types"].tolist(),
                arrays["target_types"].tolist(),
            )
        )
    )
    for source_type, target_type in keys:
        cell = (
            (arrays["source_types"] == source_type)
            & (arrays["target_types"] == target_type)
        )
        cell_labels = arrays["labels"][cell]
        n_positive = int(np.sum(cell_labels == 1))
        n_negative = int(np.sum(cell_labels == 0))
        if n_positive == 0 or n_negative == 0:
            raise ValueError(
                "type-pair cell lacks one class: "
                f"source={source_type}, target={target_type}, "
                f"positive={n_positive}, negative={n_negative}"
            )
        connectoformer_auroc = float(
            roc_auc_score(cell_labels, arrays["connectoformer_scores"][cell])
        )
        mlp_auroc = float(
            roc_auc_score(cell_labels, arrays["mlp_scores"][cell])
        )
        rows.append(
            {
                "source_type_id": int(source_type),
                "target_type_id": int(target_type),
                "n_positive": n_positive,
                "n_negative": n_negative,
                "connectoformer_auroc": connectoformer_auroc,
                "mlp_auroc": mlp_auroc,
                "connectoformer_minus_mlp_auroc": (
                    connectoformer_auroc - mlp_auroc
                ),
            }
        )

    connectoformer_aurocs = np.asarray(
        [row["connectoformer_auroc"] for row in rows], dtype=np.float64
    )
    mlp_aurocs = np.asarray(
        [row["mlp_auroc"] for row in rows], dtype=np.float64
    )
    differences = connectoformer_aurocs - mlp_aurocs
    supports = np.asarray(
        [row["n_positive"] + row["n_negative"] for row in rows],
        dtype=np.float64,
    )
    paired_interval = _paired_interval(differences)

    return {
        "scope": (
            "Fixed-checkpoint, fixed-panel stratification across exact annotated "
            "source-target type pairs. The paired interval treats type-pair cells "
            "as descriptive units; cells can share neurons."
        ),
        "n_rows": int(lengths["labels"]),
        "n_type_pairs": int(len(rows)),
        "n_positive": int(np.sum(arrays["labels"] == 1)),
        "n_negative": int(np.sum(arrays["labels"] == 0)),
        "pooled": {
            "connectoformer_auroc": float(
                roc_auc_score(
                    arrays["labels"], arrays["connectoformer_scores"]
                )
            ),
            "mlp_auroc": float(
                roc_auc_score(arrays["labels"], arrays["mlp_scores"])
            ),
        },
        "macro": {
            "connectoformer_auroc": float(np.mean(connectoformer_aurocs)),
            "mlp_auroc": float(np.mean(mlp_aurocs)),
            "connectoformer_minus_mlp_auroc": float(np.mean(differences)),
            "median_connectoformer_minus_mlp_auroc": float(
                np.median(differences)
            ),
            "pair_weighted_connectoformer_auroc": float(
                np.average(connectoformer_aurocs, weights=supports)
            ),
            "pair_weighted_mlp_auroc": float(
                np.average(mlp_aurocs, weights=supports)
            ),
            "n_connectoformer_better": int(np.sum(differences > 0)),
            "n_mlp_better": int(np.sum(differences < 0)),
            "n_tied": int(np.sum(differences == 0)),
            "paired_interval": paired_interval,
        },
        "type_pair_rows": rows,
    }


def _load_and_validate_panel(
    pair_scores_path: Path,
    pair_summary_path: Path,
    connectoformer_checkpoint: Path,
) -> tuple[dict[str, np.ndarray], dict]:
    summary = json.loads(pair_summary_path.read_text())
    manifest = summary.get("manifest", {})
    checkpoint_hash = _sha256(connectoformer_checkpoint)
    if manifest.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError(
            "pair panel was not produced by the supplied Connectoformer "
            f"checkpoint: panel={manifest.get('checkpoint_sha256')}, "
            f"supplied={checkpoint_hash}"
        )

    with np.load(pair_scores_path, allow_pickle=False) as artifact:
        missing = [key for key in REQUIRED_ARRAYS if key not in artifact.files]
        if missing:
            raise ValueError(f"pair artifact is missing arrays: {missing}")
        arrays = {key: artifact[key] for key in REQUIRED_ARRAYS}

    lengths = {key: len(value) for key, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"pair artifact arrays are not aligned: {lengths}")
    if manifest.get("n_rows") != lengths["label"]:
        raise ValueError(
            "pair artifact length disagrees with its manifest: "
            f"artifact={lengths['label']}, manifest={manifest.get('n_rows')}"
        )
    expected_type_pairs = summary.get("type_control", {}).get("summary", {}).get(
        "n_evaluated_type_pairs"
    )
    return arrays, {
        "summary": summary,
        "checkpoint_sha256": checkpoint_hash,
        "expected_type_pairs": expected_type_pairs,
    }


def _score_rows(scorer, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_tensor = torch.as_tensor(source, dtype=torch.long)
    target_tensor = torch.as_tensor(target, dtype=torch.long)
    scores = np.empty(len(source), dtype=np.float32)
    chunk_size = 4096
    for start in range(0, len(source), chunk_size):
        end = min(start + chunk_size, len(source))
        scores[start:end] = np.asarray(
            scorer(source_tensor[start:end], target_tensor[start:end]),
            dtype=np.float32,
        )
        print(f"  scored {end:,}/{len(source):,} exact-type rows", flush=True)
    return scores


def render_markdown(summary: dict) -> str:
    macro = summary["result"]["macro"]
    pooled = summary["result"]["pooled"]
    interval = macro["paired_interval"]
    lines = [
        "# Exact Type-Pair Paired Architecture Audit",
        "",
        summary["result"]["scope"],
        "",
        (
            f"Panel: {summary['result']['n_type_pairs']} exact type pairs, "
            f"{summary['result']['n_positive']:,} positives and "
            f"{summary['result']['n_negative']:,} matched negatives."
        ),
        "",
        "| Aggregation | Connectoformer AUROC | 79-D MLP AUROC | Difference |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Macro over type pairs | {macro['connectoformer_auroc']:.4f} | "
            f"{macro['mlp_auroc']:.4f} | "
            f"{macro['connectoformer_minus_mlp_auroc']:+.4f} |"
        ),
        (
            f"| Pooled rows | {pooled['connectoformer_auroc']:.4f} | "
            f"{pooled['mlp_auroc']:.4f} | "
            f"{pooled['connectoformer_auroc'] - pooled['mlp_auroc']:+.4f} |"
        ),
        "",
        (
            f"Paired macro difference: "
            f"{macro['connectoformer_minus_mlp_auroc']:+.4f} "
            f"[{interval['lower']:+.4f}, {interval['upper']:+.4f}] "
            f"(95% paired t interval across type-pair cells; "
            f"two-sided p={interval['two_sided_p_value']:.3g})."
        ),
        "",
        (
            "Cell-wise ordering: "
            f"{macro['n_connectoformer_better']} Connectoformer-favoring, "
            f"{macro['n_mlp_better']} MLP-favoring, "
            f"{macro['n_tied']} tied."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-scores", required=True)
    parser.add_argument("--pair-summary", required=True)
    parser.add_argument("--connectoformer-checkpoint", required=True)
    parser.add_argument("--mlp-checkpoint", required=True)
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    pair_scores_path = Path(args.pair_scores).resolve()
    pair_summary_path = Path(args.pair_summary).resolve()
    connectoformer_checkpoint = Path(args.connectoformer_checkpoint).resolve()
    mlp_checkpoint = Path(args.mlp_checkpoint).resolve()
    repo_dir = Path(args.repo_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays, panel_evidence = _load_and_validate_panel(
        pair_scores_path,
        pair_summary_path,
        connectoformer_checkpoint,
    )
    strata = np.asarray(arrays["stratum"]).astype(str)
    type_mask = np.isin(strata, TYPE_STRATA)
    if not np.any(type_mask):
        raise ValueError("pair artifact contains no exact-type rows")

    from eval.render_method_comparison import _build_mlp_scorer
    from eval.utils import load_config_from_checkpoint, load_from_checkpoint

    device = torch.device("cpu")
    print(f"Loading Connectoformer data bundle from {connectoformer_checkpoint}")
    bundle = load_from_checkpoint(str(connectoformer_checkpoint), device=device)
    transformer_cfg = bundle["cfg"]
    mlp_cfg, _, _ = load_config_from_checkpoint(str(mlp_checkpoint))
    matched_config = verify_matched_configs(transformer_cfg, mlp_cfg)
    if getattr(mlp_cfg, "baseline_mode", "") != "mlp_token_stats_morpho":
        raise ValueError(
            "MLP checkpoint must use baseline_mode=mlp_token_stats_morpho"
        )
    source = np.asarray(arrays["source_index"], dtype=np.int64)[type_mask]
    target = np.asarray(arrays["target_index"], dtype=np.int64)[type_mask]
    n_neurons = len(bundle["conn_target"].neuron_ids)
    if np.any(source < 0) or np.any(target < 0):
        raise ValueError("pair artifact contains negative neuron indices")
    if np.any(source >= n_neurons) or np.any(target >= n_neurons):
        raise ValueError("pair artifact neuron indices exceed checkpoint dataset")

    print(f"Building matched MLP scorer from {mlp_checkpoint}")
    mlp_scorer = _build_mlp_scorer(
        str(mlp_checkpoint),
        bundle["dataset"],
        bundle["conn_target"],
        device,
    )
    print("Scoring the immutable exact-type panel")
    mlp_logits = _score_rows(mlp_scorer, source, target)

    result = summarize_exact_type_pairs(
        labels=np.asarray(arrays["label"], dtype=np.int8)[type_mask],
        connectoformer_scores=np.asarray(
            arrays["morphology_logit"], dtype=np.float64
        )[type_mask],
        mlp_scores=mlp_logits,
        source_types=np.asarray(arrays["source_type_id"], dtype=np.int32)[
            type_mask
        ],
        target_types=np.asarray(arrays["target_type_id"], dtype=np.int32)[
            type_mask
        ],
    )
    expected_type_pairs = panel_evidence["expected_type_pairs"]
    if expected_type_pairs is not None and result["n_type_pairs"] != int(
        expected_type_pairs
    ):
        raise ValueError(
            "paired result changed the panel's type-pair count: "
            f"result={result['n_type_pairs']}, expected={expected_type_pairs}"
        )

    paired_scores_path = output_dir / "exact_type_paired_scores.npz"
    np.savez_compressed(
        paired_scores_path,
        source_index=source,
        target_index=target,
        label=np.asarray(arrays["label"], dtype=np.int8)[type_mask],
        source_type_id=np.asarray(
            arrays["source_type_id"], dtype=np.int32
        )[type_mask],
        target_type_id=np.asarray(
            arrays["target_type_id"], dtype=np.int32
        )[type_mask],
        connectoformer_logit=np.asarray(
            arrays["morphology_logit"], dtype=np.float32
        )[type_mask],
        mlp_logit=mlp_logits,
        arbor_overlap=np.asarray(arrays["arbor_overlap"], dtype=np.float32)[
            type_mask
        ],
    )

    summary = {
        "schema_version": 1,
        "analysis": "matched architecture comparison within exact type pairs",
        "manifest": {
            "repo_dir": str(repo_dir),
            "git_head": _git_head(repo_dir),
            "analysis_script": str(Path(__file__).resolve()),
            "analysis_script_sha256": _sha256(Path(__file__).resolve()),
            "pair_scores": str(pair_scores_path),
            "pair_scores_sha256": _sha256(pair_scores_path),
            "pair_summary": str(pair_summary_path),
            "pair_summary_sha256": _sha256(pair_summary_path),
            "connectoformer_checkpoint": str(connectoformer_checkpoint),
            "connectoformer_checkpoint_sha256": panel_evidence[
                "checkpoint_sha256"
            ],
            "mlp_checkpoint": str(mlp_checkpoint),
            "mlp_checkpoint_sha256": _sha256(mlp_checkpoint),
            "matched_checkpoint_config": matched_config,
            "paired_score_artifact": str(paired_scores_path),
            "paired_score_artifact_sha256": _sha256(paired_scores_path),
        },
        "result": result,
    }
    summary_path = output_dir / "exact_type_paired_summary.json"
    report_path = output_dir / "exact_type_paired_report.md"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    report_path.write_text(render_markdown(summary))
    print(f"Wrote {paired_scores_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
