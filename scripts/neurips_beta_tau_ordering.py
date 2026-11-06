#!/usr/bin/env python3
"""Paired fixed-barrier ordering for matched MLP and parallel-head checkpoints.

Both checkpoints are scored on one deterministic positive/uniform/hard-negative
panel. The same arbor overlap and beta/tau transform are then applied to both
raw logits. This is a fixed-checkpoint sensitivity analysis, not retraining.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.neurips_pairscore_posthoc import (
    DEFAULT_BETAS,
    DEFAULT_TAUS,
    _build_arbor_scorer,
    _safe_metrics,
    _sample_base_panel,
    apply_log_barrier_numpy,
)


MATCH_KEYS = (
    "conn_split_mode",
    "cv_fold",
    "random_seed",
    "directed",
    "hard_negative_frac",
)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(repo_dir: str) -> str:
    return subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _require_checkpoint_epoch(
    path: str | None,
    minimum_epoch: int | None,
    label: str,
) -> dict | None:
    if path is None:
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    epoch = checkpoint.get("epoch")
    if epoch is None:
        raise ValueError(f"{label} terminal checkpoint has no epoch: {path}")
    epoch = int(epoch)
    if minimum_epoch is not None and epoch < minimum_epoch:
        raise ValueError(
            f"{label} checkpoint is unfinished: epoch={epoch}, "
            f"required>={minimum_epoch}, path={path}"
        )
    return {
        "path": os.path.abspath(path),
        "sha256": _sha256(path),
        "epoch": epoch,
        "minimum_epoch": minimum_epoch,
    }


def _require_wandb_completion_evidence(
    path: str,
    run_name: str,
    checkpoint_cfg,
    *,
    require_finished_state: bool = True,
    minimum_reported_epoch: int | None = None,
    required_summary_keys: tuple[str, ...] = (),
) -> dict:
    evidence = json.loads(Path(path).read_text())
    matches = [
        run
        for run in evidence.get("runs", [])
        if run.get("info", {}).get("name") == run_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one W&B completion record for {run_name}, "
            f"found {len(matches)}"
        )
    run = matches[0]
    state = run.get("info", {}).get("state")
    if require_finished_state and state != "finished":
        raise ValueError(
            f"W&B completion record for {run_name} has state={state!r}"
        )
    config = run.get("config", {})
    for key in (*MATCH_KEYS, "baseline_mode"):
        expected = getattr(checkpoint_cfg, key, None)
        observed = config.get(key)
        if observed != expected:
            raise ValueError(
                f"W&B evidence mismatch for {run_name}, {key}: "
                f"checkpoint={expected!r}, W&B={observed!r}"
            )
    summary = run.get("summary", {})
    reported_epoch = summary.get("epoch")
    if (
        minimum_reported_epoch is not None
        and (
            reported_epoch is None
            or float(reported_epoch) < minimum_reported_epoch
        )
    ):
        raise ValueError(
            f"W&B completion record for {run_name} has epoch="
            f"{reported_epoch!r}, required>={minimum_reported_epoch}"
        )
    missing_summary_keys = [
        key
        for key in required_summary_keys
        if summary.get(key) is None or not np.isfinite(float(summary[key]))
    ]
    if missing_summary_keys:
        raise ValueError(
            f"W&B completion record for {run_name} lacks finite metrics: "
            f"{missing_summary_keys}"
        )
    return {
        "path": os.path.abspath(path),
        "sha256": _sha256(path),
        "run_id": run["info"]["id"],
        "run_name": run_name,
        "state": state,
        "reported_epoch": reported_epoch,
        "required_summary_metrics": {
            key: float(summary[key]) for key in required_summary_keys
        },
    }


def verify_matched_configs(transformer_cfg, mlp_cfg) -> dict:
    """Require the split-defining checkpoint settings to agree exactly."""

    compared = {}
    mismatches = {}
    for key in MATCH_KEYS:
        transformer_value = getattr(transformer_cfg, key, None)
        mlp_value = getattr(mlp_cfg, key, None)
        compared[key] = {
            "transformer": transformer_value,
            "mlp": mlp_value,
        }
        if transformer_value != mlp_value:
            mismatches[key] = compared[key]
    if mismatches:
        raise ValueError(f"checkpoint split/config mismatch: {mismatches}")
    return compared


def paired_beta_tau_grid(
    labels: np.ndarray,
    transformer_logits: np.ndarray,
    mlp_logits: np.ndarray,
    overlap: np.ndarray,
    strata: np.ndarray,
    betas=DEFAULT_BETAS,
    taus=DEFAULT_TAUS,
) -> list[dict]:
    """Return matched architecture metrics at every fixed-barrier cell."""

    rows = []
    positives = strata == "positive"
    for negative_name in ("uniform_negative", "hard_negative"):
        mask = positives | (strata == negative_name)
        y = labels[mask]
        for beta in betas:
            for tau in taus:
                transformer_scores = apply_log_barrier_numpy(
                    transformer_logits[mask],
                    overlap[mask],
                    beta,
                    tau,
                )
                mlp_scores = apply_log_barrier_numpy(
                    mlp_logits[mask],
                    overlap[mask],
                    beta,
                    tau,
                )
                transformer_metrics = _safe_metrics(y, transformer_scores)
                mlp_metrics = _safe_metrics(y, mlp_scores)
                rows.append(
                    {
                        "negative_stratum": negative_name,
                        "beta": float(beta),
                        "tau": float(tau),
                        "transformer_auroc": transformer_metrics["auroc"],
                        "transformer_average_precision": (
                            transformer_metrics["average_precision"]
                        ),
                        "mlp_auroc": mlp_metrics["auroc"],
                        "mlp_average_precision": (
                            mlp_metrics["average_precision"]
                        ),
                        "transformer_minus_mlp_auroc": (
                            transformer_metrics["auroc"]
                            - mlp_metrics["auroc"]
                        ),
                        "transformer_minus_mlp_average_precision": (
                            transformer_metrics["average_precision"]
                            - mlp_metrics["average_precision"]
                        ),
                        "n_positive": transformer_metrics["n_positive"],
                        "n_negative": transformer_metrics["n_negative"],
                    }
                )
    return rows


def summarize_ordering(rows: list[dict]) -> list[dict]:
    """Summarize whether the paired AUROC ordering changes sign."""

    summaries = []
    for negative_name in ("uniform_negative", "hard_negative"):
        subset = [
            row for row in rows
            if row["negative_stratum"] == negative_name
        ]
        deltas = np.asarray(
            [row["transformer_minus_mlp_auroc"] for row in subset],
            dtype=np.float64,
        )
        submitted = next(
            row for row in subset
            if row["beta"] == 1.0 and row["tau"] == 1e-4
        )
        summaries.append(
            {
                "negative_stratum": negative_name,
                "n_cells": len(subset),
                "delta_auroc_min": float(deltas.min()),
                "delta_auroc_max": float(deltas.max()),
                "n_transformer_better": int((deltas > 0).sum()),
                "n_mlp_better": int((deltas < 0).sum()),
                "n_tied": int((deltas == 0).sum()),
                "ordering_changes_sign": bool(
                    (deltas > 0).any() and (deltas < 0).any()
                ),
                "submitted_beta_1_tau_1e_4_delta_auroc": (
                    submitted["transformer_minus_mlp_auroc"]
                ),
            }
        )
    return summaries


def direction_metrics(
    forward_scores: np.ndarray,
    reverse_scores: np.ndarray,
    reciprocal_mask: np.ndarray,
) -> dict:
    """Measure pooled and genuinely paired direction discrimination.

    The historical directed AUROC pools all forward scores as positives and all
    reverse scores as negatives. The non-reciprocal pairwise statistics instead
    use the within-edge margin, where any symmetric pair score cancels exactly.
    """

    forward_scores = np.asarray(forward_scores, dtype=np.float64)
    reverse_scores = np.asarray(reverse_scores, dtype=np.float64)
    reciprocal_mask = np.asarray(reciprocal_mask, dtype=bool)
    if forward_scores.shape != reverse_scores.shape:
        raise ValueError("forward and reverse score arrays must have equal shape")
    if reciprocal_mask.shape != forward_scores.shape:
        raise ValueError("reciprocal mask must align with direction scores")

    n = len(forward_scores)
    pooled_labels = np.concatenate([np.ones(n), np.zeros(n)])
    pooled_scores = np.concatenate([forward_scores, reverse_scores])
    pooled = _safe_metrics(pooled_labels, pooled_scores)

    margins = forward_scores[~reciprocal_mask] - reverse_scores[~reciprocal_mask]
    if len(margins) == 0:
        pairwise_accuracy = None
        mean_margin = None
        median_margin = None
        n_forward_wins = 0
        n_reverse_wins = 0
        n_ties = 0
    else:
        n_forward_wins = int(np.sum(margins > 0))
        n_reverse_wins = int(np.sum(margins < 0))
        n_ties = int(np.sum(margins == 0))
        pairwise_accuracy = float(
            (n_forward_wins + 0.5 * n_ties) / len(margins)
        )
        mean_margin = float(np.mean(margins))
        median_margin = float(np.median(margins))

    return {
        "pooled_directed_auroc": pooled["auroc"],
        "pooled_directed_average_precision": pooled["average_precision"],
        "n_directed_edges": int(n),
        "n_reciprocal_edges": int(np.sum(reciprocal_mask)),
        "n_nonreciprocal_edges": int(len(margins)),
        "pairwise_direction_accuracy": pairwise_accuracy,
        "pairwise_mean_margin": mean_margin,
        "pairwise_median_margin": median_margin,
        "n_forward_wins": n_forward_wins,
        "n_reverse_wins": n_reverse_wins,
        "n_ties": n_ties,
    }


def paired_direction_comparison(
    transformer_forward: np.ndarray,
    transformer_reverse: np.ndarray,
    mlp_forward: np.ndarray,
    mlp_reverse: np.ndarray,
    reciprocal_mask: np.ndarray,
) -> dict:
    transformer = direction_metrics(
        transformer_forward,
        transformer_reverse,
        reciprocal_mask,
    )
    mlp = direction_metrics(mlp_forward, mlp_reverse, reciprocal_mask)
    return {
        "transformer": transformer,
        "mlp": mlp,
        "transformer_minus_mlp": {
            "pooled_directed_auroc": (
                transformer["pooled_directed_auroc"]
                - mlp["pooled_directed_auroc"]
            ),
            "pairwise_direction_accuracy": (
                transformer["pairwise_direction_accuracy"]
                - mlp["pairwise_direction_accuracy"]
                if transformer["pairwise_direction_accuracy"] is not None
                and mlp["pairwise_direction_accuracy"] is not None
                else None
            ),
            "pairwise_mean_margin": (
                transformer["pairwise_mean_margin"]
                - mlp["pairwise_mean_margin"]
                if transformer["pairwise_mean_margin"] is not None
                and mlp["pairwise_mean_margin"] is not None
                else None
            ),
        },
    }


def directed_beta_tau_grid(
    forward_scores: np.ndarray,
    reverse_scores: np.ndarray,
    overlap: np.ndarray,
    reciprocal_mask: np.ndarray,
    betas=DEFAULT_BETAS,
    taus=DEFAULT_TAUS,
) -> list[dict]:
    """Evaluate fixed symmetric barriers on pooled and paired direction metrics."""

    rows = []
    for beta in betas:
        for tau in taus:
            forward_fused = apply_log_barrier_numpy(
                forward_scores,
                overlap,
                beta,
                tau,
            )
            reverse_fused = apply_log_barrier_numpy(
                reverse_scores,
                overlap,
                beta,
                tau,
            )
            metrics = direction_metrics(
                forward_fused,
                reverse_fused,
                reciprocal_mask,
            )
            rows.append(
                {
                    "beta": float(beta),
                    "tau": float(tau),
                    **metrics,
                }
            )
    return rows


def _score_rows(scorer, rows) -> np.ndarray:
    src = torch.as_tensor([row[0] for row in rows], dtype=torch.long)
    tgt = torch.as_tensor([row[1] for row in rows], dtype=torch.long)
    scores = np.empty(len(rows), dtype=np.float32)
    chunk_size = 2048
    for start in range(0, len(rows), chunk_size):
        end = min(start + chunk_size, len(rows))
        scores[start:end] = np.asarray(
            scorer(src[start:end], tgt[start:end]),
            dtype=np.float32,
        )
        print(f"  scored {end:,}/{len(rows):,} pairs", flush=True)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer-checkpoint", required=True)
    parser.add_argument("--mlp-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-pairs", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--transformer-terminal-checkpoint")
    parser.add_argument("--transformer-completion-evidence")
    parser.add_argument("--mlp-terminal-checkpoint")
    parser.add_argument("--mlp-completion-evidence")
    parser.add_argument("--min-transformer-epoch", type=int)
    parser.add_argument("--min-mlp-epoch", type=int)
    args = parser.parse_args()

    from eval.render_method_comparison import (
        _build_connectoformer_scorer,
        _build_mlp_scorer,
    )
    from eval.utils import load_config_from_checkpoint, load_from_checkpoint

    device = torch.device("cpu")
    transformer_terminal = _require_checkpoint_epoch(
        args.transformer_terminal_checkpoint,
        args.min_transformer_epoch,
        "Transformer",
    )
    mlp_terminal = _require_checkpoint_epoch(
        args.mlp_terminal_checkpoint,
        args.min_mlp_epoch,
        "MLP",
    )
    print(f"Loading Transformer checkpoint {args.transformer_checkpoint}")
    bundle = load_from_checkpoint(args.transformer_checkpoint, device=device)
    transformer_cfg = bundle["cfg"]
    mlp_cfg, _, _ = load_config_from_checkpoint(args.mlp_checkpoint)
    matched_config = verify_matched_configs(transformer_cfg, mlp_cfg)
    if getattr(mlp_cfg, "baseline_mode", "") != "mlp_token_stats_morpho":
        raise ValueError(
            "MLP checkpoint must use baseline_mode=mlp_token_stats_morpho"
        )
    if not getattr(transformer_cfg, "cross_attention_scorer", False):
        raise ValueError("Transformer checkpoint must use cross-attention")
    transformer_completion = (
        _require_wandb_completion_evidence(
            args.transformer_completion_evidence,
            transformer_cfg.wandb_run_name,
            transformer_cfg,
            require_finished_state=False,
            minimum_reported_epoch=1000,
            required_summary_keys=(
                "eval/test_auroc",
                "eval/stratified/hard_neg_auroc",
                "eval/stratified/in_type_hard_neg_auroc",
            ),
        )
        if args.transformer_completion_evidence is not None
        else None
    )
    if transformer_terminal is None or transformer_completion is None:
        raise ValueError(
            "Provide both --transformer-terminal-checkpoint and "
            "--transformer-completion-evidence"
        )
    if mlp_terminal is None and args.mlp_completion_evidence is None:
        raise ValueError(
            "Provide either --mlp-terminal-checkpoint or "
            "--mlp-completion-evidence"
        )
    mlp_completion = (
        _require_wandb_completion_evidence(
            args.mlp_completion_evidence,
            mlp_cfg.wandb_run_name,
            mlp_cfg,
        )
        if args.mlp_completion_evidence is not None
        else None
    )

    positives, uniform, hard = _sample_base_panel(
        bundle["conn_target"],
        args.n_pairs,
        args.seed,
    )
    rows = []
    for stratum, label, pairs in (
        ("positive", 1, positives),
        ("uniform_negative", 0, uniform),
        ("hard_negative", 0, hard),
    ):
        rows.extend((src, tgt, label, stratum) for src, tgt in pairs)

    encode_indices = np.unique(
        np.asarray([(row[0], row[1]) for row in rows], dtype=np.int64).ravel()
    )
    print("Building Transformer scorer")
    transformer_scorer = _build_connectoformer_scorer(
        bundle["model"],
        transformer_cfg,
        bundle["dataset"],
        encode_indices,
        device,
    )
    print("Scoring Transformer")
    transformer_logits = _score_rows(transformer_scorer, rows)
    print("Scoring reversed Transformer positives")
    reversed_positive_rows = [
        (target, source, label, "reversed_positive")
        for source, target, label, stratum in rows
        if stratum == "positive"
    ]
    transformer_reverse_logits = _score_rows(
        transformer_scorer,
        reversed_positive_rows,
    )
    del transformer_scorer

    print("Building matched MLP scorer")
    mlp_scorer = _build_mlp_scorer(
        args.mlp_checkpoint,
        bundle["dataset"],
        bundle["conn_target"],
        device,
    )
    print("Scoring matched MLP")
    mlp_logits = _score_rows(mlp_scorer, rows)
    print("Scoring reversed matched-MLP positives")
    mlp_reverse_logits = _score_rows(mlp_scorer, reversed_positive_rows)

    arbor_scorer, arbor_resolution, arbor_cache = _build_arbor_scorer(bundle)
    src = np.asarray([row[0] for row in rows], dtype=np.int64)
    tgt = np.asarray([row[1] for row in rows], dtype=np.int64)
    labels = np.asarray([row[2] for row in rows], dtype=np.int8)
    strata = np.asarray([row[3] for row in rows])
    overlap = np.asarray(arbor_scorer(src, tgt), dtype=np.float32)
    positive_mask = strata == "positive"
    positive_src = src[positive_mask]
    positive_tgt = tgt[positive_mask]
    positive_overlap = overlap[positive_mask]
    reverse_overlap = np.asarray(
        arbor_scorer(positive_tgt, positive_src),
        dtype=np.float32,
    )
    max_overlap_asymmetry = float(
        np.max(np.abs(positive_overlap - reverse_overlap))
    )
    if max_overlap_asymmetry > 1e-7:
        raise RuntimeError(
            "arbor overlap is not symmetric on the directed panel: "
            f"max |forward-reverse|={max_overlap_asymmetry}"
        )
    positive_lookup = bundle["conn_target"]._pos_set_directed
    reciprocal_mask = np.asarray(
        [
            (int(target), int(source)) in positive_lookup
            for source, target in zip(positive_src, positive_tgt)
        ],
        dtype=bool,
    )

    grid_rows = paired_beta_tau_grid(
        labels,
        transformer_logits,
        mlp_logits,
        overlap,
        strata,
    )
    ordering = summarize_ordering(grid_rows)
    direction = paired_direction_comparison(
        transformer_logits[positive_mask],
        transformer_reverse_logits,
        mlp_logits[positive_mask],
        mlp_reverse_logits,
        reciprocal_mask,
    )
    direction["symmetric_arbor_check"] = {
        "max_absolute_forward_reverse_difference": max_overlap_asymmetry,
        "pairwise_margin_invariance": "exact_by_construction",
        "pooled_auroc_invariance": (
            "not guaranteed because pooled AUROC compares scores across pairs"
        ),
    }
    direction["transformer_beta_tau"] = directed_beta_tau_grid(
        transformer_logits[positive_mask],
        transformer_reverse_logits,
        positive_overlap,
        reciprocal_mask,
    )
    direction["mlp_beta_tau"] = directed_beta_tau_grid(
        mlp_logits[positive_mask],
        mlp_reverse_logits,
        positive_overlap,
        reciprocal_mask,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "paired_scores.npz"
    np.savez_compressed(
        score_path,
        source_index=src,
        target_index=tgt,
        label=labels,
        stratum=strata,
        transformer_logit=transformer_logits,
        mlp_logit=mlp_logits,
        arbor_overlap=overlap,
        direction_source_index=positive_src,
        direction_target_index=positive_tgt,
        direction_reciprocal=reciprocal_mask,
        direction_arbor_overlap=positive_overlap,
        transformer_forward_logit=transformer_logits[positive_mask],
        transformer_reverse_logit=transformer_reverse_logits,
        mlp_forward_logit=mlp_logits[positive_mask],
        mlp_reverse_logit=mlp_reverse_logits,
    )
    repo_dir = str(Path(__file__).resolve().parents[1])
    summary = {
        "schema_version": 1,
        "analysis": "paired fixed-checkpoint beta/tau architecture ordering",
        "scope": (
            "Matched validation checkpoints scored on identical pairs; "
            "fixed-barrier sensitivity only, not retraining or selection."
        ),
        "manifest": {
            "git_head": _git_head(repo_dir),
            "transformer_checkpoint": os.path.abspath(
                args.transformer_checkpoint
            ),
            "transformer_checkpoint_sha256": _sha256(
                args.transformer_checkpoint
            ),
            "mlp_checkpoint": os.path.abspath(args.mlp_checkpoint),
            "mlp_checkpoint_sha256": _sha256(args.mlp_checkpoint),
            "matched_config": matched_config,
            "seed": args.seed,
            "n_pairs_requested_per_stratum": args.n_pairs,
            "n_rows": len(rows),
            "arbor_resolution": arbor_resolution,
            "arbor_cache": arbor_cache,
            "score_artifact": str(score_path),
            "transformer_terminal_checkpoint": transformer_terminal,
            "transformer_wandb_completion_evidence": transformer_completion,
            "mlp_terminal_checkpoint": mlp_terminal,
            "mlp_wandb_completion_evidence": mlp_completion,
        },
        "beta_tau_grid": {
            "betas": list(DEFAULT_BETAS),
            "taus": list(DEFAULT_TAUS),
            "rows": grid_rows,
        },
        "ordering_summary": ordering,
        "direction_discrimination": direction,
    }
    summary_path = output_dir / "beta_tau_ordering_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {score_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
