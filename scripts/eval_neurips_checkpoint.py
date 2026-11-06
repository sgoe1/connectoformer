#!/usr/bin/env python3
"""Replay the confirmatory endpoint evaluation from a saved checkpoint.

This utility intentionally performs no optimization. It reconstructs the exact
sweep configuration and data split, restores the checkpoint, recomputes the
overall and stratified test endpoints, and appends one full-evaluation row to
the sweep's deterministic W&B run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from scripts.train_morpho_encoder import apply_overrides, load_sweep_arm
from connectoformer.data_loading import build_config, prepare_experiment
from connectoformer.model import MorphologyTransformer
from connectoformer.trainer import MorphoEncoderTrainer


_STRATIFIED_SUMMARY_KEYS = {
    "dist_q1_auroc", "dist_q2_auroc", "dist_q3_auroc", "dist_q4_auroc",
    "dist_q1_ap", "dist_q2_ap", "dist_q3_ap", "dist_q4_ap",
    "cross_nb_auroc", "cross_nb_ap",
    "hard_neg_auroc", "hard_neg_ap",
    "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
    "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
    "skeleton_hard_neg_auroc", "skeleton_hard_neg_ap",
    "uniform_auroc", "uniform_ap",
    "syn_count_spearman", "weak_conn_auroc", "directed_auroc",
    "syn_bin_1_1_auroc", "syn_bin_2_4_auroc", "syn_bin_5_9_auroc",
    "syn_bin_10_19_auroc", "syn_bin_20_inf_auroc",
    "retrieval_p@10_syn1", "retrieval_p@10_syn5",
    "retrieval_p@10_syn10", "retrieval_p@50_syn1",
    "retrieval_p@50_syn5", "retrieval_p@50_syn10",
    "brier_score", "ece", "syn_count_r2", "reciprocal_auroc",
}
for _prefix in ("no_arbor_", "arbor_only_"):
    for _key in (
        "auroc", "ap", "uniform_auroc", "uniform_ap",
        "hard_neg_auroc", "hard_neg_ap",
        "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
        "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
        "skeleton_hard_neg_auroc", "skeleton_hard_neg_ap",
        "cross_nb_auroc", "cross_nb_ap",
    ):
        _STRATIFIED_SUMMARY_KEYS.add(f"{_prefix}{_key}")

_REQUIRED_STRATIFIED_KEYS = {
    "hard_neg_auroc",
    "hard_neg_ap",
    "in_type_hard_neg_auroc",
    "in_type_hard_neg_ap",
}


def resolve_sweep_arm(
    sweep_config_path: str,
    arm_index: int,
) -> tuple[str, str]:
    """Return the sweep-state namespace and arm name for an exact arm."""
    sweep_name, arm_name, _ = load_sweep_arm(sweep_config_path, arm_index)
    if not sweep_name or not arm_name:
        raise RuntimeError(
            f"Invalid sweep metadata for arm {arm_index}: "
            f"sweep={sweep_name!r}, arm={arm_name!r}"
        )
    return str(sweep_name), str(arm_name)


def _finite_float(value) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def build_eval_log(
    *,
    checkpoint_epoch: int,
    test_metrics: dict,
    stratified_metrics: dict,
) -> dict:
    """Build and validate the W&B row for a checkpoint-only endpoint replay."""
    missing = sorted(_REQUIRED_STRATIFIED_KEYS - set(stratified_metrics))
    if missing:
        raise RuntimeError(f"Missing required stratified metrics: {missing}")

    log = {
        "epoch": int(checkpoint_epoch) + 1,
        "eval/test_auroc": float(test_metrics["auroc"]),
        "eval/test_ap": float(test_metrics["ap"]),
        "eval/test_conn_loss": float(test_metrics["loss"]),
        "eval/is_full": 1.0,
        "eval/checkpoint_only_repair": 1.0,
        "eval/checkpoint_epoch": int(checkpoint_epoch),
    }
    for key, value in stratified_metrics.items():
        if key not in _STRATIFIED_SUMMARY_KEYS:
            continue
        numeric = _finite_float(value)
        if numeric is not None:
            log[f"eval/stratified/{key}"] = numeric

    for key in _REQUIRED_STRATIFIED_KEYS:
        metric_key = f"eval/stratified/{key}"
        if metric_key not in log:
            raise RuntimeError(f"Required metric is not finite: {metric_key}")
    return log


def _git_head(repo_dir: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sweep-config", required=True)
    parser.add_argument("--arm", required=True, type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--artifact",
        help="JSON artifact path (default: OUTPUT_DIR/checkpoint_eval_repair.json)",
    )
    args = parser.parse_args()

    repo_dir = Path.cwd().resolve()
    output_dir = Path(args.output_dir).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    artifact_path = (
        Path(args.artifact).resolve()
        if args.artifact
        else output_dir / "checkpoint_eval_repair.json"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    cfg, file_config = build_config(args.config)
    sweep_name, arm_name = resolve_sweep_arm(args.sweep_config, args.arm)
    _, _, overrides = load_sweep_arm(args.sweep_config, args.arm)
    apply_overrides(cfg, overrides, file_config)
    cfg.wandb_group = sweep_name
    cfg.wandb_run_name = arm_name

    checkpoint_header = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    checkpoint_epoch = int(checkpoint_header.get("epoch", -1))
    saved_file_config = checkpoint_header.get("file_config")
    if saved_file_config:
        file_config = saved_file_config
    del checkpoint_header

    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    data = prepare_experiment(
        cfg,
        file_config,
        output_dir=str(output_dir),
    )
    cfg.n_neuroblasts = data["n_neuroblasts"]
    model = MorphologyTransformer(cfg)
    trainer = MorphoEncoderTrainer(
        model=model,
        cfg=cfg,
        dataset=data["dataset"],
        conn_target=data["conn_target"],
        device=device,
        output_dir=str(output_dir),
        soma_positions_raw=data.get("soma_positions_raw"),
        allow_wandb_resume=True,
        run_file_config=file_config,
    )
    trainer.resume_from_checkpoint(str(checkpoint_path))
    trainer.model.eval()

    with torch.inference_mode():
        encoded = trainer._encode_all()
        test_metrics = trainer._evaluate("test", encoded=encoded)
        stratified_metrics = trainer._evaluate_stratified("test", encoded)

    eval_log = build_eval_log(
        checkpoint_epoch=checkpoint_epoch,
        test_metrics=test_metrics,
        stratified_metrics=stratified_metrics,
    )
    artifact = {
        "arm_index": args.arm,
        "arm_name": arm_name,
        "sweep_name": sweep_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "repo_head": _git_head(repo_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": eval_log,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if trainer._wandb_run is None:
        raise RuntimeError("W&B run was not initialized; refusing silent repair")
    import wandb

    wandb.log(eval_log)
    wandb.finish(exit_code=0)
    print(json.dumps(artifact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
