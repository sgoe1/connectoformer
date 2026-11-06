#!/usr/bin/env python3
"""Fixed-checkpoint coordinate-frame stress tests for the NeurIPS rebuttal.

The branch midpoint coordinates in dimensions 15-17 are soma-centered and
per-axis extent-normalized. Global translation therefore cancels exactly during
tokenization. This script evaluates the remaining frame sensitivities on the
same checkpoint and deterministic positive/negative pairs:

- axis permutation;
- coordinate sign reflections;
- proper rotations;
- removal of midpoint coordinates.

These are fixed-checkpoint sensitivity tests, not retraining experiments and
not claims of biological causality.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


@dataclass
class CoordinateSnapshot:
    """Original midpoint tensors needed to reset each intervention."""

    fixed: Optional[torch.Tensor]
    varlen: Optional[list[torch.Tensor]]


def _rodrigues_rotation(axis, angle_degrees: float) -> torch.Tensor:
    axis_arr = np.asarray(axis, dtype=np.float64)
    axis_arr /= np.linalg.norm(axis_arr)
    x, y, z = axis_arr
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    angle = np.deg2rad(angle_degrees)
    matrix = (
        np.eye(3, dtype=np.float64) * np.cos(angle)
        + (1.0 - np.cos(angle)) * np.outer(axis_arr, axis_arr)
        + np.sin(angle) * skew
    )
    return torch.from_numpy(matrix.astype(np.float32))


def coordinate_variants() -> OrderedDict:
    """Return the prespecified deterministic coordinate interventions."""

    return OrderedDict(
        [
            ("identity", torch.eye(3, dtype=torch.float32)),
            (
                "axis_swap_xy",
                torch.tensor(
                    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                    dtype=torch.float32,
                ),
            ),
            (
                "sign_flip_x",
                torch.diag(torch.tensor([-1.0, 1.0, 1.0])),
            ),
            (
                "sign_flip_xyz",
                -torch.eye(3, dtype=torch.float32),
            ),
            (
                "rotation_z_90",
                torch.tensor(
                    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                    dtype=torch.float32,
                ),
            ),
            (
                "rotation_dorsoventral_z_180",
                torch.tensor(
                    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
                    dtype=torch.float32,
                ),
            ),
            (
                "rotation_oblique_60",
                _rodrigues_rotation((1.0, 2.0, 3.0), 60.0),
            ),
            ("no_position", None),
        ]
    )


def snapshot_midpoints(dataset) -> CoordinateSnapshot:
    """Clone only dimensions 15-17, avoiding a full dataset deep copy."""

    fixed = None
    node_features = getattr(dataset, "node_features", None)
    if node_features is not None and node_features.shape[-1] >= 18:
        fixed = node_features[..., 15:18].clone()

    varlen = None
    varlen_features = getattr(dataset, "_varlen_node_features", None)
    if varlen_features is not None:
        varlen = [
            features[:, 15:18].clone()
            if features.shape[-1] >= 18 else None
            for features in varlen_features
        ]
    return CoordinateSnapshot(fixed=fixed, varlen=varlen)


def apply_coordinate_variant(
    dataset,
    snapshot: CoordinateSnapshot,
    matrix: Optional[torch.Tensor],
) -> None:
    """Reset midpoint inputs and apply one row-vector coordinate transform."""

    def transformed(original: torch.Tensor) -> torch.Tensor:
        if matrix is None:
            return torch.zeros_like(original)
        return original @ matrix.to(dtype=original.dtype, device=original.device).T

    if snapshot.fixed is not None:
        dataset.node_features[..., 15:18].copy_(
            transformed(snapshot.fixed)
        )

    if snapshot.varlen is not None:
        for features, original in zip(
            dataset._varlen_node_features, snapshot.varlen
        ):
            if original is not None:
                features[:, 15:18].copy_(transformed(original))


def _score_fixed_pairs(model, dataset, conn_target, device, cfg, eval_pairs):
    from connectoformer.trainer import MorphoEncoderTrainer

    trainer = MorphoEncoderTrainer(
        model=model,
        cfg=cfg,
        dataset=dataset,
        conn_target=conn_target,
        device=device,
        output_dir="/tmp/coordinate_frame_eval",
    )
    encoded = trainer._encode_all()
    pos_src, pos_tgt, neg_src, neg_tgt = eval_pairs
    pos_scores = trainer._score_pairs(encoded, pos_src, pos_tgt)
    neg_scores = trainer._score_pairs(encoded, neg_src, neg_tgt)
    labels = np.concatenate(
        [np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    )
    scores = np.concatenate([pos_scores, neg_scores])
    auroc = float(roc_auc_score(labels, scores))
    del encoded, trainer
    gc.collect()
    return (
        auroc,
        np.asarray(pos_scores, dtype=np.float32),
        np.asarray(neg_scores, dtype=np.float32),
    )


def paired_stratified_bootstrap(
    baseline_pos: np.ndarray,
    baseline_neg: np.ndarray,
    variant_pos: np.ndarray,
    variant_neg: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    """Bootstrap the paired AUROC change on identical positive/negative pairs."""

    rng = np.random.default_rng(seed)
    labels = np.concatenate(
        [np.ones(len(baseline_pos)), np.zeros(len(baseline_neg))]
    )
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        pos_idx = rng.integers(0, len(baseline_pos), len(baseline_pos))
        neg_idx = rng.integers(0, len(baseline_neg), len(baseline_neg))
        baseline_scores = np.concatenate(
            [baseline_pos[pos_idx], baseline_neg[neg_idx]]
        )
        variant_scores = np.concatenate(
            [variant_pos[pos_idx], variant_neg[neg_idx]]
        )
        deltas[replicate] = (
            roc_auc_score(labels, variant_scores)
            - roc_auc_score(labels, baseline_scores)
        )
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "ci_method": "paired stratified pair bootstrap",
        "bootstrap_replicates": int(replicates),
        "delta_ci_95": [float(low), float(high)],
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.int64, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate fixed-checkpoint coordinate-frame sensitivity"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/base_config.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help=(
            "Optional subset of coordinate variants. Identity is required "
            "and is always evaluated first."
        ),
    )
    args = parser.parse_args()

    from eval.eval_robustness import _sample_fixed_eval_pairs
    from eval.utils import load_config_from_checkpoint, load_model_from_state_dict
    from connectoformer.data_loading import prepare_experiment

    cfg, file_vals, _ = load_config_from_checkpoint(
        args.checkpoint,
        fallback_config_path=args.config,
    )
    cfg.wandb_project = ""
    cfg.wandb_entity = ""
    cfg.wandb_group = ""
    cfg.wandb_run_name = ""
    device = torch.device(args.device)

    print("Loading clean data...")
    clean_data = prepare_experiment(
        cfg,
        file_vals,
    )
    dataset = clean_data["dataset"]
    conn_target = clean_data["conn_target"]
    snapshot = snapshot_midpoints(dataset)

    print("Loading fixed checkpoint...")
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model = load_model_from_state_dict(
        cfg,
        checkpoint["model_state_dict"],
        device,
    )
    model.eval()

    eval_pairs = _sample_fixed_eval_pairs(
        conn_target,
        cfg,
        device,
        seed=args.seed,
    )
    print(
        f"Fixed pairs: {len(eval_pairs[0])} positive, "
        f"{len(eval_pairs[2])} negative"
    )

    variants = coordinate_variants()
    if args.variants:
        unknown = sorted(set(args.variants) - set(variants))
        if unknown:
            parser.error(
                f"unknown coordinate variants {unknown}; "
                f"available: {list(variants)}"
            )
        if "identity" not in args.variants:
            parser.error("--variants must include identity as the reference")
        requested = set(args.variants)
        variants = OrderedDict(
            (name, matrix)
            for name, matrix in variants.items()
            if name in requested
        )
    raw_scores = {}
    summary_variants = []
    identity_scores = None
    for variant_index, (name, matrix) in enumerate(variants.items()):
        print(f"\n{'=' * 68}\nVariant: {name}\n{'=' * 68}")
        apply_coordinate_variant(dataset, snapshot, matrix)
        started = time.time()
        auroc, pos_scores, neg_scores = _score_fixed_pairs(
            model,
            dataset,
            conn_target,
            device,
            cfg,
            eval_pairs,
        )
        elapsed = time.time() - started
        print(f"AUROC: {auroc:.6f} ({elapsed:.1f}s)")
        raw_scores[f"{name}_positive"] = pos_scores
        raw_scores[f"{name}_negative"] = neg_scores

        row = {
            "name": name,
            "auroc": auroc,
            "elapsed_seconds": float(elapsed),
            "matrix": matrix.tolist() if matrix is not None else None,
            "determinant": (
                float(torch.det(matrix).item()) if matrix is not None else None
            ),
        }
        if identity_scores is None:
            identity_scores = (auroc, pos_scores, neg_scores)
            row["delta_auroc"] = 0.0
            row["delta_ci_95"] = [0.0, 0.0]
            row["ci_method"] = "reference"
            row["bootstrap_replicates"] = 0
        else:
            row["delta_auroc"] = auroc - identity_scores[0]
            row.update(
                paired_stratified_bootstrap(
                    identity_scores[1],
                    identity_scores[2],
                    pos_scores,
                    neg_scores,
                    replicates=args.bootstrap_replicates,
                    seed=args.seed + variant_index,
                )
            )
        summary_variants.append(row)

    os.makedirs(args.output_dir, exist_ok=True)
    score_path = os.path.join(args.output_dir, "coordinate_frame_scores.npz")
    raw_scores.update(
        {
            "positive_source": _tensor_to_numpy(eval_pairs[0]),
            "positive_target": _tensor_to_numpy(eval_pairs[1]),
            "negative_source": _tensor_to_numpy(eval_pairs[2]),
            "negative_target": _tensor_to_numpy(eval_pairs[3]),
        }
    )
    np.savez_compressed(score_path, **raw_scores)

    summary = {
        "schema_version": 1,
        "analysis": "fixed-checkpoint coordinate-frame sensitivity",
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "device": args.device,
        "seed": args.seed,
        "n_positive_pairs": len(eval_pairs[0]),
        "n_negative_pairs": len(eval_pairs[2]),
        "translation_invariance": {
            "status": "exact_by_construction",
            "reason": (
                "Token midpoints use (midpoint - soma) / per-axis extent, "
                "so adding the same global translation to midpoint and soma "
                "cancels exactly."
            ),
        },
        "scope": (
            "Transforms midpoint token dimensions 15-17. This is a "
            "fixed-checkpoint sensitivity panel, not retraining or causality."
        ),
        "score_artifact": os.path.basename(score_path),
        "variants": summary_variants,
    }
    summary_path = os.path.join(
        args.output_dir,
        "coordinate_frame_summary.json",
    )
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"\nSaved scores: {score_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
