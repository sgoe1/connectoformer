#!/usr/bin/env python3
"""Fixed-checkpoint Drosophila feature-family sensitivity panel.

Each intervention masks a prespecified input family, re-encodes the same
neurons, and scores identical held-out pairs. This is a sensitivity diagnostic,
not retraining, feature necessity, or biological causality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict

import numpy as np
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def feature_family_variants() -> OrderedDict:
    return OrderedDict(
        [
            (
                "identity",
                {
                    "kind": "identity",
                    "description": "Unmodified checkpoint inputs",
                },
            ),
            (
                "local_direction",
                {
                    "kind": "feature_dims",
                    "dims": (0, 1, 2),
                    "description": "Mask local-frame branch direction (0-2)",
                },
            ),
            (
                "scalar_morphometrics",
                {
                    "kind": "feature_dims",
                    "dims": tuple(range(3, 15)),
                    "description": "Mask token scalar morphometrics (3-14)",
                },
            ),
            (
                "midpoint_coordinates",
                {
                    "kind": "feature_dims",
                    "dims": (15, 16, 17),
                    "description": "Mask soma-relative normalized midpoint (15-17)",
                },
            ),
            (
                "tree_path_encoding",
                {
                    "kind": "tree_path",
                    "description": "Mask depth and child-rank path encodings",
                },
            ),
            (
                "morpho_summary",
                {
                    "kind": "morpho_summary",
                    "description": "Mask the 25-D global morphology summary",
                },
            ),
            (
                "scalar_plus_morpho_summary",
                {
                    "kind": "composite",
                    "components": (
                        {"kind": "feature_dims", "dims": tuple(range(3, 15))},
                        {"kind": "morpho_summary"},
                    ),
                    "description": (
                        "Jointly mask token scalar morphometrics and the "
                        "25-D global summary"
                    ),
                },
            ),
        ]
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


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.int64, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/base_config.py")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args()

    from eval.eval_coordinate_frame import (
        _score_fixed_pairs,
        paired_stratified_bootstrap,
    )
    from eval.eval_robustness import _sample_fixed_eval_pairs
    from eval.utils import load_config_from_checkpoint, load_model_from_state_dict
    from connectoformer.data_loading import prepare_experiment
    from connectoformer.feature_masking import (
        apply_ablation,
        restore_dataset,
        snapshot_dataset,
    )

    cfg, file_vals, _ = load_config_from_checkpoint(
        args.checkpoint,
        fallback_config_path=args.config,
    )
    cfg.wandb_project = ""
    cfg.wandb_entity = ""
    cfg.wandb_group = ""
    cfg.wandb_run_name = ""
    if not getattr(cfg, "include_morpho_summary", False):
        raise ValueError(
            "Drosophila masking panel requires a checkpoint with "
            "include_morpho_summary=True"
        )
    device = torch.device(args.device)

    print("Loading clean data...")
    clean_data = prepare_experiment(
        cfg,
        file_vals,
    )
    dataset = clean_data["dataset"]
    conn_target = clean_data["conn_target"]
    snapshot = snapshot_dataset(dataset)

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

    variants = feature_family_variants()
    if args.variants:
        unknown = sorted(set(args.variants) - set(variants))
        if unknown:
            parser.error(
                f"unknown feature variants {unknown}; available: {list(variants)}"
            )
        if "identity" not in args.variants:
            parser.error("--variants must include identity as the reference")
        requested = set(args.variants)
        variants = OrderedDict(
            (name, intervention)
            for name, intervention in variants.items()
            if name in requested
        )

    raw_scores = {}
    summary_variants = []
    identity_scores = None
    for variant_index, (name, intervention) in enumerate(variants.items()):
        restore_dataset(dataset, snapshot)
        apply_ablation(dataset, intervention)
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
        print(f"{name}: AUROC={auroc:.6f} elapsed={elapsed:.1f}s")

        raw_scores[f"{name}_positive"] = pos_scores
        raw_scores[f"{name}_negative"] = neg_scores
        row = {
            "name": name,
            "description": intervention["description"],
            "intervention": intervention,
            "auroc": auroc,
            "elapsed_seconds": float(elapsed),
        }
        if identity_scores is None:
            identity_scores = (auroc, pos_scores, neg_scores)
            row.update(
                {
                    "delta_auroc": 0.0,
                    "delta_ci_95": [0.0, 0.0],
                    "ci_method": "reference",
                    "bootstrap_replicates": 0,
                }
            )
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
    score_path = os.path.join(args.output_dir, "feature_family_scores.npz")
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
        "analysis": "fixed-checkpoint Drosophila feature-family sensitivity",
        "scope": (
            "Zero masking on one fixed checkpoint and identical held-out pairs; "
            "not retraining, necessity, causal attribution, or a biological "
            "decomposition."
        ),
        "git_head": _git_head(PROJECT_ROOT),
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "device": args.device,
        "seed": args.seed,
        "n_positive_pairs": len(eval_pairs[0]),
        "n_negative_pairs": len(eval_pairs[2]),
        "score_artifact": os.path.basename(score_path),
        "variants": summary_variants,
    }
    summary_path = os.path.join(
        args.output_dir,
        "feature_family_summary.json",
    )
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {score_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
