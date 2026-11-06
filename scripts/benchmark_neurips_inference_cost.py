#!/usr/bin/env python3
"""Benchmark matched Transformer/MLP inference cost on one fixed pair panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from scripts.neurips_pairscore_posthoc import _sample_base_panel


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


def _state_parameter_count(checkpoint_path: str) -> int:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state = checkpoint["model_state_dict"]
    return int(sum(value.numel() for value in state.values() if torch.is_tensor(value)))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory_snapshot(device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    return {
        "allocated_mb": float(torch.cuda.memory_allocated(device) / 2**20),
        "reserved_mb": float(torch.cuda.memory_reserved(device) / 2**20),
        "peak_allocated_mb": float(
            torch.cuda.max_memory_allocated(device) / 2**20
        ),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved(device) / 2**20),
    }


def _score_timing(
    scorer,
    source: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict:
    for _ in range(warmup):
        scorer(source, target)
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = (
        torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    )
    timings = []
    for _ in range(repeats):
        _sync(device)
        started = time.perf_counter()
        scorer(source, target)
        _sync(device)
        timings.append((time.perf_counter() - started) * 1000.0)

    timings_arr = np.asarray(timings, dtype=np.float64)
    peak_increment_mb = None
    if device.type == "cuda":
        peak_increment_mb = float(
            (torch.cuda.max_memory_allocated(device) - baseline_allocated) / 2**20
        )
    return {
        "warmup_batches": int(warmup),
        "timed_batches": int(repeats),
        "pairs_per_batch": int(len(source)),
        "median_ms_per_batch": float(np.median(timings_arr)),
        "p90_ms_per_batch": float(np.quantile(timings_arr, 0.9)),
        "mean_ms_per_batch": float(statistics.fmean(timings)),
        "median_microseconds_per_pair": float(
            np.median(timings_arr) * 1000.0 / len(source)
        ),
        "peak_incremental_allocated_mb": peak_increment_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("transformer", "mlp"), required=True)
    parser.add_argument("--transformer-checkpoint", required=True)
    parser.add_argument("--mlp-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-pairs", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260725)
    args = parser.parse_args()

    from eval.render_method_comparison import (
        _build_connectoformer_scorer,
        _build_mlp_scorer,
    )
    from eval.utils import load_from_checkpoint

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requested but CUDA is unavailable")

    bundle_device = device if args.architecture == "transformer" else torch.device("cpu")
    bundle = load_from_checkpoint(
        args.transformer_checkpoint,
        device=bundle_device,
    )
    positives, uniform, _ = _sample_base_panel(
        bundle["conn_target"],
        args.n_pairs,
        args.seed,
    )
    rows = positives + uniform
    source = torch.as_tensor([row[0] for row in rows], dtype=torch.long)
    target = torch.as_tensor([row[1] for row in rows], dtype=torch.long)
    if len(source) < args.batch_size:
        raise ValueError(
            f"Only {len(source)} fixed rows available for batch size {args.batch_size}"
        )
    source = source[: args.batch_size]
    target = target[: args.batch_size]
    encode_indices = np.unique(
        np.asarray(rows, dtype=np.int64).reshape(-1)
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    before_build = _memory_snapshot(device)
    _sync(device)
    build_started = time.perf_counter()
    if args.architecture == "transformer":
        score_k = int(getattr(bundle["cfg"], "cross_attn_score_k", 0))
        if score_k != 256:
            raise ValueError(f"Expected Transformer K=256, found {score_k}")
        scorer = _build_connectoformer_scorer(
            bundle["model"],
            bundle["cfg"],
            bundle["dataset"],
            encode_indices,
            device,
        )
        parameter_count = _state_parameter_count(args.transformer_checkpoint)
        checkpoint_path = args.transformer_checkpoint
    else:
        score_k = None
        scorer = _build_mlp_scorer(
            args.mlp_checkpoint,
            bundle["dataset"],
            bundle["conn_target"],
            device,
        )
        parameter_count = _state_parameter_count(args.mlp_checkpoint)
        checkpoint_path = args.mlp_checkpoint
    _sync(device)
    build_seconds = time.perf_counter() - build_started
    after_build = _memory_snapshot(device)

    timing = _score_timing(
        scorer,
        source,
        target,
        device,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    summary = {
        "schema_version": 1,
        "analysis": "matched inference cost benchmark",
        "scope": (
            "One fixed Random seed256/fold3 panel on one GPU. Build cost includes "
            "encoding the fixed unique-neuron panel; scoring cost reuses cached "
            "representations."
        ),
        "git_head": _git_head(str(Path(__file__).resolve().parents[1])),
        "architecture": args.architecture,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "checkpoint": os.path.abspath(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "parameter_count": parameter_count,
        "cross_attention_score_k": score_k,
        "n_fixed_rows": int(len(rows)),
        "n_unique_neurons_encoded": int(len(encode_indices)),
        "build": {
            "seconds": float(build_seconds),
            "before": before_build,
            "after": after_build,
        },
        "cached_scoring": timing,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.architecture}_cost_summary.json"
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
