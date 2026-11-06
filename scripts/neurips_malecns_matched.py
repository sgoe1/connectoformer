"""Matched zero-shot male-CNS evaluation for Connectoformer and the 79-D MLP.

Both scoring arms recreate the same deterministic seed-42 pair panel and use
the submitted Connectoformer's H=16 sequence-length eligibility mask. The MLP
still pools its original H=0 branch-token cache, matching its training input.
Each arm saves raw scores and global neuron indices so the summarize command
can verify exact pair identity before running paired bootstrap inference.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.celegans.evaluate import (
    _build_encoded_token_positions,
    build_config,
    encode_all,
    load_checkpoint,
)
from eval.malecns.connectivity_target import load_malecns_data
from eval.malecns.evaluate import (
    _subset_varlen,
    sample_pairs,
    score_pairs,
)
from connectoformer.baselines import (
    BaselineMLP,
    build_baseline_features,
    extract_morpho_features,
)
from connectoformer.config import MorphoEncoderConfig
from connectoformer.conn_target import FlyWireConnectivityTarget
from connectoformer.paths import MALECNS_DATA_DIR
from connectoformer.data import (
    MorphologyDataset,
    build_branch_sequences_varlen,
)


PAIR_PREFIXES = ("pos", "hardneg", "easyneg")
STRATUM_CODES = {"pos": 0, "hardneg": 1, "easyneg": 2}


def _checkpoint_blob(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _config_from_blob(blob: dict) -> MorphoEncoderConfig:
    values = blob.get("config", {})
    return MorphoEncoderConfig.from_dict(values)


def _sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def pair_manifest_hash(pairs: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for prefix in PAIR_PREFIXES:
        for side in ("src", "tgt"):
            key = f"{prefix}_{side}"
            values = pairs[key].detach().cpu().numpy().astype("<i8", copy=False)
            digest.update(key.encode("ascii"))
            digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
            digest.update(values.tobytes())
    return digest.hexdigest()


def _git_head(repo_dir: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cache_path(data, cfg: MorphoEncoderConfig) -> str:
    hier_suffix = (
        f"_H{cfg.hierarchical_summary_tokens}"
        if cfg.hierarchical_summary_tokens > 0
        else ""
    )
    return os.path.join(
        data.cache_dir,
        f"morpho_branch_sequences_varlen_max{cfg.max_branch_segments}_F"
        f"{cfg.branch_feat_dim}{hier_suffix}_{cfg.traversal_order}.pt",
    )


def _load_varlen(data, cfg: MorphoEncoderConfig, n_workers: int) -> tuple[dict, str]:
    cache_path = _cache_path(data, cfg)
    started = time.time()
    varlen = build_branch_sequences_varlen(
        neuron_ids=data.neuron_ids,
        swc_dir=data.swc_dir,
        max_segments=cfg.max_branch_segments,
        branch_feat_dim=cfg.branch_feat_dim,
        n_workers=n_workers,
        traversal_order=cfg.traversal_order,
        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
        cache_path=cache_path,
    )
    print(f"  Loaded token cache {cache_path} in {time.time() - started:.1f}s")
    return varlen, cache_path


def _build_pairs(
    data,
    eligibility_varlen: dict,
    eligibility_cfg: MorphoEncoderConfig,
    n_pos: int,
    n_neg: int,
    hard_neg_frac: float,
    seed: int,
) -> dict[str, torch.Tensor]:
    target = FlyWireConnectivityTarget(
        connections_df=data.connections_df,
        neuron_ids=data.neuron_ids,
        soma_positions=data.soma_positions,
        hard_negative_frac=hard_neg_frac,
        knn_k=64,
        split_mode="random",
        train_frac=0.0,
        seed=seed,
        directed=True,
    )
    pairs = sample_pairs(
        target,
        n_pos=n_pos,
        n_neg=n_neg,
        hard_neg_frac=hard_neg_frac,
        seed=seed,
    )

    cap = int(getattr(eligibility_cfg, "varlen_max_k", 0) or 0)
    if cap > 0:
        seq_lengths = eligibility_varlen["seq_lengths"].cpu().numpy()
        valid = seq_lengths <= cap
        for prefix in PAIR_PREFIXES:
            src = pairs[f"{prefix}_src"]
            tgt = pairs[f"{prefix}_tgt"]
            keep = torch.from_numpy(valid[src.numpy()] & valid[tgt.numpy()])
            pairs[f"{prefix}_src"] = src[keep]
            pairs[f"{prefix}_tgt"] = tgt[keep]

    counts = {
        prefix: len(pairs[f"{prefix}_src"])
        for prefix in PAIR_PREFIXES
    }
    print(f"  Retained pair counts: {counts}")
    print(f"  Pair manifest SHA-256: {pair_manifest_hash(pairs)}")
    return pairs


def _sub_indices(pairs: dict[str, torch.Tensor]) -> tuple[list[int], dict[int, int]]:
    unique = set()
    for prefix in PAIR_PREFIXES:
        unique.update(pairs[f"{prefix}_src"].tolist())
        unique.update(pairs[f"{prefix}_tgt"].tolist())
    sub_indices = sorted(unique)
    return sub_indices, {
        global_idx: local_idx
        for local_idx, global_idx in enumerate(sub_indices)
    }


def _local_pairs(
    pairs: dict[str, torch.Tensor],
    full_to_sub: dict[int, int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        key: torch.tensor(
            [full_to_sub[value] for value in tensor.tolist()],
            dtype=torch.long,
            device=device,
        )
        for key, tensor in pairs.items()
    }


def _morpho_features(data, sub_indices: list[int], n_workers: int) -> torch.Tensor:
    cache_path = os.path.join(data.cache_dir, "morpho_summary_25d.pt")
    full = extract_morpho_features(
        neuron_ids=data.neuron_ids,
        swc_dir=data.swc_dir,
        cache_path=cache_path,
        n_workers=n_workers,
    )
    return full[sub_indices]


def _dataset(
    data,
    cfg: MorphoEncoderConfig,
    varlen_data: dict,
    sub_indices: list[int],
    morpho_features: torch.Tensor,
    device: torch.device,
) -> MorphologyDataset:
    sub_varlen = _subset_varlen(varlen_data, sub_indices)
    count = len(sub_indices)
    dataset = MorphologyDataset(
        node_features=torch.zeros(count, 0, cfg.branch_feat_dim),
        node_mask=torch.zeros(count, 0, dtype=torch.bool),
        cable_lengths=sub_varlen["cable_lengths"],
        neuroblast_ids=torch.zeros(count, dtype=torch.long),
        nt_probs=torch.zeros(count, 6),
        soma_positions=data.soma_positions[sub_indices],
        morpho_features=morpho_features,
    )
    dataset.setup_varlen(sub_varlen, sort_by_length=False)
    dataset.to_device(device)
    return dataset


def _score_mlp(
    checkpoint: str,
    data,
    pairs: dict[str, torch.Tensor],
    n_workers: int,
) -> tuple[dict[str, np.ndarray], dict]:
    device = torch.device("cpu")
    blob = _checkpoint_blob(checkpoint)
    cfg = _config_from_blob(blob)
    if cfg.baseline_mode != "mlp_token_stats_morpho":
        raise ValueError(
            "Expected baseline_mode=mlp_token_stats_morpho, got "
            f"{cfg.baseline_mode!r}"
        )

    varlen, cache_path = _load_varlen(data, cfg, n_workers)
    sub_indices, full_to_sub = _sub_indices(pairs)
    morpho = _morpho_features(data, sub_indices, n_workers)
    dataset = _dataset(
        data, cfg, varlen, sub_indices, morpho, device,
    )
    features, nb_ids, continuous_dim, n_neuroblasts = build_baseline_features(
        dataset,
        cfg.baseline_mode,
        device,
    )
    model = BaselineMLP(
        continuous_dim=continuous_dim,
        n_neuroblasts=n_neuroblasts,
        embedding_dim=cfg.embedding_dim,
        scorer_hidden_dim=cfg.scorer_hidden_dim,
    ).to(device)
    missing, unexpected = model.load_state_dict(
        blob["model_state_dict"],
        strict=False,
    )
    if missing or unexpected:
        raise RuntimeError(
            f"MLP checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    model.eval()

    local = _local_pairs(pairs, full_to_sub, device)
    with torch.inference_mode():
        embeddings = model.encode(features, nb_ids)
        scores = {
            prefix: model.score_pairs(
                embeddings,
                local[f"{prefix}_src"],
                local[f"{prefix}_tgt"],
            ).cpu().numpy()
            for prefix in PAIR_PREFIXES
        }
    return scores, {
        "model_kind": "mlp",
        "input_dim": int(continuous_dim),
        "n_params": int(model.param_count()),
        "token_cache": cache_path,
        "n_unique_neurons": len(sub_indices),
    }


def _score_connectoformer(
    checkpoint: str,
    data,
    cfg: MorphoEncoderConfig,
    eligibility_varlen: dict,
    pairs: dict[str, torch.Tensor],
    n_workers: int,
) -> tuple[dict[str, np.ndarray], dict]:
    if not torch.cuda.is_available():
        raise RuntimeError("Connectoformer arm requires CUDA")
    device = torch.device("cuda")
    model, resolved_cfg = load_checkpoint(
        checkpoint,
        build_config(None),
        device,
        eval_mode="faithful",
    )
    if (
        resolved_cfg.hierarchical_summary_tokens
        != cfg.hierarchical_summary_tokens
    ):
        raise RuntimeError("Eligibility and scoring checkpoint configs differ")

    sub_indices, full_to_sub = _sub_indices(pairs)
    morpho = (
        _morpho_features(data, sub_indices, n_workers)
        if resolved_cfg.include_morpho_summary
        else None
    )
    dataset = _dataset(
        data,
        resolved_cfg,
        eligibility_varlen,
        sub_indices,
        morpho,
        device,
    )
    local = _local_pairs(pairs, full_to_sub, device)

    with torch.inference_mode():
        _, conn_repr, hidden_states, node_mask = encode_all(
            model,
            dataset,
            device,
            resolved_cfg,
        )
        positions = _build_encoded_token_positions(dataset, node_mask, device)
        if getattr(model, "hybrid_cross", None) is not None and positions is not None:
            cross_scorer = model.hybrid_cross.cross_scorer
            if getattr(cross_scorer, "use_proximity_sampling", False):
                cross_scorer._node_positions = positions
        scores = {
            prefix: score_pairs(
                model,
                conn_repr,
                hidden_states,
                node_mask,
                local[f"{prefix}_src"],
                local[f"{prefix}_tgt"],
            )
            for prefix in PAIR_PREFIXES
        }
    return scores, {
        "model_kind": "connectoformer",
        "n_params": int(model.param_count()),
        "token_cache": _cache_path(data, resolved_cfg),
        "n_unique_neurons": len(sub_indices),
        "gpu_name": torch.cuda.get_device_name(device),
    }


def _metric(pos: np.ndarray, neg: np.ndarray) -> dict[str, float | int]:
    labels = np.concatenate([
        np.ones(len(pos), dtype=np.int8),
        np.zeros(len(neg), dtype=np.int8),
    ])
    scores = np.concatenate([pos, neg])
    return {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def _metrics(scores: dict[str, np.ndarray]) -> dict:
    return {
        "overall": _metric(
            scores["pos"],
            np.concatenate([scores["hardneg"], scores["easyneg"]]),
        ),
        "hard_negative": _metric(scores["pos"], scores["hardneg"]),
        "easy_negative": _metric(scores["pos"], scores["easyneg"]),
    }


def _save_scores(
    output_dir: Path,
    pairs: dict[str, torch.Tensor],
    scores: dict[str, np.ndarray],
    metadata: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    flat_src = np.concatenate([
        pairs[f"{prefix}_src"].numpy()
        for prefix in PAIR_PREFIXES
    ]).astype(np.int64)
    flat_tgt = np.concatenate([
        pairs[f"{prefix}_tgt"].numpy()
        for prefix in PAIR_PREFIXES
    ]).astype(np.int64)
    flat_labels = np.concatenate([
        np.ones(len(scores["pos"]), dtype=np.int8),
        np.zeros(len(scores["hardneg"]), dtype=np.int8),
        np.zeros(len(scores["easyneg"]), dtype=np.int8),
    ])
    flat_strata = np.concatenate([
        np.full(
            len(scores[prefix]),
            STRATUM_CODES[prefix],
            dtype=np.int8,
        )
        for prefix in PAIR_PREFIXES
    ])
    flat_scores = np.concatenate([
        scores[prefix]
        for prefix in PAIR_PREFIXES
    ]).astype(np.float32)

    npz_path = output_dir / "scores.npz"
    tmp_npz = output_dir / "scores.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        src=flat_src,
        tgt=flat_tgt,
        labels=flat_labels,
        strata=flat_strata,
        scores=flat_scores,
    )
    os.replace(tmp_npz, npz_path)

    json_path = output_dir / "metrics.json"
    tmp_json = output_dir / "metrics.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_json, json_path)


def _score_command(args: argparse.Namespace) -> None:
    started = time.time()
    repo_dir = os.environ.get("REPO_DIR", str(Path.cwd()))
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", args.n_workers))

    eligibility_blob = _checkpoint_blob(args.eligibility_checkpoint)
    eligibility_cfg = _config_from_blob(eligibility_blob)
    del eligibility_blob
    gc.collect()

    data = load_malecns_data(
        args.data_dir,
        syn_threshold=args.syn_threshold,
    )
    eligibility_varlen, eligibility_cache = _load_varlen(
        data,
        eligibility_cfg,
        n_workers,
    )
    pairs = _build_pairs(
        data,
        eligibility_varlen,
        eligibility_cfg,
        n_pos=args.n_pos,
        n_neg=args.n_neg,
        hard_neg_frac=args.hard_neg_frac,
        seed=args.seed,
    )

    if args.model_kind == "mlp":
        del eligibility_varlen
        gc.collect()
        scores, model_meta = _score_mlp(
            args.checkpoint,
            data,
            pairs,
            n_workers,
        )
    else:
        scores, model_meta = _score_connectoformer(
            args.checkpoint,
            data,
            eligibility_cfg,
            eligibility_varlen,
            pairs,
            n_workers,
        )

    metadata = {
        **model_meta,
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "eligibility_checkpoint": args.eligibility_checkpoint,
        "eligibility_checkpoint_sha256": _sha256_file(
            args.eligibility_checkpoint
        ),
        "eligibility_token_cache": eligibility_cache,
        "pair_manifest_sha256": pair_manifest_hash(pairs),
        "data_dir": args.data_dir,
        "seed": args.seed,
        "n_pos_requested": args.n_pos,
        "n_neg_requested": args.n_neg,
        "hard_neg_frac": args.hard_neg_frac,
        "syn_threshold": args.syn_threshold,
        "metrics": _metrics(scores),
        "git_head": _git_head(repo_dir),
        "runtime_seconds": time.time() - started,
    }
    _save_scores(Path(args.output_dir), pairs, scores, metadata)
    print(json.dumps(metadata, indent=2, sort_keys=True))


def _load_score_artifact(path: str) -> tuple[dict, dict[str, np.ndarray]]:
    root = Path(path)
    with open(root / "metrics.json", encoding="utf-8") as handle:
        metadata = json.load(handle)
    with np.load(root / "scores.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return metadata, arrays


def _paired_bootstrap(
    labels: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    replicates: int,
    seed: int,
) -> dict:
    labels = np.asarray(labels, dtype=np.int8)
    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    deltas_auroc = np.empty(replicates, dtype=np.float64)
    deltas_ap = np.empty(replicates, dtype=np.float64)
    for rep in range(replicates):
        sampled = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        y = labels[sampled]
        a = score_a[sampled]
        b = score_b[sampled]
        deltas_auroc[rep] = (
            roc_auc_score(y, a) - roc_auc_score(y, b)
        )
        deltas_ap[rep] = (
            average_precision_score(y, a)
            - average_precision_score(y, b)
        )

    point_auroc = roc_auc_score(labels, score_a) - roc_auc_score(labels, score_b)
    point_ap = (
        average_precision_score(labels, score_a)
        - average_precision_score(labels, score_b)
    )
    return {
        "n_pos": int(len(pos_idx)),
        "n_neg": int(len(neg_idx)),
        "auroc_delta": float(point_auroc),
        "auroc_ci95": [
            float(value)
            for value in np.quantile(deltas_auroc, [0.025, 0.975])
        ],
        "ap_delta": float(point_ap),
        "ap_ci95": [
            float(value)
            for value in np.quantile(deltas_ap, [0.025, 0.975])
        ],
    }


def _summarize_command(args: argparse.Namespace) -> None:
    transformer_meta, transformer = _load_score_artifact(args.transformer_dir)
    mlp_meta, mlp = _load_score_artifact(args.mlp_dir)
    if (
        transformer_meta["pair_manifest_sha256"]
        != mlp_meta["pair_manifest_sha256"]
    ):
        raise ValueError("Pair manifest hashes differ")
    for key in ("src", "tgt", "labels", "strata"):
        if not np.array_equal(transformer[key], mlp[key]):
            raise ValueError(f"Pair artifact field differs: {key}")

    panels = {
        "overall": np.ones(len(transformer["labels"]), dtype=bool),
        "hard_negative": transformer["strata"] != STRATUM_CODES["easyneg"],
        "easy_negative": transformer["strata"] != STRATUM_CODES["hardneg"],
    }
    summary = {
        "comparison": "connectoformer_minus_mlp",
        "pair_manifest_sha256": transformer_meta["pair_manifest_sha256"],
        "bootstrap": {
            "method": "paired stratified pair bootstrap",
            "replicates": args.bootstrap_replicates,
            "seed": args.bootstrap_seed,
        },
        "transformer": transformer_meta,
        "mlp": mlp_meta,
        "effects": {
            name: _paired_bootstrap(
                transformer["labels"][mask],
                transformer["scores"][mask],
                mlp["scores"][mask],
                replicates=args.bootstrap_replicates,
                seed=args.bootstrap_seed + panel_idx,
            )
            for panel_idx, (name, mask) in enumerate(panels.items())
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.json")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, output)
    print(json.dumps(summary["effects"], indent=2, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score")
    score.add_argument(
        "--model-kind",
        choices=("mlp", "connectoformer"),
        required=True,
    )
    score.add_argument("--checkpoint", required=True)
    score.add_argument("--eligibility-checkpoint", required=True)
    score.add_argument(
        "--data-dir",
        default=str(MALECNS_DATA_DIR),
    )
    score.add_argument("--output-dir", required=True)
    score.add_argument("--n-pos", type=int, default=8192)
    score.add_argument("--n-neg", type=int, default=8192)
    score.add_argument("--hard-neg-frac", type=float, default=0.5)
    score.add_argument("--seed", type=int, default=42)
    score.add_argument("--syn-threshold", type=int, default=5)
    score.add_argument("--n-workers", type=int, default=8)
    score.set_defaults(func=_score_command)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--transformer-dir", required=True)
    summarize.add_argument("--mlp-dir", required=True)
    summarize.add_argument("--output", required=True)
    summarize.add_argument("--bootstrap-replicates", type=int, default=2000)
    summarize.add_argument("--bootstrap-seed", type=int, default=20260729)
    summarize.set_defaults(func=_summarize_command)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
