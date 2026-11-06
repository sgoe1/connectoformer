#!/usr/bin/env python3
"""Projection-distance and local-segment controls for synapse localization.

This fixed-checkpoint analysis joins the exact cached token assignments back to
the raw FlyWire synapse coordinates. It then reports pre/post localization on
paired common-support restrictions for synapse-to-token projection distance and
the local segment scale. No checkpoint weights or labels are changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from eval.neurips_fixed_localization import (
    checkpoint_manifest,
    deterministic_test_pairs,
    encode_neurons,
    load_exact_synapse_cache,
    normalized_token_positions,
    paired_bootstrap_delta,
    score_pair_variant,
)


METRICS = (
    "auroc",
    "precision_at_10",
    "recall_at_10",
    "hit_at_10",
    "reciprocal_rank",
)
PHYSICAL_PROJECTION_THRESHOLDS_NM = (100, 250, 500, 1000, 2000, 5000)


def resolve_swc_dir(
    override: str | os.PathLike | None,
    checkpoint_value: str | os.PathLike | None,
    default: str | os.PathLike,
) -> Path:
    """Resolve physical SWCs without trusting an empty checkpoint path."""
    return Path(override or checkpoint_value or default)


def _cache_slice(cache: dict, directed_key: int) -> tuple[int, int] | None:
    pair_keys = cache["pair_keys"].numpy()
    position = int(np.searchsorted(pair_keys, int(directed_key)))
    if position >= len(pair_keys) or int(pair_keys[position]) != int(directed_key):
        return None
    offsets = cache["pair_offsets"]
    return int(offsets[position]), int(offsets[position + 1])


def choose_cache_orientations(
    cache: dict,
    sources: torch.Tensor,
    targets: torch.Tensor,
) -> list[dict]:
    """Mirror lookup_pair_node_labels: prefer forward, otherwise reverse."""
    population_size = int(cache["M_MAX"])
    choices = []
    for pair_index, (source, target) in enumerate(
        zip(sources.tolist(), targets.tolist())
    ):
        forward = int(source) * population_size + int(target)
        reverse = int(target) * population_size + int(source)
        cache_range = _cache_slice(cache, forward)
        if cache_range is not None:
            choices.append({
                "pair_index": pair_index,
                "source": int(source),
                "target": int(target),
                "directed_key": forward,
                "reversed": False,
                "cache_range": cache_range,
            })
            continue
        cache_range = _cache_slice(cache, reverse)
        if cache_range is not None:
            choices.append({
                "pair_index": pair_index,
                "source": int(source),
                "target": int(target),
                "directed_key": reverse,
                "reversed": True,
                "cache_range": cache_range,
            })
    return choices


def filter_orientations_with_swc(
    orientations: list[dict],
    neuron_ids: list,
    swc_dir: str | os.PathLike,
) -> tuple[list[dict], set[int]]:
    """Exclude pairs lacking the physical SWC needed for distance controls."""
    neuron_indices = {
        int(choice[side])
        for choice in orientations
        for side in ("source", "target")
    }
    missing = {
        index
        for index in neuron_indices
        if not (Path(swc_dir) / f"{neuron_ids[index]}.swc").is_file()
    }
    filtered = [
        choice
        for choice in orientations
        if choice["source"] not in missing and choice["target"] not in missing
    ]
    return filtered, missing


def scan_raw_synapses(
    synapse_path: str | os.PathLike,
    neuron_ids: list,
    directed_keys: list[int],
    population_size: int,
    chunk_size: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Read raw coordinates for selected directed keys in original row order."""
    all_ids = np.asarray(neuron_ids, dtype=np.int64)
    suffixes = all_ids % (10**9)
    sort_order = np.argsort(suffixes)
    sorted_suffixes = suffixes[sort_order]
    sorted_indices = np.arange(len(all_ids), dtype=np.int64)[sort_order]
    wanted = np.unique(np.asarray(directed_keys, dtype=np.int64))
    collected_keys = []
    collected_pre = []
    collected_post = []

    usecols = [
        "pre_root_id_720575940",
        "pre_x",
        "pre_y",
        "pre_z",
        "post_root_id_720575940",
        "post_x",
        "post_y",
        "post_z",
    ]
    dtypes = {
        "pre_root_id_720575940": np.int64,
        "post_root_id_720575940": np.int64,
        "pre_x": np.float32,
        "pre_y": np.float32,
        "pre_z": np.float32,
        "post_x": np.float32,
        "post_y": np.float32,
        "post_z": np.float32,
    }

    def map_ids(values: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(sorted_suffixes, values.astype(np.int64))
        in_range = positions < len(sorted_suffixes)
        clipped = np.clip(positions, 0, len(sorted_suffixes) - 1)
        matched = in_range & (sorted_suffixes[clipped] == values)
        result = np.full(len(values), -1, dtype=np.int64)
        result[matched] = sorted_indices[clipped[matched]]
        return result

    started = time.time()
    total = 0
    for chunk_index, chunk in enumerate(pd.read_csv(
        synapse_path,
        usecols=usecols,
        dtype=dtypes,
        chunksize=int(chunk_size),
    )):
        total += len(chunk)
        pre_index = map_ids(chunk["pre_root_id_720575940"].values)
        post_index = map_ids(chunk["post_root_id_720575940"].values)
        valid = (pre_index >= 0) & (post_index >= 0) & (pre_index != post_index)
        keys = pre_index * int(population_size) + post_index
        positions = np.searchsorted(wanted, keys)
        in_range = positions < len(wanted)
        clipped = np.clip(positions, 0, max(len(wanted) - 1, 0))
        selected = valid & in_range
        if len(wanted):
            selected &= wanted[clipped] == keys
        else:
            selected[:] = False
        if selected.any():
            collected_keys.append(keys[selected])
            collected_pre.append(
                chunk.loc[selected, ["pre_x", "pre_y", "pre_z"]]
                .to_numpy(dtype=np.float64)
            )
            collected_post.append(
                chunk.loc[selected, ["post_x", "post_y", "post_z"]]
                .to_numpy(dtype=np.float64)
            )
        print(
            f"  raw scan chunk {chunk_index + 1}: {total:,} rows, "
            f"{sum(len(values) for values in collected_keys):,} selected "
            f"[{time.time() - started:.0f}s]",
            flush=True,
        )

    if not collected_keys:
        return {}
    keys = np.concatenate(collected_keys)
    pre = np.concatenate(collected_pre)
    post = np.concatenate(collected_post)
    order = np.argsort(keys, kind="mergesort")
    keys, pre, post = keys[order], pre[order], post[order]
    unique, starts, counts = np.unique(
        keys, return_index=True, return_counts=True
    )
    return {
        int(key): (
            pre[start:start + count],
            post[start:start + count],
        )
        for key, start, count in zip(unique, starts, counts)
    }


def physical_token_metadata(
    dataset,
    neuron_ids: list,
    swc_dir: str,
    neuron_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct cache-space token positions and local segment scales in nm."""
    from connectoformer.data import (
        _compute_segment_properties,
        _compute_tree_features,
        _decompose_segments,
        parse_swc_tree,
    )

    root_id = neuron_ids[int(neuron_index)]
    tree = parse_swc_tree(Path(swc_dir) / f"{root_id}.swc")
    if len(tree["positions"]) < 2:
        raise ValueError(f"Missing/invalid SWC for {root_id}")
    tree_features = _compute_tree_features(tree)
    segments = _decompose_segments(tree, tree_features)
    properties = _compute_segment_properties(segments, tree, tree_features)
    features = dataset._varlen_node_features[int(neuron_index)]
    normalized = features[:, 15:18].numpy().astype(np.float64)
    positions = (
        normalized * properties["extent"][None, :]
        + properties["soma_pos"][None, :]
    )
    local_scale = (
        features[:, 3].numpy().astype(np.float64)
        * float(properties["max_seg_len"])
    )
    token_type = dataset._varlen_token_type[int(neuron_index)].numpy()
    anchors = dataset._varlen_summary_anchor_segment_idx[int(neuron_index)].numpy()
    summary = (token_type == 1) & (anchors >= 0)
    if summary.any():
        local_scale[summary] = properties["seg_lengths"][anchors[summary]]
    return positions, local_scale, token_type


def projection_stats(
    raw_coordinates: np.ndarray,
    token_indices: np.ndarray,
    token_positions: np.ndarray,
    token_scales: np.ndarray,
    token_types: np.ndarray,
) -> dict:
    valid = (
        (token_indices >= 0)
        & (token_indices < len(token_positions))
        & np.isfinite(raw_coordinates).all(axis=1)
    )
    if not valid.any():
        return {"n_synapses": 0}
    token_indices = token_indices[valid].astype(np.int64)
    distances = np.linalg.norm(
        raw_coordinates[valid] - token_positions[token_indices], axis=1
    )
    scales = token_scales[token_indices]
    return {
        "n_synapses": int(len(distances)),
        "projection_nm_median": float(np.median(distances)),
        "projection_nm_p90": float(np.percentile(distances, 90)),
        "projection_nm_max": float(np.max(distances)),
        "segment_scale_nm_median": float(np.median(scales)),
        "segment_scale_nm_p90": float(np.percentile(scales, 90)),
        "summary_assignment_fraction": float(
            np.mean(token_types[token_indices] == 1)
        ),
    }


def summarize_restriction(
    records: list[dict],
    selector,
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    selected = [record for record in records if selector(record)]
    result = {"n_pairs": int(len(selected)), "metrics": {}}
    for metric_index, metric in enumerate(METRICS):
        pre = np.asarray([
            record["pre"].get(metric, np.nan) for record in selected
        ], dtype=np.float64)
        post = np.asarray([
            record["post"].get(metric, np.nan) for record in selected
        ], dtype=np.float64)
        result["metrics"][metric] = paired_bootstrap_delta(
            pre,
            post,
            bootstrap_replicates,
            seed + metric_index,
        )
    return result


def build_restriction_panel(
    records: list[dict],
    bootstrap_replicates: int,
    seed: int,
) -> dict:
    panel = {
        "delta_definition": "post_minus_pre",
        "all_pairs": summarize_restriction(
            records, lambda _: True, bootstrap_replicates, seed
        ),
        "physical_projection_thresholds_nm": {},
        "empirical_common_support": {},
    }
    if not records:
        return panel
    for threshold_index, threshold in enumerate(
        PHYSICAL_PROJECTION_THRESHOLDS_NM
    ):
        panel["physical_projection_thresholds_nm"][str(threshold)] = (
            summarize_restriction(
                records,
                lambda record, limit=threshold: (
                    record["pre"]["projection_nm_p90"] <= limit
                    and record["post"]["projection_nm_p90"] <= limit
                ),
                bootstrap_replicates,
                seed + 100 * (threshold_index + 1),
            )
        )

    projection_values = np.asarray([
        record[side]["projection_nm_p90"]
        for record in records
        for side in ("pre", "post")
    ])
    segment_values = np.asarray([
        record[side]["segment_scale_nm_median"]
        for record in records
        for side in ("pre", "post")
    ])
    for quantile_index, quantile in enumerate((0.5, 0.75, 0.9)):
        projection_limit = float(np.quantile(projection_values, quantile))
        segment_limit = float(np.quantile(segment_values, quantile))
        key = f"q{int(quantile * 100)}_both_covariates"
        panel["empirical_common_support"][key] = {
            "projection_nm_p90_limit": projection_limit,
            "segment_scale_nm_median_limit": segment_limit,
            "result": summarize_restriction(
                records,
                lambda record, p=projection_limit, s=segment_limit: (
                    record["pre"]["projection_nm_p90"] <= p
                    and record["post"]["projection_nm_p90"] <= p
                    and record["pre"]["segment_scale_nm_median"] <= s
                    and record["post"]["segment_scale_nm_median"] <= s
                ),
                bootstrap_replicates,
                seed + 1000 * (quantile_index + 1),
            ),
        }
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-pairs", type=int, default=1000)
    parser.add_argument("--encode-chunk-size", type=int, default=16)
    parser.add_argument("--raw-chunk-size", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--swc-dir",
        default="",
        help="Physical FlyWire SWCs; defaults to checkpoint or repository data.",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device)
    from eval.utils import load_from_checkpoint
    from connectoformer.paths import FLYWIRE_DATA_DIR, FLYWIRE_FILES
    from connectoformer.synapse_node_labels import lookup_pair_node_labels

    bundle = load_from_checkpoint(args.checkpoint, device=device)
    model = bundle["model"]
    model.eval()
    cfg = bundle["cfg"]
    dataset = bundle["dataset"]
    neuron_ids = bundle["neuron_ids"]
    swc_dir = resolve_swc_dir(
        args.swc_dir,
        bundle["swc_dir"],
        FLYWIRE_DATA_DIR / "sk_lod1_783_healed",
    )
    print(f"Using physical SWCs from {swc_dir}", flush=True)
    conn_target = bundle["conn_target"]
    if model.cross_scorer is None:
        raise ValueError("Checkpoint has no cross-attention scorer")
    if not getattr(dataset, "is_varlen", False):
        raise ValueError("Projection control currently requires varlen branches")

    synapse_cache, cache_path = load_exact_synapse_cache(cfg, neuron_ids)
    pos_src, pos_tgt = deterministic_test_pairs(
        conn_target, args.n_pairs, args.seed
    )
    orientations = choose_cache_orientations(
        synapse_cache, pos_src, pos_tgt
    )
    cache_matched_count = len(orientations)
    print(
        f"Found exact cache records for {cache_matched_count}/{len(pos_src)} pairs",
        flush=True,
    )
    orientations, missing_swc_indices = filter_orientations_with_swc(
        orientations, neuron_ids, swc_dir
    )
    missing_swc_pair_count = cache_matched_count - len(orientations)
    if missing_swc_pair_count:
        print(
            f"Excluded {missing_swc_pair_count} pairs spanning "
            f"{len(missing_swc_indices)} neurons without physical SWCs",
            flush=True,
        )
    raw_by_key = scan_raw_synapses(
        FLYWIRE_FILES["synapses"],
        neuron_ids,
        [choice["directed_key"] for choice in orientations],
        int(synapse_cache["M_MAX"]),
        args.raw_chunk_size,
    )

    chosen_pair_indices = torch.tensor(
        [choice["pair_index"] for choice in orientations], dtype=torch.long
    )
    chosen_src = pos_src[chosen_pair_indices]
    chosen_tgt = pos_tgt[chosen_pair_indices]
    all_indices = torch.unique(torch.cat([chosen_src, chosen_tgt]))
    encoded = encode_neurons(
        model, dataset, all_indices, device, args.encode_chunk_size
    )
    metadata = {}
    for count, neuron_index in enumerate(all_indices.tolist()):
        metadata[neuron_index] = physical_token_metadata(
            dataset, neuron_ids, swc_dir, neuron_index
        )
        if (count + 1) % 100 == 0:
            print(
                f"  reconstructed {count + 1}/{len(all_indices)} SWCs",
                flush=True,
            )

    records = []
    for output_index, choice in enumerate(orientations):
        source = choice["source"]
        target = choice["target"]
        cache_start, cache_end = choice["cache_range"]
        raw = raw_by_key.get(choice["directed_key"])
        if raw is None:
            raise ValueError(f"No raw rows for cache key {choice['directed_key']}")
        raw_pre, raw_post = raw
        expected = cache_end - cache_start
        if len(raw_pre) != expected:
            raise ValueError(
                f"Raw/cache count mismatch for {choice['directed_key']}: "
                f"{len(raw_pre)} != {expected}"
            )
        cache_pre = synapse_cache["pre_node_idx"][cache_start:cache_end].numpy()
        cache_post = synapse_cache["post_node_idx"][cache_start:cache_end].numpy()
        if choice["reversed"]:
            source_raw, source_nodes = raw_post, cache_post
            target_raw, target_nodes = raw_pre, cache_pre
        else:
            source_raw, source_nodes = raw_pre, cache_pre
            target_raw, target_nodes = raw_post, cache_post

        source_hidden = encoded[source]
        target_hidden = encoded[target]
        label_k = max(len(source_hidden), len(target_hidden))
        pre_labels, post_labels, has_data = lookup_pair_node_labels(
            synapse_cache,
            torch.tensor([source]),
            torch.tensor([target]),
            K=label_k,
        )
        if not bool(has_data[0]):
            continue
        pre_metrics, post_metrics = score_pair_variant(
            model.cross_scorer,
            source_hidden,
            target_hidden,
            normalized_token_positions(dataset, source, len(source_hidden)),
            normalized_token_positions(dataset, target, len(target_hidden)),
            pre_labels[0, :len(source_hidden)],
            post_labels[0, :len(target_hidden)],
            device,
            score_k=256,
        )
        source_meta = metadata[source]
        target_meta = metadata[target]
        pre_metrics.update(projection_stats(
            source_raw, source_nodes, *source_meta
        ))
        post_metrics.update(projection_stats(
            target_raw, target_nodes, *target_meta
        ))
        records.append({
            "pair_index": int(choice["pair_index"]),
            "source_index": source,
            "target_index": target,
            "cache_reversed": bool(choice["reversed"]),
            "pre": pre_metrics,
            "post": post_metrics,
        })
        if (output_index + 1) % 50 == 0:
            print(
                f"  scored {output_index + 1}/{len(orientations)} pairs",
                flush=True,
            )

    summary = {
        **checkpoint_manifest(args.checkpoint, cache_path),
        "analysis": "fixed_checkpoint_projection_control",
        "interpretation": (
            "Paired fixed-checkpoint restrictions; no retraining or causal claim."
        ),
        "raw_synapse_table": str(FLYWIRE_FILES["synapses"]),
        "coordinate_units": "nanometers",
        "seed": args.seed,
        "n_pairs_requested": int(len(pos_src)),
        "n_pairs_cache_matched": int(cache_matched_count),
        "n_pairs_excluded_missing_swc": int(missing_swc_pair_count),
        "n_neurons_missing_swc": int(len(missing_swc_indices)),
        "n_pairs_analyzed": int(len(records)),
        "restriction_panel": build_restriction_panel(
            records, args.bootstrap_replicates, args.seed
        ),
    }
    records_path = os.path.join(args.output_dir, "projection_control_records.json")
    summary_path = os.path.join(args.output_dir, "projection_control_summary.json")
    with open(records_path, "w") as handle:
        json.dump(records, handle)
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
