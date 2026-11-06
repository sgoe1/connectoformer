#!/usr/bin/env python3
"""Fixed-checkpoint token-resolution and selection sensitivity panel."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from eval.neurips_fixed_localization import (
    aggregate_side_records,
    checkpoint_manifest,
    deterministic_test_pairs,
    encode_neurons,
    load_exact_synapse_cache,
    normalized_token_positions,
    paired_bootstrap_delta,
    score_pair_variant,
)


VARIANTS = OrderedDict([
    ("uniform_k256", {"score_k": 256}),
    ("uniform_k512", {"score_k": 512}),
    ("uniform_k768", {"score_k": 768}),
    (
        "proximity_centroid_k512",
        {"score_k": 512, "proximity": True, "proximity_mode": "centroid"},
    ),
    (
        "proximity_pairwise_k512",
        {"score_k": 512, "proximity": True, "proximity_mode": "pairwise"},
    ),
])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-pairs", type=int, default=1000)
    parser.add_argument("--encode-chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    from eval.utils import load_from_checkpoint
    from connectoformer.synapse_node_labels import lookup_pair_node_labels

    print(f"Loading fixed checkpoint on {device}: {args.checkpoint}", flush=True)
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    model = bundle["model"]
    dataset = bundle["dataset"]
    cfg = bundle["cfg"]
    neuron_ids = bundle["neuron_ids"]
    conn_target = bundle["conn_target"]
    if model.cross_scorer is None:
        raise ValueError("Checkpoint has no cross-attention scorer")
    model.eval()

    synapse_cache, cache_path = load_exact_synapse_cache(cfg, neuron_ids)
    pos_src, pos_tgt = deterministic_test_pairs(
        conn_target, args.n_pairs, args.seed
    )
    all_indices = torch.unique(torch.cat([pos_src, pos_tgt]))
    print(
        f"Encoding {len(all_indices)} neurons for {len(pos_src)} unique pairs",
        flush=True,
    )
    encoded = encode_neurons(
        model, dataset, all_indices, device, args.encode_chunk_size
    )

    records = {name: [] for name in VARIANTS}
    skipped = 0
    started = time.time()
    for pair_index, (source, target) in enumerate(
        zip(pos_src.tolist(), pos_tgt.tolist())
    ):
        source_hidden = encoded[source]
        target_hidden = encoded[target]
        source_positions = normalized_token_positions(
            dataset, source, len(source_hidden)
        )
        target_positions = normalized_token_positions(
            dataset, target, len(target_hidden)
        )
        label_k = max(len(source_hidden), len(target_hidden))
        pre_labels, post_labels, has_data = lookup_pair_node_labels(
            synapse_cache,
            torch.tensor([source]),
            torch.tensor([target]),
            K=label_k,
        )
        if not bool(has_data[0]) or not pre_labels[0].any() or not post_labels[0].any():
            skipped += 1
            continue
        pre_labels = pre_labels[0, :len(source_hidden)]
        post_labels = post_labels[0, :len(target_hidden)]
        for name, settings in VARIANTS.items():
            pre_metrics, post_metrics = score_pair_variant(
                model.cross_scorer,
                source_hidden,
                target_hidden,
                source_positions,
                target_positions,
                pre_labels,
                post_labels,
                device,
                **settings,
            )
            records[name].append({
                "pair_index": pair_index,
                "source_index": source,
                "target_index": target,
                "pre": pre_metrics,
                "post": post_metrics,
            })
        if (pair_index + 1) % 50 == 0:
            elapsed = time.time() - started
            print(
                f"  scored {pair_index + 1}/{len(pos_src)} pairs "
                f"in {elapsed / 60:.1f} min",
                flush=True,
            )

    summary = {
        **checkpoint_manifest(args.checkpoint, cache_path),
        "analysis": "fixed_checkpoint_token_resolution",
        "interpretation": (
            "Inference-only sensitivity; no weights were retrained or selected."
        ),
        "seed": args.seed,
        "n_pairs_requested": int(len(pos_src)),
        "n_pairs_skipped": int(skipped),
        "variants": {},
    }
    baseline = records["uniform_k256"]
    metrics = (
        "auroc",
        "precision_at_10",
        "recall_at_10",
        "hit_at_10",
        "reciprocal_rank",
        "selection_recall",
    )
    for variant_index, (name, variant_records) in enumerate(records.items()):
        pre = [record["pre"] for record in variant_records]
        post = [record["post"] for record in variant_records]
        variant_summary = {
            "settings": VARIANTS[name],
            "pre": aggregate_side_records(pre),
            "post": aggregate_side_records(post),
            "paired_delta_vs_uniform_k256": {"pre": {}, "post": {}},
        }
        if name != "uniform_k256":
            for side in ("pre", "post"):
                for metric_index, metric in enumerate(metrics):
                    left = np.asarray([
                        record[side].get(metric, np.nan) for record in baseline
                    ], dtype=np.float64)
                    right = np.asarray([
                        record[side].get(metric, np.nan)
                        for record in variant_records
                    ], dtype=np.float64)
                    variant_summary["paired_delta_vs_uniform_k256"][side][metric] = (
                        paired_bootstrap_delta(
                            left,
                            right,
                            args.bootstrap_replicates,
                            args.seed + 1000 * variant_index + metric_index,
                        )
                    )
        summary["variants"][name] = variant_summary

    records_path = os.path.join(args.output_dir, "token_resolution_records.json")
    summary_path = os.path.join(args.output_dir, "token_resolution_summary.json")
    with open(records_path, "w") as handle:
        json.dump(records, handle)
    with open(summary_path, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
