#!/usr/bin/env python3
"""Strict full-sequence synapse localization for one trained checkpoint.

This is the inference-only rescoring behind the paper's strict retrieval
table (Table 4) and the appendix full-sequence localization table. Unlike
the pair-conditioned localization AUROC reported during training, every
token of each neuron is a candidate:

1. Sample connected test pairs with the target's first
   ``sample_batch(n, n, split="test")`` call after initialization (the
   same call order as the paper; no pair-level token cap is imposed).
2. Encode each sampled neuron's full token sequence once.
3. For each pair, run the cross-attention scorer on the two full sequences
   and form the raw (temperature-scaled cosine) token-by-token score
   matrix. Reduce it by log-sum-exp to one score per token on the
   presynaptic side (rows) and postsynaptic side (columns).
4. Look up the pair's true synapse-bearing tokens in the token-aligned
   synapse-node label cache (validated against the dataset's neuron-ID
   order, traversal order and summary-token count) and compute Hit@k,
   tree-hop and within-h-hop metrics per side.

Outputs in ``--output-dir``:

- ``panel.npz``           sampled pair indices, root IDs and token lengths
- ``manifest.json``       checkpoint / label-cache / panel SHA-256 and counts
- ``pair_records.jsonl``  one record per sampled pair with per-side metrics
- ``summary.json``        per-side aggregates plus the manifest

The reported Hit@k tables, exact chance comparator and intervals are
derived from these files by ``scripts/summarize_strict_localization.py``.

Usage:
    python eval/eval_strict_localization.py \\
        --checkpoint results/final_v3/connectoformer_best_seed1024/best.pt \\
        --output-dir results/strict_localization
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from eval.eval_synapse_localization_soft import (
    _aggregate,
    _build_adjacency,
    _get_parent_idx,
    _per_side_metrics,
)
from eval.neurips_fixed_localization import sha256_file

# Pairs whose longer neuron exceeds this many tokens are outside the
# training-time sequence limit; the count is recorded in the manifest and the
# summarizer reports the within-limit subset separately.
TRAINING_TOKEN_CAP = 2048


def load_checkpoint_model(checkpoint: str, device: torch.device) -> tuple:
    """Load (cfg, file_vals, model) from a checkpoint with strict key matching.

    Unlike ``eval.utils.load_model_from_state_dict`` this never prunes or
    re-initializes parameters: after compiled-key canonicalization, MHA
    migration and removal of retired research-only modules, the checkpoint
    must match the model exactly and contain only finite weights.
    """
    from connectoformer.legacy import strip_dropped_keys
    from connectoformer.model import MorphologyTransformer, migrate_mha_state_dict
    from connectoformer.trainer import MorphoEncoderTrainer
    from eval.utils import load_config_from_checkpoint

    cfg, file_vals, ckpt = load_config_from_checkpoint(checkpoint)
    state = migrate_mha_state_dict(dict(ckpt["model_state_dict"]))
    state, dropped = strip_dropped_keys(state)
    if dropped:
        print(f"  Dropped {len(dropped)} weights of removed modules: "
              f"{sorted(dropped)[:5]}")
    model = MorphologyTransformer(cfg)
    state = MorphoEncoderTrainer._align_model_state_dict_to_target(
        state, model.state_dict())
    if not all(torch.isfinite(x).all() for x in state.values()
               if x.is_floating_point()):
        raise ValueError("Checkpoint contains nonfinite weights")
    model.load_state_dict(state, strict=True)
    del ckpt, state
    return cfg, file_vals, model.to(device).eval()


def label_cache_spec(cfg, dataset) -> dict:
    """Tokenization fields the synapse-node label cache must match."""
    return dict(
        k_nodes=cfg.k_nodes,
        is_varlen=dataset.is_varlen,
        traversal_order=cfg.traversal_order if dataset.is_varlen else None,
        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
    )


def default_label_cache_path(cfg, dataset) -> str:
    """The release's token-aligned label cache for this checkpoint's tokens.

    For the paper checkpoint (variable-length BFS tokens with 16 summary
    tokens) this is ``<FlyWire dir>/synapse_node_labels_varlen_H16_bfs.pt``.
    """
    from connectoformer.paths import FLYWIRE_DATA_DIR
    from connectoformer.synapse_node_labels import get_synapse_node_cache_path

    return get_synapse_node_cache_path(
        cfg.cache_dir or str(FLYWIRE_DATA_DIR), **label_cache_spec(cfg, dataset))


def encode_full_sequences(model, dataset, indices, device, chunk_size):
    """Encode neurons in chunks; keep padded hidden states and masks on CPU."""
    from connectoformer.visualization import _build_batch

    encoded = {}
    for start in range(0, len(indices), chunk_size):
        subset = indices[start:start + chunk_size]
        batch = _build_batch(dataset, subset, device)
        with torch.no_grad():
            hidden, mask = model._encode_hidden_states(batch)
        for j, index in enumerate(subset.tolist()):
            encoded[index] = (hidden[j].detach().cpu(), mask[j].detach().cpu())
        del hidden, mask, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Encoded {min(start + chunk_size, len(indices))}/{len(indices)}",
              flush=True)
    return encoded


def pair_token_scores(cross_scorer, ha, ma, hb, mb, device) -> np.ndarray:
    """Raw (K_a, K_b) cross-attention token scores for one full-sequence pair."""
    ka, kb = int(ma.sum()), int(mb.sum())
    with torch.no_grad():
        hsa, hsb = cross_scorer._cross_attend_chunk(
            ha.unsqueeze(0).to(device), hb.unsqueeze(0).to(device),
            ma.unsqueeze(0).to(device), mb.unsqueeze(0).to(device))
        pre = torch.nn.functional.normalize(cross_scorer.pre_proj(hsa), dim=-1)
        post = torch.nn.functional.normalize(cross_scorer.post_proj(hsb), dim=-1)
        sim = (pre @ post.transpose(1, 2)
               * cross_scorer.log_temperature.exp()).squeeze(0)
        return sim[:ka, :kb].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True,
                        help="New directory for the rescoring outputs "
                             "(must not already contain results).")
    parser.add_argument("--n-pairs", type=int, default=1000,
                        help="Connected test pairs from the first "
                             "sample_batch(n, n, split='test') call.")
    parser.add_argument("--label-cache", default=None,
                        help="Token-aligned synapse-node label cache "
                             "(default: the cache matching the checkpoint's "
                             "tokenization under the FlyWire data dir, e.g. "
                             "synapse_node_labels_varlen_H16_bfs.pt).")
    parser.add_argument("--encode-chunk-size", type=int, default=32,
                        help="Neurons encoded per forward pass.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="The paper values were produced on CUDA.")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("panel.npz", "manifest.json", "pair_records.jsonl", "summary.json"):
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output / name}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable (use --device cpu)")
    device = torch.device(args.device)

    from connectoformer.data_loading import prepare_experiment
    from connectoformer.synapse_node_labels import (
        lookup_pair_node_labels, validate_synapse_node_cache)

    print(f"Loading {args.checkpoint} on {device}", flush=True)
    cfg, file_vals, model = load_checkpoint_model(args.checkpoint, device)
    if getattr(model, "cross_scorer", None) is None:
        raise ValueError("Checkpoint has no cross-attention scorer")
    cfg.n_neuroblasts = 0
    data = prepare_experiment(cfg, file_vals, output_dir=str(output))
    cfg.n_neuroblasts = data["n_neuroblasts"]
    dataset, target = data["dataset"], data["conn_target"]
    ids = np.asarray(data["neuron_ids"], dtype=np.int64)

    # Labels must describe exactly this tokenization and neuron-ID order.
    cache_path = args.label_cache or default_label_cache_path(cfg, dataset)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    valid, reason = validate_synapse_node_cache(
        cache, ids.tolist(), **label_cache_spec(cfg, dataset))
    if not valid:
        raise ValueError(f"Incompatible synapse-node label cache {cache_path}: {reason}")

    # Same sampling call as the paper: first test batch after initialization.
    src, tgt, _, _ = target.sample_batch(
        args.n_pairs, args.n_pairs, device=device, split="test")
    src, tgt = src[:args.n_pairs], tgt[:args.n_pairs]
    pair_ids = np.column_stack((src.cpu().numpy(), tgt.cpu().numpy()))
    lengths = dataset.seq_lengths[torch.from_numpy(pair_ids)]
    np.savez_compressed(output / "panel.npz", source_index=pair_ids[:, 0],
                        target_index=pair_ids[:, 1], source_root_id=ids[pair_ids[:, 0]],
                        target_root_id=ids[pair_ids[:, 1]],
                        source_length=lengths[:, 0].numpy(),
                        target_length=lengths[:, 1].numpy())
    manifest = {
        "scope": "Raw full-sequence localization rescore of a fixed checkpoint, not training",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "panel_sha256": sha256_file(output / "panel.npz"),
        "label_cache": str(Path(cache_path).resolve()),
        "label_cache_sha256": sha256_file(cache_path),
        "sampling": f"First test sample_batch({args.n_pairs},{args.n_pairs}) "
                    "after original cfg initialization",
        "root_id_count": len(ids), "n_pairs": len(src),
        "n_unique_neurons": len(np.unique(pair_ids)),
        "training_token_cap": TRAINING_TOKEN_CAP,
        "n_pairs_above_training_cap": int(
            (lengths.max(dim=1).values > TRAINING_TOKEN_CAP).sum()),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)

    unique = torch.unique(torch.cat((src, tgt)))
    encoded = encode_full_sequences(model, dataset, unique, device,
                                    max(1, args.encode_chunk_size))
    gc.collect()

    records = []
    started = time.monotonic()
    with (output / "pair_records.jsonl").open("x") as stream:
        for i, (a, b) in enumerate(pair_ids):
            ha, ma = encoded[int(a)]
            hb, mb = encoded[int(b)]
            ka, kb = int(ma.sum()), int(mb.sum())
            row = {"source_index": int(a), "target_index": int(b),
                   "source_root_id": int(ids[a]), "target_root_id": int(ids[b]),
                   "source_length": ka, "target_length": kb, "pre": None, "post": None}
            scores = pair_token_scores(model.cross_scorer, ha, ma, hb, mb, device)
            if not np.isfinite(scores).all():
                raise ValueError(f"Nonfinite localization score: pair {i}")
            pre_label, post_label, has_data = lookup_pair_node_labels(
                cache, src[i:i + 1].cpu(), tgt[i:i + 1].cpu(), K=max(ka, kb))
            if bool(has_data[0]) and ka > 0 and kb > 0:
                # Log-sum-exp marginals: rows -> presynaptic, columns -> postsynaptic.
                for side, index, k, marginal, labels in (
                        ("pre", int(a), ka, np.logaddexp.reduce(scores, axis=1),
                         pre_label[0, :ka]),
                        ("post", int(b), kb, np.logaddexp.reduce(scores, axis=0),
                         post_label[0, :kb])):
                    adjacency = _build_adjacency(
                        _get_parent_idx(dataset, index, k)[:k], k)
                    row[side] = _per_side_metrics(marginal, labels.numpy(), adjacency, k)
            row["has_pair_labels"] = bool(has_data[0])
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            records.append(row)
            if (i + 1) % 100 == 0:
                print(f"Scored {i + 1}/{len(pair_ids)}, "
                      f"elapsed {time.monotonic() - started:.1f}s", flush=True)

    summary = {side: _aggregate([r[side] for r in records if r[side] is not None])
               for side in ("pre", "post")}
    summary.update(
        n_pairs=len(records),
        n_complete_pair_sides=sum(
            r["pre"] is not None and r["post"] is not None for r in records),
        records_sha256=sha256_file(output / "pair_records.jsonl"),
        manifest=manifest)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
