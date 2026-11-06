"""Zero-shot C. elegans evaluation of Drosophila-trained morphology encoder.

Loads a checkpoint trained on FlyWire Drosophila data, encodes C. elegans
SWC skeletons, and evaluates connectivity prediction via AUROC. By default
the evaluator preserves checkpoint-supported morphology conditioning (currently
25D morpho-summary features) so the zero-shot scorer matches the trained
architecture; pass ``--eval-mode pure-token`` for the old token-only ablation.

Usage:
    python eval/celegans/evaluate.py \
        --checkpoint /path/to/best_model.pt \
        --config configs/celegans_eval_config.py
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

from connectoformer.config import MorphoEncoderConfig
from connectoformer.legacy import strip_dropped_keys
from connectoformer.model import MorphologyTransformer, migrate_mha_state_dict
from connectoformer.paths import CELEGANS_DATA_DIR
from connectoformer.data import (
    build_growth_ordered_sequences,
    build_branch_sequences,
    build_branch_sequences_varlen,
    MorphologyDataset,
)
from eval.celegans.connectivity_target import CelegansConnectivityTarget


def load_config_file(path: str) -> dict:
    """Load a Python config file and return uppercase variables as dict."""
    spec = importlib.util.spec_from_file_location("config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: getattr(mod, k) for k in dir(mod) if k.isupper()}


def build_config(config_path: str) -> MorphoEncoderConfig:
    """Build MorphoEncoderConfig from config file."""
    file_vals = load_config_file(config_path) if config_path else {}
    kwargs = {}
    for field_name in MorphoEncoderConfig.__dataclass_fields__:
        upper = field_name.upper()
        if upper in file_vals:
            kwargs[field_name] = file_vals[upper]
    return MorphoEncoderConfig(**kwargs)


def load_checkpoint(checkpoint_path: str, cfg: MorphoEncoderConfig, device: torch.device,
                    eval_mode: str = "faithful"):
    """Load model from checkpoint, optionally overriding config from checkpoint.

    Returns:
        (model, resolved_config)
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # If checkpoint contains config, use it to reconstruct the model
    # (ensures architecture matches). Species-specific conditioning channels
    # are disabled unless we can faithfully build them for C. elegans.
    if "config" in ckpt:
        ckpt_cfg_dict = dict(ckpt["config"])
        print(f"  Checkpoint config keys: {sorted(ckpt_cfg_dict.keys())}")

        if eval_mode not in ("faithful", "pure-token"):
            raise ValueError(f"eval_mode must be faithful or pure-token, got {eval_mode!r}")

        original_conditioning = {
            flag: bool(ckpt_cfg_dict.get(flag, False))
            for flag in (
                "include_neuroblast_id",
                "include_nt_probs",
                "include_soma_position",
                "include_cable_length",
                "include_flow",
                "include_connectivity_tags",
                "include_morpho_summary",
            )
        }

        # Disable channels whose semantics do not transfer cleanly across
        # species. Morpho-summary is SWC-derived and can be rebuilt here, so
        # faithful mode keeps it when the checkpoint used it.
        disabled_flags = [
            "include_neuroblast_id",
            "include_nt_probs",
            "include_soma_position",
            "include_cable_length",
            "include_flow",
            "include_connectivity_tags",
        ]
        if eval_mode == "pure-token":
            disabled_flags.append("include_morpho_summary")

        for flag in disabled_flags:
            ckpt_cfg_dict[flag] = False

        kept = [
            flag for flag, was_enabled in original_conditioning.items()
            if was_enabled and bool(ckpt_cfg_dict.get(flag, False))
        ]
        disabled = [
            flag for flag, was_enabled in original_conditioning.items()
            if was_enabled and not bool(ckpt_cfg_dict.get(flag, False))
        ]
        print(f"  Eval mode: {eval_mode}")
        if kept:
            print(f"  Preserving conditioning: {', '.join(kept)}")
        if disabled:
            print(f"  Disabled cross-species conditioning: {', '.join(disabled)}")

        # Rebuild config from checkpoint values
        cfg = MorphoEncoderConfig.from_dict(ckpt_cfg_dict)
    else:
        print("  No config in checkpoint, using provided config file")

    migrate_mha_state_dict(ckpt["model_state_dict"])
    model = MorphologyTransformer(cfg)
    sd, _ = strip_dropped_keys(ckpt["model_state_dict"])
    # Drop keys with shape mismatches (conditioning layers not used).
    for key in list(sd.keys()):
        if key in model.state_dict() and sd[key].shape != model.state_dict()[key].shape:
            del sd[key]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    model = model.to(device)
    model.eval()
    return model, cfg


def _conn_repr_to_probe_embedding(conn_repr: torch.Tensor) -> torch.Tensor:
    """Collapse connectivity representations to a 2D embedding for probes.

    Older checkpoints expose `(M, E)` pooled embeddings. Newer summary-slot
    checkpoints expose `(M, S, D)` connectivity representations. For transfer
    probes and cosine baselines we average across slots to obtain one vector
    per neuron.
    """
    if conn_repr.dim() == 2:
        return conn_repr
    if conn_repr.dim() == 3:
        return conn_repr.mean(dim=1)
    raise ValueError(f"Unsupported connectivity representation shape: {tuple(conn_repr.shape)}")


def _log_nonfinite_neurons(M: int, label: str, **tensors) -> None:
    """Print which neurons (if any) produced non-finite encoder outputs."""
    for tag, t in tensors.items():
        if t is None:
            continue
        bad = (~torch.isfinite(t).all(dim=tuple(range(1, t.dim())))).nonzero(as_tuple=True)[0]
        if len(bad):
            print(f"  encode_all ({label}): {len(bad)}/{M} neurons have non-finite "
                  f"{tag} (indices: {bad[:10].tolist()}"
                  f"{'...' if len(bad) > 10 else ''})")


def encode_all(model, dataset, device, cfg):
    """Encode all neurons without gradient.

    Returns:
        probe_embeddings: (M, E) tensor for cosine/probe evaluation.
        conn_repr: scorer-facing connectivity representation.
        hidden_states: (M, K, d_model) tensor.
        node_mask: (M, K) bool tensor aligned to hidden_states.
    """
    from torch.utils.data import DataLoader

    M = len(dataset)
    D = cfg.d_model

    if dataset.is_varlen:
        lengths = dataset.seq_lengths.cpu()
        K = max(int(lengths.max().item()), 1)
        all_hidden = torch.zeros(M, K, D, device=device, dtype=torch.float32)
        all_node_mask = torch.zeros(M, K, device=device, dtype=torch.bool)
        all_probe_emb = None
        all_conn_repr = None

        # Keep C. elegans neuron order intact for connectivity IDs, but avoid
        # one giant padded batch when a long neuron would inflate memory.
        token_budget = int(getattr(cfg, "varlen_chunk_token_budget", 0) or 12288)
        token_budget = max(token_budget, 1)
        chunks = []
        start = 0
        while start < M:
            end = start + 1
            max_len = max(int(lengths[start].item()), 1)
            while end < M:
                next_len = max(int(lengths[end].item()), 1)
                proposed_max = max(max_len, next_len)
                if proposed_max * (end - start + 1) > token_budget:
                    break
                max_len = proposed_max
                end += 1
            chunks.append((start, end))
            start = end

        with torch.no_grad():
            for start, end in chunks:
                batch = _build_varlen_batch(dataset, range(start, end), device)
                emb, hidden = model.encode(batch)
                conn_repr = getattr(model, "_last_conn_repr", emb)
                probe_emb = _conn_repr_to_probe_embedding(conn_repr)
                B, K_chunk = hidden.shape[:2]

                if all_probe_emb is None:
                    all_probe_emb = torch.empty(
                        M, probe_emb.shape[-1], device=device, dtype=torch.float32)
                if all_conn_repr is None:
                    all_conn_repr = torch.empty(
                        (M, *conn_repr.shape[1:]), device=device, dtype=torch.float32)

                all_probe_emb[start:start + B] = probe_emb.float()
                all_conn_repr[start:start + B] = conn_repr.float()
                all_hidden[start:start + B, :K_chunk] = hidden.float()
                all_node_mask[start:start + B, :K_chunk] = batch["node_mask"]

        _log_nonfinite_neurons(M, "varlen",
                                probe_emb=all_probe_emb,
                                conn_repr=all_conn_repr,
                                hidden=all_hidden)
        return all_probe_emb, all_conn_repr, all_hidden, all_node_mask

    if cfg.use_branch_tokens:
        K = cfg.k_branches
    else:
        K = cfg.k_nodes

    all_hidden = torch.empty(M, K, D, device=device, dtype=torch.float32)
    all_node_mask = torch.empty(M, K, device=device, dtype=torch.bool)
    all_probe_emb = None
    all_conn_repr = None

    dataloader = DataLoader(
        dataset, batch_size=min(256, M), shuffle=False,
        collate_fn=_collate_fn,
    )

    offset = 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            emb, hidden = model.encode(batch)
            conn_repr = getattr(model, "_last_conn_repr", emb)
            probe_emb = _conn_repr_to_probe_embedding(conn_repr)

            B = emb.shape[0]

            if all_probe_emb is None:
                all_probe_emb = torch.empty(
                    M, probe_emb.shape[-1], device=device, dtype=torch.float32)
            if all_conn_repr is None:
                all_conn_repr = torch.empty(
                    (M, *conn_repr.shape[1:]), device=device, dtype=torch.float32)

            all_probe_emb[offset:offset + B] = probe_emb.float()
            all_conn_repr[offset:offset + B] = conn_repr.float()
            all_hidden[offset:offset + B] = hidden.float()
            all_node_mask[offset:offset + B] = batch["node_mask"].bool()
            offset += B

    _log_nonfinite_neurons(M, "fixed",
                            probe_emb=all_probe_emb,
                            conn_repr=all_conn_repr,
                            hidden=all_hidden)
    return all_probe_emb, all_conn_repr, all_hidden, all_node_mask


def _collate_fn(items):
    """Simple collate: stack all tensors."""
    batch = {}
    for key in items[0]:
        batch[key] = torch.stack([item[key] for item in items])
    return batch


def _build_varlen_batch(dataset, indices, device):
    """Build a padded batch from MorphologyDataset varlen lists."""
    idx_list = list(indices)
    B = len(idx_list)
    lengths = dataset.seq_lengths[idx_list]
    max_k = max(int(lengths.max().item()), 1)
    feat_dim = dataset._varlen_node_features[0].shape[-1]

    node_features = torch.zeros(B, max_k, feat_dim)
    node_mask = torch.zeros(B, max_k, dtype=torch.bool)
    path_depths = torch.zeros(B, max_k, dtype=torch.long)
    path_child_indices = torch.zeros(B, max_k, dtype=torch.long)
    parent_token_idx = torch.full((B, max_k), -1, dtype=torch.long)
    token_type = torch.zeros(B, max_k, dtype=torch.long)

    for b, i in enumerate(idx_list):
        L = int(lengths[b].item())
        if L <= 0:
            continue
        node_features[b, :L] = dataset._varlen_node_features[i][:L]
        node_mask[b, :L] = True
        path_depths[b, :L] = dataset._varlen_path_depths[i][:L]
        path_child_indices[b, :L] = dataset._varlen_path_child_indices[i][:L]
        parent_token_idx[b, :L] = dataset._varlen_parent_token_idx[i][:L]
        if dataset._varlen_token_type is not None:
            token_type[b, :L] = dataset._varlen_token_type[i][:L]

    batch = {
        "node_features": node_features.to(device),
        "node_mask": node_mask.to(device),
        "cable_length": dataset.cable_lengths[idx_list].to(device),
        "neuroblast_id": dataset.neuroblast_ids[idx_list].to(device),
        "nt_probs": dataset.nt_probs[idx_list].to(device),
        "soma_position": dataset.soma_positions[idx_list].to(device),
        "path_depths": path_depths.to(device),
        "path_child_indices": path_child_indices.to(device),
        "parent_token_idx": parent_token_idx.to(device),
    }
    if dataset._varlen_token_type is not None:
        batch["token_type"] = token_type.to(device)
    if dataset.flow_ids is not None:
        batch["flow_id"] = dataset.flow_ids[idx_list].to(device)
    if dataset.connectivity_tags is not None:
        batch["connectivity_tags"] = dataset.connectivity_tags[idx_list].to(device)
    if dataset.morpho_features is not None:
        batch["morpho_summary"] = dataset.morpho_features[idx_list].to(device)
    return batch


def _load_celegans_morpho_summary(neuron_ids, swc_dir: Path,
                                  n_workers: int) -> torch.Tensor:
    """Build the same 25D morpho-summary conditioning used by FlyWire runs."""
    from connectoformer.baselines import extract_morpho_features

    # C. elegans is small enough to recompute. Avoid the generic morpho cache
    # here because it does not record neuron_ids and could silently reuse a
    # same-sized cache with a different ordering.
    features = extract_morpho_features(
        neuron_ids=neuron_ids,
        swc_dir=str(swc_dir),
        cache_path=None,
        n_workers=n_workers,
    )
    if features.shape[1] != 25:
        raise ValueError(f"Expected 25D morpho summary, got shape {tuple(features.shape)}")
    finite = torch.isfinite(features).all(dim=1)
    print(f"  Morpho summary features: {tuple(features.shape)}, "
          f"finite={int(finite.sum())}/{len(finite)}")
    print(f"  Morpho summary range: [{features.min().item():.4f}, "
          f"{features.max().item():.4f}]")
    return features


def _build_encoded_token_positions(dataset, encoded_node_mask: torch.Tensor,
                                   device: torch.device):
    """Return scorer token positions aligned to encoded hidden states, if present."""
    M, K = encoded_node_mask.shape
    if dataset.is_varlen:
        nonempty = [f for f in dataset._varlen_node_features if f.numel() > 0]
        if not nonempty or nonempty[0].shape[-1] < 18:
            return None
        positions = torch.zeros(M, K, 3, device=device, dtype=torch.float32)
        for i, feats_i in enumerate(dataset._varlen_node_features):
            if feats_i.numel() == 0:
                continue
            L = min(int(feats_i.shape[0]), K)
            positions[i, :L] = feats_i[:L, 15:18].to(device=device, dtype=torch.float32)
        return positions

    if dataset.node_features.shape[-1] < 18:
        return None
    L = min(int(dataset.node_features.shape[1]), K)
    positions = torch.zeros(M, K, 3, device=device, dtype=torch.float32)
    positions[:, :L] = dataset.node_features[:, :L, 15:18].to(
        device=device, dtype=torch.float32)
    return positions


def compute_baselines(conn_target, coordinates, device, hard_neg_mask=None):
    """Compute baseline scores for comparison.

    Returns:
        dict with keys ``random``, ``soma_proximity`` (and any future
        baselines). Each is itself a dict ``{auroc, ap, hard_neg_auroc,
        hard_neg_ap}``. Backward-compat: a top-level ``soma_proximity``
        / ``random`` key holding just the AUROC is also included so
        downstream prints don't break.

    Args:
        hard_neg_mask: (n_neg,) bool from
            ``conn_target.get_hard_neg_mask(...)``. When provided, also
            reports Hard Neg AUROC / AP for each baseline.
    """
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
    coords = torch.tensor(coordinates, dtype=torch.float32, device=device)

    # Soma proximity: -distance as score. Note: under Hard Neg this
    # collapses by construction (negatives are sampled from soma-KNN),
    # so we expect AUROC ~ 0.5 on the hard subset — that's the point.
    pos_dist = torch.norm(coords[pos_src] - coords[pos_tgt], dim=-1)
    neg_dist = torch.norm(coords[neg_src] - coords[neg_tgt], dim=-1)
    pos_scores = (-pos_dist).cpu().numpy()
    neg_scores = (-neg_dist).cpu().numpy()
    labels = np.concatenate([np.ones(len(pos_src)), np.zeros(len(neg_src))])
    scores = np.concatenate([pos_scores, neg_scores])
    prox_auroc = roc_auc_score(labels, scores)
    prox_ap = average_precision_score(labels, scores)

    sp = {"auroc": float(prox_auroc), "ap": float(prox_ap)}
    if hard_neg_mask is not None:
        hn = neg_scores[hard_neg_mask]
        hn_scores = np.concatenate([pos_scores, hn])
        hn_labels = np.concatenate(
            [np.ones(len(pos_scores)), np.zeros(len(hn))])
        if len(np.unique(hn_labels)) >= 2:
            sp["hard_neg_auroc"] = float(roc_auc_score(hn_labels, hn_scores))
            sp["hard_neg_ap"] = float(
                average_precision_score(hn_labels, hn_scores))

    return {
        "random": 0.50,
        "soma_proximity": float(prox_auroc),  # legacy scalar (logging)
        "soma_proximity_full": sp,            # new structured entry
    }


def _hard_neg_metrics(result, hard_neg_mask, n_pos):
    """Compute Hard Neg metrics for a full-pair method result.

    Expects ``result['scores']`` = concat([pos_scores, neg_scores]) and
    ``result['labels']`` = [1...0...]. If NaN drops broke the alignment
    (so ``len(scores) != n_pos + len(hard_neg_mask)``), returns an empty
    dict rather than comparing misaligned pairs.
    """
    if "scores" not in result or "labels" not in result:
        return {}
    scores = np.asarray(result["scores"])
    expected_len = int(n_pos + len(hard_neg_mask))
    if len(scores) != expected_len:
        return {}
    pos_scores = scores[:n_pos]
    neg_scores = scores[n_pos:]
    hn = neg_scores[hard_neg_mask]
    hn_scores = np.concatenate([pos_scores, hn])
    hn_labels = np.concatenate([np.ones(n_pos), np.zeros(len(hn))])
    metrics = {
        "hard_neg_n_pos": int(n_pos),
        "hard_neg_n_neg": int(len(hn)),
    }
    if len(np.unique(hn_labels)) < 2:
        metrics["hard_neg_auroc"] = float("nan")
        metrics["hard_neg_ap"] = float("nan")
    else:
        metrics["hard_neg_auroc"] = float(roc_auc_score(hn_labels, hn_scores))
        metrics["hard_neg_ap"] = float(
            average_precision_score(hn_labels, hn_scores))
    return metrics


def _add_hard_neg_to_result(result, hard_neg_mask, n_pos):
    """Augment a full-pair method result with Hard Neg metrics."""
    result.update(_hard_neg_metrics(result, hard_neg_mask, n_pos))
    return result


def _diagnose_nan(name: str, scores: np.ndarray, conn_repr=None,
                  src_idx=None, tgt_idx=None) -> np.ndarray:
    """If scores contain NaN, log diagnostics and return a finite-only mask.

    Cross-species transfer can hit NaN if the encoder produces non-finite
    activations on neurons whose morphology is far outside the training
    distribution. Rather than crash, log how many pairs are affected,
    optionally identify the problem neurons, and let the caller subset to
    finite scores.
    """
    finite = np.isfinite(scores)
    n_nan = int((~finite).sum())
    if n_nan == 0:
        return finite

    print(f"  [{name}] WARNING: {n_nan}/{len(scores)} pair scores are NaN "
          f"({100 * n_nan / len(scores):.2f}%); these will be dropped.")

    # If we have conn_repr + indices, identify the problem neurons.
    if conn_repr is not None:
        repr_finite = torch.isfinite(conn_repr).all(
            dim=tuple(range(1, conn_repr.dim())))
        bad_neurons = (~repr_finite).nonzero(as_tuple=True)[0].tolist()
        if bad_neurons:
            print(f"  [{name}] {len(bad_neurons)} neurons produce non-finite "
                  f"conn_repr (indices: {bad_neurons[:10]}{'...' if len(bad_neurons) > 10 else ''})")

    return finite


def _filter_pairs_to_valid(pos_src, pos_tgt, neg_src, neg_tgt, valid_mask):
    """Drop pairs where either endpoint refers to a neuron without an SWC.

    Returns the filtered tensors plus a count summary string for logging.
    valid_mask is a (M,) bool tensor on cpu.
    """
    if valid_mask is None:
        return pos_src, pos_tgt, neg_src, neg_tgt, ""
    vm = valid_mask.cpu()
    pos_keep = vm[pos_src.cpu()] & vm[pos_tgt.cpu()]
    neg_keep = vm[neg_src.cpu()] & vm[neg_tgt.cpu()]
    n_pos_drop = int((~pos_keep).sum())
    n_neg_drop = int((~neg_keep).sum())
    if n_pos_drop == 0 and n_neg_drop == 0:
        return pos_src, pos_tgt, neg_src, neg_tgt, ""
    summary = (f"  filtered to valid SWCs: "
               f"pos {len(pos_src) - n_pos_drop}/{len(pos_src)}, "
               f"neg {len(neg_src) - n_neg_drop}/{len(neg_src)}")
    return (pos_src[pos_keep.to(pos_src.device)],
            pos_tgt[pos_keep.to(pos_src.device)],
            neg_src[neg_keep.to(neg_src.device)],
            neg_tgt[neg_keep.to(neg_src.device)],
            summary)


def evaluate_hybrid_scorer(model, conn_repr, hidden_states, node_mask,
                           conn_target, device, valid_mask=None,
                           node_positions=None, disable_proximity: bool = False):
    """Evaluate the headline hybrid scorer (pooled + cross-attention) zero-shot.

    The HybridCrossScorer interpolates pooled-bilinear and cross-attention
    scores via a learned alpha. This is the actual architecture trained on
    Drosophila and reported in the paper's main tables — distinct from
    evaluate_connectivity (pooled only).

    Preserves the checkpoint's proximity-aware token sampling when token
    positions are available. Use ``disable_proximity=True`` for the legacy
    pure-uniform ablation.
    """
    if getattr(model, "hybrid_cross", None) is None:
        return None

    cross_scorer = model.hybrid_cross.cross_scorer
    saved_proximity = cross_scorer.use_proximity_sampling
    saved_positions = getattr(cross_scorer, "_node_positions", None)
    if disable_proximity:
        cross_scorer.use_proximity_sampling = False
        cross_scorer._node_positions = None
        print("  Proximity-aware scorer eval: disabled by flag")
    else:
        if node_positions is not None:
            cross_scorer._node_positions = node_positions.to(device)
        elif saved_proximity:
            print("  WARNING: checkpoint requests proximity scoring but "
                  "token positions are unavailable; falling back to uniform selection")
        has_positions = node_positions is not None
        print("  Token-position scorer eval: "
              f"proximity={'on' if cross_scorer.use_proximity_sampling and has_positions else 'off'}")

    try:
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
        pos_src = pos_src.to(device)
        pos_tgt = pos_tgt.to(device)
        neg_src = neg_src.to(device)
        neg_tgt = neg_tgt.to(device)
        pos_src, pos_tgt, neg_src, neg_tgt, msg = _filter_pairs_to_valid(
            pos_src, pos_tgt, neg_src, neg_tgt, valid_mask)
        if msg:
            print(msg)

        with torch.no_grad():
            result = model.hybrid_cross.evaluate(
                conn_repr, hidden_states, node_mask,
                pos_src, pos_tgt, neg_src, neg_tgt,
            )
    finally:
        cross_scorer.use_proximity_sampling = saved_proximity
        cross_scorer._node_positions = saved_positions

    # The model's evaluate() returns AUROC/AP via _compute_eval_metrics; if it
    # ever produces NaN due to encoder pathology, surface that here.
    auroc = result.get("auroc", float("nan"))
    ap = result.get("avg_precision", result.get("ap", float("nan")))
    if not (np.isfinite(auroc) and np.isfinite(ap)):
        print(f"  [evaluate_hybrid_scorer] WARNING: non-finite metric "
              f"(AUROC={auroc}, AP={ap})")
    print(f"  alpha (sigmoid mixing weight): {result.get('alpha', float('nan')):.4f}")
    return {
        "auroc": auroc,
        "avg_precision": ap,
        "alpha": result.get("alpha", float("nan")),
    }


def evaluate_connectivity(model, conn_repr, conn_target, device, valid_mask=None):
    """Evaluate connectivity prediction using the pooled bilinear scorer.

    Returns:
        dict with AUROC, AP, and per-pair scores.
    """
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
    pos_src = pos_src.to(device)
    pos_tgt = pos_tgt.to(device)
    neg_src = neg_src.to(device)
    neg_tgt = neg_tgt.to(device)
    pos_src, pos_tgt, neg_src, neg_tgt, msg = _filter_pairs_to_valid(
        pos_src, pos_tgt, neg_src, neg_tgt, valid_mask)
    if msg:
        print(msg)

    with torch.no_grad():
        src_emb, tgt_emb = model.conn_scorer(conn_repr)
        pos_scores = model.conn_scorer.score(src_emb[pos_src], tgt_emb[pos_tgt])
        neg_scores = model.conn_scorer.score(src_emb[neg_src], tgt_emb[neg_tgt])

    scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
    labels = np.concatenate([np.ones(len(pos_src)), np.zeros(len(neg_src))])

    finite = _diagnose_nan("evaluate_connectivity", scores, conn_repr=conn_repr,
                           src_idx=torch.cat([pos_src, neg_src]).cpu(),
                           tgt_idx=torch.cat([pos_tgt, neg_tgt]).cpu())
    if not finite.all():
        scores = scores[finite]
        labels = labels[finite]
        if len(np.unique(labels)) < 2:
            print(f"  [evaluate_connectivity] ERROR: only one class left "
                  f"after NaN drop; returning AUROC=NaN.")
            return {"auroc": float("nan"), "avg_precision": float("nan"),
                    "scores": scores, "labels": labels}

    auroc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)

    return {"auroc": auroc, "avg_precision": ap, "scores": scores, "labels": labels}


def evaluate_cosine(embeddings, conn_target, device, valid_mask=None):
    """Evaluate using raw cosine similarity (bypassing the scorer).

    This tests whether the encoder learned transferable representations
    independent of the scorer's bilinear weights.
    """
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
    pos_src = pos_src.to(device)
    pos_tgt = pos_tgt.to(device)
    neg_src = neg_src.to(device)
    neg_tgt = neg_tgt.to(device)
    pos_src, pos_tgt, neg_src, neg_tgt, msg = _filter_pairs_to_valid(
        pos_src, pos_tgt, neg_src, neg_tgt, valid_mask)
    if msg:
        print(msg)

    with torch.no_grad():
        normed = F.normalize(embeddings, dim=-1)
        pos_scores = (normed[pos_src] * normed[pos_tgt]).sum(dim=-1)
        neg_scores = (normed[neg_src] * normed[neg_tgt]).sum(dim=-1)

    scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
    labels = np.concatenate([np.ones(len(pos_src)), np.zeros(len(neg_src))])

    finite = _diagnose_nan("evaluate_cosine", scores, conn_repr=embeddings)
    if not finite.all():
        scores = scores[finite]
        labels = labels[finite]
        if len(np.unique(labels)) < 2:
            return {"auroc": float("nan"), "avg_precision": float("nan"),
                    "scores": scores, "labels": labels}

    auroc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)

    return {"auroc": auroc, "avg_precision": ap, "scores": scores, "labels": labels}


def precision_at_k(scores, labels, k_values):
    """Compute Precision@K for various K values."""
    ranked_idx = np.argsort(-scores)
    results = {}
    for k in k_values:
        top_k = ranked_idx[:k]
        results[f"P@{k}"] = labels[top_k].mean()
    return results


def parse_float_list(value: str) -> tuple:
    """Parse comma-separated floats."""
    items = []
    for part in value.split(","):
        part = part.strip()
        if part:
            items.append(float(part))
    return tuple(items)


def parse_int_list(value: str) -> tuple:
    """Parse comma-separated integers."""
    items = []
    for part in value.split(","):
        part = part.strip()
        if part:
            items.append(int(part))
    return tuple(items)


def sha256_file(path: str) -> str:
    """Return a stable checkpoint fingerprint for experiment provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable_metrics(metrics: dict, drop_arrays: bool = True) -> dict:
    """Return a JSON-safe shallow copy of a metrics dict."""
    if not metrics:
        return {}
    out = {}
    for k, v in metrics.items():
        if drop_arrays and k in ("scores", "labels", "test_scores", "test_labels"):
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer, np.floating)):
            out[k] = float(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [
                float(x) if isinstance(x, (np.integer, np.floating)) else x
                for x in v
            ]
        else:
            out[k] = v
    return out


def embedding_neighbor_retrieval(
    embeddings: torch.Tensor,
    conn_target,
    k_values: tuple = (1, 5, 10, 20),
) -> dict:
    """Connectivity enrichment among nearest neighbors in embedding space.

    For each neuron, rank all other neurons by cosine similarity and ask what
    fraction of top-k neighbors are true outgoing partners.
    """
    emb = F.normalize(embeddings.float(), dim=-1).cpu()
    sim = emb @ emb.T
    sim.fill_diagonal_(-1e9)

    pos_src, pos_tgt, _, _ = conn_target.get_all_pairs()
    M = emb.shape[0]
    adj = torch.zeros(M, M, dtype=torch.bool)
    adj[pos_src.long(), pos_tgt.long()] = True
    has_outgoing = adj.any(dim=1)
    valid_rows = has_outgoing.nonzero(as_tuple=True)[0]
    if len(valid_rows) == 0:
        return {}

    max_k = min(max(k_values), M - 1)
    nn_idx = sim.topk(k=max_k, dim=1).indices

    results = {"nn_eval_n_neurons": int(len(valid_rows))}
    for k in k_values:
        k_eff = min(int(k), max_k)
        nbr = nn_idx[valid_rows, :k_eff]
        hits = adj[valid_rows.unsqueeze(1), nbr]
        precision = hits.float().mean(dim=1)
        recall = hits.float().sum(dim=1) / adj[valid_rows].sum(dim=1).clamp(min=1)
        results[f"nn_out_precision@{k_eff}"] = float(precision.mean().item())
        results[f"nn_out_recall@{k_eff}"] = float(recall.mean().item())
    return results


def generate_figures(scorer_results, cosine_results, baselines,
                     conn_target, coordinates, save_dir,
                     probe_results=None, raw_probe_results=None,
                     probe_curve=None, raw_probe_curve=None):
    """Generate evaluation figures with both zero-shot and probe results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    import os

    scores = scorer_results["scores"]
    labels = scorer_results["labels"]
    n_pos = int(labels.sum())
    baseline_pr = n_pos / len(labels)

    has_probe = (probe_results is not None
                 and "test_scores" in probe_results
                 and len(probe_results["test_scores"]) > 0)
    has_raw_probe = (raw_probe_results is not None
                     and "test_scores" in raw_probe_results
                     and len(raw_probe_results["test_scores"]) > 0)

    # --- Figure 1: Probe Score Distribution ---
    if has_probe:
        p_scores = probe_results["test_scores"]
        p_labels = probe_results["test_labels"]
        p_n_pos = int(p_labels.sum())
        p_pos = p_scores[p_labels == 1]
        p_neg = p_scores[p_labels == 0]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(p_pos, bins=50, alpha=0.6, color="#2ca02c",
                label="Connected", density=True)
        ax.hist(p_neg, bins=50, alpha=0.6, color="#d62728",
                label="Not connected", density=True)
        ax.axvline(np.median(p_pos), color="#2ca02c", linestyle="--", lw=1.5,
                   label=f"Pos median={np.median(p_pos):.3f}")
        ax.axvline(np.median(p_neg), color="#d62728", linestyle="--", lw=1.5,
                   label=f"Neg median={np.median(p_neg):.3f}")
        ax.set_xlabel("Probe Score (logit)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title("C. elegans — Frozen Probe Score Distribution (test set)",
                      fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "probe_score_distribution.png"), dpi=150)
        plt.close(fig)

    # --- Figure 2: ROC Curve (all methods) ---
    fig, ax = plt.subplots(figsize=(7, 7))

    # Frozen encoder probe (bold, primary).
    if has_probe:
        p_fpr, p_tpr, _ = roc_curve(probe_results["test_labels"],
                                      probe_results["test_scores"])
        ax.plot(p_fpr, p_tpr, color="#d62728", lw=2.5,
                label=f"Encoder probe (AUC={probe_results['test_auroc']:.3f})")

    # Raw feature probe (shows encoder contribution).
    if has_raw_probe:
        r_fpr, r_tpr, _ = roc_curve(raw_probe_results["test_labels"],
                                      raw_probe_results["test_scores"])
        ax.plot(r_fpr, r_tpr, color="#ff7f0e", lw=1.8, linestyle="-.",
                label=f"Raw feature probe (AUC={raw_probe_results['test_auroc']:.3f})")

    # Cosine similarity.
    if "scores" in cosine_results:
        cos_fpr, cos_tpr, _ = roc_curve(cosine_results["labels"],
                                         cosine_results["scores"])
        ax.plot(cos_fpr, cos_tpr, color="#9467bd", lw=1.5, linestyle="--",
                label=f"Cosine similarity (AUC={cosine_results['auroc']:.3f})")

    # Trained scorer (Drosophila weights).
    fpr, tpr, _ = roc_curve(labels, scores)
    ax.plot(fpr, tpr, color="#1f77b4", lw=1.5, alpha=0.5,
            label=f"Drosophila scorer (AUC={scorer_results['auroc']:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1.0, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("C. elegans Cross-Species — ROC Curve", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)

    # --- Figure 3: Precision-Recall Curve (all methods) ---
    fig, ax = plt.subplots(figsize=(7, 5))

    if has_probe:
        p_prec, p_rec, _ = precision_recall_curve(probe_results["test_labels"],
                                                    probe_results["test_scores"])
        ax.plot(p_rec, p_prec, color="#d62728", lw=2.5,
                label=f"Encoder probe (AP={probe_results['test_ap']:.3f})")

    if has_raw_probe:
        r_prec, r_rec, _ = precision_recall_curve(raw_probe_results["test_labels"],
                                                    raw_probe_results["test_scores"])
        ax.plot(r_rec, r_prec, color="#ff7f0e", lw=1.8, linestyle="-.",
                label=f"Raw feature probe (AP={raw_probe_results['test_ap']:.3f})")

    if "scores" in cosine_results:
        cos_prec, cos_rec, _ = precision_recall_curve(cosine_results["labels"],
                                                        cosine_results["scores"])
        ax.plot(cos_rec, cos_prec, color="#9467bd", lw=1.5, linestyle="--",
                label=f"Cosine similarity (AP={cosine_results['avg_precision']:.3f})")

    precision, recall, _ = precision_recall_curve(labels, scores)
    ax.plot(recall, precision, color="#1f77b4", lw=1.5, alpha=0.5,
            label=f"Drosophila scorer (AP={scorer_results['avg_precision']:.3f})")

    ax.axhline(baseline_pr, color="gray", linestyle=":", lw=1.0,
               label=f"Random ({baseline_pr:.3f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("C. elegans Cross-Species — Precision-Recall Curve", fontsize=13)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "precision_recall.png"), dpi=150)
    plt.close(fig)

    # --- Figure 4: Summary Bar Chart ---
    # For probe rows we report per-fold MEAN with SE bars (matches the
    # paper table). Other methods are deterministic so SE is 0.
    methods = ["Random", "Soma\nProximity", "Cosine\nSimilarity"]
    aurocs = [
        baselines["random"],
        baselines["soma_proximity"],
        cosine_results["auroc"],
    ]
    ses = [0.0, 0.0, 0.0]
    colors = ["#999999", "#aaaaaa", "#9467bd"]
    if has_raw_probe:
        methods.append("Raw Feature\nProbe")
        aurocs.append(raw_probe_results.get("test_auroc_mean",
                                              raw_probe_results.get("test_auroc")))
        ses.append(raw_probe_results.get("test_auroc_se", 0.0))
        colors.append("#ff7f0e")
    if has_probe:
        methods.append("Encoder\nProbe")
        aurocs.append(probe_results.get("test_auroc_mean",
                                          probe_results.get("test_auroc")))
        ses.append(probe_results.get("test_auroc_se", 0.0))
        colors.append("#d62728")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(methods, aurocs, yerr=ses, color=colors, alpha=0.85,
                  edgecolor="white", lw=1.2,
                  capsize=4, error_kw=dict(ecolor="#333333", lw=1.0))
    ax.axhline(0.5, color="gray", linestyle="--", lw=0.8, alpha=0.5)
    for i, (bar, val, se) in enumerate(zip(bars, aurocs, ses)):
        is_best = has_probe and i == len(bars) - 1
        # Place the label above the error-bar tip for probe rows.
        y = bar.get_height() + (se if se > 0 else 0) + 0.01
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f"{val:.3f}", ha="center", va="bottom",
                fontsize=11 if is_best else 10,
                fontweight="bold")
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("C. elegans Cross-Species Connectivity Prediction", fontsize=13)
    ax.set_ylim(0, max(a + s for a, s in zip(aurocs, ses)) + 0.1)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "summary_comparison.png"), dpi=150)
    plt.close(fig)

    # --- Figure 5: Few-shot transfer curve ---
    has_curve = probe_curve is not None and probe_curve.get("curve")
    has_raw_curve = raw_probe_curve is not None and raw_probe_curve.get("curve")
    if has_curve or has_raw_curve:
        fig, ax = plt.subplots(figsize=(8, 5))

        def _curve_xy(rows):
            """Pull (n_train_pairs, mean test AUROC, SE) from K-fold rows.
            Falls back to legacy single-fold keys if mean/se aren't present.
            """
            xs, ys, ses = [], [], []
            for row in rows:
                n = row.get("n_train_pairs_mean", row.get("n_train_pairs"))
                y = row.get("test_auroc_mean", row.get("test_auroc"))
                se = row.get("test_auroc_se", 0.0)
                if n is None or y is None:
                    continue
                xs.append(float(n)); ys.append(float(y)); ses.append(float(se))
            return xs, ys, ses

        if has_raw_curve:
            xs, ys, ses = _curve_xy(raw_probe_curve["curve"])
            ax.errorbar(xs, ys, yerr=ses, marker="o", color="#ff7f0e",
                        lw=1.8, capsize=3, label="Raw feature probe")

        if has_curve:
            xs, ys, ses = _curve_xy(probe_curve["curve"])
            ax.errorbar(xs, ys, yerr=ses, marker="o", color="#d62728",
                        lw=2.2, capsize=3, label="Encoder probe")

        ax.axhline(baselines["soma_proximity"], color="#888888", linestyle="--",
                   lw=1.0, label=f"Soma proximity ({baselines['soma_proximity']:.3f})")
        ax.axhline(cosine_results["auroc"], color="#9467bd", linestyle=":",
                   lw=1.0, label=f"Cosine ({cosine_results['auroc']:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel("Probe training pairs (log scale)", fontsize=11)
        ax.set_ylabel("Test AUROC", fontsize=11)
        ax.set_title("C. elegans Few-Shot Transfer Curve", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, "transfer_curve.png"), dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="C. elegans zero-shot eval")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", default="configs/celegans_eval_config.py",
                        help="Config file (architecture must match checkpoint)")
    parser.add_argument("--data-dir", default=str(CELEGANS_DATA_DIR),
                        help="C. elegans data directory (output of ingest.py)")
    parser.add_argument("--device", default="auto",
                        help="Device: cpu, cuda, mps, or auto")
    parser.add_argument("--output-dir", default=None,
                        help="Output dir for figures (default: DATA_DIR/eval_figures)")
    parser.add_argument("--probe-epochs", type=int, default=150,
                        help="Epochs for frozen-probe training")
    parser.add_argument("--n-folds", type=int, default=5,
                        help="K-fold neuron-disjoint cross-validation folds")
    parser.add_argument("--probe-seed", type=int, default=42,
                        help="Neuron-partition and deterministic probe-training seed")
    parser.add_argument("--probe-hidden-dim", type=int, default=64,
                        help="Shared hidden width for raw, random-init, and encoder probes")
    parser.add_argument("--probe-proj-dim", type=int, default=32,
                        help="Shared projection width for all representation probes")
    parser.add_argument(
        "--transfer-fracs",
        default="0.01,0.05,0.1,0.25,0.5,1.0",
        help="Comma-separated fractions of probe-train pairs for few-shot transfer curve",
    )
    parser.add_argument(
        "--hard-neg-ks",
        default="1,2,4,8,16",
        help="Soma-KNN values for zero-shot Hard Neg sensitivity",
    )
    parser.add_argument(
        "--include-random-init-control",
        action="store_true",
        help="Probe embeddings from an untrained copy of the checkpoint architecture",
    )
    parser.add_argument("--random-init-seed", type=int, default=0,
                        help="Initialization seed for the untrained-encoder control")
    parser.add_argument(
        "--eval-mode",
        choices=("faithful", "pure-token"),
        default="faithful",
        help=("faithful preserves checkpoint-supported SWC-derived conditioning "
              "(currently morpho_summary); pure-token disables all conditioning"),
    )
    parser.add_argument(
        "--disable-proximity-eval",
        action="store_true",
        help="Force uniform cross-attention token selection for the hybrid scorer ablation",
    )
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    swc_dir = data_dir / "swc"
    coord_path = data_dir / "coordinates.csv"
    names_path = data_dir / "neuron_names.csv"

    # 1. Load config and checkpoint
    print("\n=== Loading checkpoint ===")
    cfg = build_config(args.config)
    model, cfg = load_checkpoint(args.checkpoint, cfg, device, eval_mode=args.eval_mode)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    # 2. Load neuron names (in ID order — must match connectivity target)
    neuron_ids = []
    with open(names_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            neuron_ids.append(row["name"])
    n_neurons = len(neuron_ids)
    print(f"\n=== C. elegans data ===")
    print(f"  Neurons: {n_neurons}")

    # 3. Build morphology sequences (match checkpoint's token type).
    print("\n=== Building morphology sequences ===")
    # Parallelize per-cell SWC parsing / FPS / segment decomposition.
    # Default to half the available CPUs (capped at 8) since per-worker
    # memory is non-trivial.
    n_seq_workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    varlen_data = None
    if cfg.use_branch_tokens and cfg.variable_length_branches:
        print(f"  Using variable-length branch tokens "
              f"(max={cfg.max_branch_segments}, F={cfg.branch_feat_dim}, "
              f"H={cfg.hierarchical_summary_tokens}, order={cfg.traversal_order}, "
              f"n_workers={n_seq_workers})")
        varlen_data = build_branch_sequences_varlen(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            max_segments=cfg.max_branch_segments,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_seq_workers,
            traversal_order=cfg.traversal_order,
            hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
        )
        seq_data = {
            "node_features": torch.zeros(n_neurons, 0, cfg.branch_feat_dim),
            "node_mask": torch.zeros(n_neurons, 0, dtype=torch.bool),
            "cable_lengths": varlen_data["cable_lengths"],
        }
    elif cfg.use_branch_tokens:
        print(f"  Using fixed branch tokens (K={cfg.k_branches}, F={cfg.branch_feat_dim}, "
              f"order={cfg.traversal_order}, n_workers={n_seq_workers})")
        seq_data = build_branch_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_branches=cfg.k_branches,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_seq_workers,
            traversal_order=cfg.traversal_order,
        )
    else:
        print(f"  Using node tokens (K={cfg.k_nodes}, F={cfg.node_feat_dim}, "
              f"n_workers={n_seq_workers})")
        seq_data = build_growth_ordered_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_nodes=cfg.k_nodes,
            node_feat_dim=cfg.node_feat_dim,
            n_workers=n_seq_workers,
        )

    # Check for valid sequences
    if varlen_data is not None:
        valid_mask = varlen_data["seq_lengths"] > 0
    else:
        valid_mask = seq_data["node_mask"].any(dim=1)  # (M,)
    n_valid = valid_mask.sum().item()
    print(f"  Valid SWC: {n_valid}/{n_neurons}")

    # Check for NaN
    if varlen_data is not None:
        has_nan = any(torch.isnan(f).any().item()
                      for f in varlen_data["node_features_list"] if f.numel() > 0)
    else:
        has_nan = torch.isnan(seq_data["node_features"]).any().item()
    print(f"  NaN in features: {has_nan}")

    # Feature range check
    if varlen_data is not None:
        nonempty_feats = [f for f in varlen_data["node_features_list"] if f.numel() > 0]
        if nonempty_feats:
            feat_min = min(float(f.min().item()) for f in nonempty_feats)
            feat_max = max(float(f.max().item()) for f in nonempty_feats)
        else:
            feat_min = feat_max = 0.0
    else:
        feats = seq_data["node_features"]
        feat_min = float(feats.min().item())
        feat_max = float(feats.max().item())
    print(f"  Feature range: [{feat_min:.4f}, {feat_max:.4f}]")

    morpho_features = None
    if cfg.include_morpho_summary:
        print("\n=== Building morphology summary conditioning ===")
        morpho_features = _load_celegans_morpho_summary(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            n_workers=n_seq_workers,
        )

    # 4. Build dataset with available C. elegans conditioning.
    print("\n=== Building dataset ===")
    dataset = MorphologyDataset(
        node_features=seq_data["node_features"],
        node_mask=seq_data["node_mask"],
        cable_lengths=seq_data["cable_lengths"],
        neuroblast_ids=torch.zeros(n_neurons, dtype=torch.long),
        nt_probs=torch.zeros(n_neurons, 6),
        soma_positions=torch.zeros(n_neurons, 3),
        path_depths=seq_data.get("path_depths"),
        path_child_indices=seq_data.get("path_child_indices"),
        parent_token_idx=seq_data.get("parent_token_idx"),
        morpho_features=morpho_features,
    )
    if varlen_data is not None:
        # Preserve neuron_names.csv order; connectivity targets are keyed by
        # these integer IDs, so length sorting would misalign scores and labels.
        dataset.setup_varlen(varlen_data, sort_by_length=False)
    dataset.to_device(device)

    # 5. Encode all neurons
    print("\n=== Encoding ===")
    embeddings, conn_repr, hidden_states, encoded_node_mask = encode_all(
        model, dataset, device, cfg)
    print(f"  Probe embedding shape: {embeddings.shape}")
    print(f"  Connectivity repr shape: {tuple(conn_repr.shape)}")
    has_nan = torch.isnan(embeddings).any().item()
    print(f"  NaN in probe embeddings: {has_nan}")
    print(f"  Probe embedding norm (mean): {embeddings.norm(dim=-1).mean().item():.4f}")
    encoded_token_positions = _build_encoded_token_positions(
        dataset, encoded_node_mask, device)
    if encoded_token_positions is not None:
        print(f"  Scorer token positions shape: {tuple(encoded_token_positions.shape)}")
    else:
        print("  Scorer token positions: unavailable")

    # 6. Load connectivity target
    print("\n=== Connectivity evaluation ===")
    conn_target = CelegansConnectivityTarget(data_dir=str(data_dir))

    # 7. Evaluate with trained scorer(s)
    scorer_results = None

    # Pooled bilinear scorer
    if model.conn_scorer is not None:
        print("\n--- Pooled Scorer (Bilinear) ---")
        pooled_results = evaluate_connectivity(
            model, conn_repr, conn_target, device, valid_mask=valid_mask)
        print(f"  AUROC:             {pooled_results['auroc']:.4f}")
        print(f"  Avg Precision:     {pooled_results['avg_precision']:.4f}")

        k_values = [50, 100, 200, 500, 1000]
        pk = precision_at_k(pooled_results["scores"], pooled_results["labels"], k_values)
        for name, val in pk.items():
            print(f"  {name}:          {val:.4f}")
        if scorer_results is None:
            scorer_results = pooled_results

    # Hybrid scorer (pooled + cross-attention) — the actual paper architecture.
    hybrid_results = None
    if getattr(model, "hybrid_cross", None) is not None:
        print("\n--- Hybrid Scorer (Pooled + Cross-Attention) ---")
        hybrid_results = evaluate_hybrid_scorer(
            model, conn_repr, hidden_states, encoded_node_mask,
            conn_target, device, valid_mask=valid_mask,
            node_positions=encoded_token_positions,
            disable_proximity=args.disable_proximity_eval)
        if hybrid_results is not None:
            print(f"  AUROC:             {hybrid_results['auroc']:.4f}")
            print(f"  Avg Precision:     {hybrid_results['avg_precision']:.4f}")

    if scorer_results is None:
        print("\n  WARNING: No scorer found in model")

    # 8. Cosine similarity baseline
    print("\n--- Cosine Similarity (no scorer) ---")
    cosine_results = evaluate_cosine(
        embeddings, conn_target, device, valid_mask=valid_mask)
    print(f"  AUROC:             {cosine_results['auroc']:.4f}")
    print(f"  Avg Precision:     {cosine_results['avg_precision']:.4f}")

    # 9. Baselines
    print("\n--- Baselines ---")
    coordinates = []
    with open(coord_path, "r") as f:
        reader = csv.DictReader(f)
        coord_by_name = {}
        for row in reader:
            coord_by_name[row["name"]] = [float(row["x"]), float(row["y"]), float(row["z"])]

    # Align coordinates to neuron_ids order
    for name in neuron_ids:
        if name in coord_by_name:
            coordinates.append(coord_by_name[name])
        else:
            coordinates.append([0.0, 0.0, 0.0])

    # Build deterministic soma-KNN Hard Neg masks. K=8 remains the primary
    # endpoint for continuity with the submitted analysis; the surrounding
    # values expose whether conclusions depend on this choice.
    hard_neg_ks = parse_int_list(args.hard_neg_ks)
    if not hard_neg_ks:
        raise ValueError("--hard-neg-ks must contain at least one integer")
    if any(k <= 0 for k in hard_neg_ks):
        raise ValueError("--hard-neg-ks values must be positive")
    hard_neg_masks = {
        int(k): conn_target.get_hard_neg_mask(coordinates, knn_k=int(k))
        for k in sorted(set(hard_neg_ks))
    }
    primary_hard_neg_k = 8 if 8 in hard_neg_masks else sorted(hard_neg_masks)[0]
    hard_neg_mask = hard_neg_masks[primary_hard_neg_k]
    n_pos_full = conn_target.n_pos
    print(f"  Primary Hard Neg K: {primary_hard_neg_k}")
    print(f"  Hard Neg pool: {int(hard_neg_mask.sum()):,} / "
          f"{len(hard_neg_mask):,} negatives "
          f"({hard_neg_mask.mean()*100:.1f}%) selected as soma-KNN hard.")

    baselines = compute_baselines(
        conn_target, coordinates, device, hard_neg_mask=hard_neg_mask)
    print(f"  Random:            {baselines['random']:.4f}")
    print(f"  Soma proximity:    {baselines['soma_proximity']:.4f}  "
          f"(Hard Neg: "
          f"{baselines['soma_proximity_full'].get('hard_neg_auroc', float('nan')):.4f})")

    # Post-hoc Hard Neg augmentation: apply to every method's result
    # dict that's already been computed by this point (cosine, hybrid /
    # node scorer if available). Probe results are augmented further
    # below where they're created.
    for r in (cosine_results, scorer_results, hybrid_results):
        if r is not None:
            _add_hard_neg_to_result(r, hard_neg_mask, n_pos_full)

    hard_neg_sensitivity = {}
    for k, mask in hard_neg_masks.items():
        k_baselines = compute_baselines(
            conn_target, coordinates, device, hard_neg_mask=mask)
        hard_neg_sensitivity[str(k)] = {
            "cosine": _hard_neg_metrics(cosine_results, mask, n_pos_full),
            "scorer": _hard_neg_metrics(scorer_results, mask, n_pos_full)
            if scorer_results is not None else {},
            "hybrid_scorer": _hard_neg_metrics(hybrid_results, mask, n_pos_full)
            if hybrid_results is not None else {},
            "soma_proximity": k_baselines["soma_proximity_full"],
        }

    # 10. Representation-level neighbor retrieval.
    print("\n--- Embedding Neighbor Retrieval ---")
    nn_metrics = embedding_neighbor_retrieval(embeddings.cpu(), conn_target)
    for key, val in nn_metrics.items():
        if key.startswith("nn_out_precision@") or key.startswith("nn_out_recall@"):
            print(f"  {key}: {val:.4f}")

    # 11. Raw feature probe (null baseline — bypasses encoder entirely)
    print("\n--- Raw Feature Probe (MLP on mean-pooled 18D tokens) ---")
    from eval.celegans.probe import train_probe, train_probe_transfer_curve
    if dataset.is_varlen:
        feat_dim = dataset._varlen_node_features[0].shape[-1]
        raw_pooled = torch.zeros(n_neurons, feat_dim)
        for i, feats_i in enumerate(dataset._varlen_node_features):
            if feats_i.numel() > 0:
                raw_pooled[i] = feats_i.float().mean(dim=0)
        valid_mask = dataset.seq_lengths > 0
    else:
        valid_mask = seq_data["node_mask"].any(dim=1)  # neurons with valid SWC
        node_feats = seq_data["node_features"]  # (M, K, F)
        node_mask = seq_data["node_mask"]       # (M, K)
        # Mean-pool raw features per neuron.
        mask_f = node_mask.unsqueeze(-1).float()  # (M, K, 1)
        raw_pooled = (node_feats * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
    print(f"  Raw feature dim: {raw_pooled.shape[1]}")

    random_init_embeddings = None
    if args.include_random_init_control:
        print("\n--- Random-Init Encoder Control ---")
        torch.manual_seed(int(args.random_init_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.random_init_seed))
        random_model = MorphologyTransformer(cfg).to(device)
        random_model.eval()
        random_init_embeddings, _, _, _ = encode_all(
            random_model, dataset, device, cfg)
        print(f"  Random-init embedding shape: {random_init_embeddings.shape}")
        del random_model

    raw_probe_results = train_probe(
        raw_pooled, conn_target, device,
        valid_mask=valid_mask,
        hidden_dim=args.probe_hidden_dim,
        proj_dim=args.probe_proj_dim,
        epochs=args.probe_epochs,
        n_folds=args.n_folds,
        seed=args.probe_seed,
    )
    transfer_fracs = parse_float_list(args.transfer_fracs)
    raw_probe_curve = train_probe_transfer_curve(
        raw_pooled, conn_target, device,
        valid_mask=valid_mask,
        hidden_dim=args.probe_hidden_dim,
        proj_dim=args.probe_proj_dim,
        epochs=args.probe_epochs,
        train_pair_fracs=transfer_fracs,
        n_folds=args.n_folds,
        seed=args.probe_seed,
        verbose=False,
    )
    _add_hard_neg_to_result(raw_probe_results, hard_neg_mask, n_pos_full)

    # 12. Frozen-encoder probe (K-fold neuron-disjoint).
    print("\n--- Frozen-Encoder Probe (K-fold neuron-disjoint) ---")
    probe_results = train_probe(
        embeddings.cpu(), conn_target, device,
        valid_mask=valid_mask,
        hidden_dim=args.probe_hidden_dim,
        proj_dim=args.probe_proj_dim,
        epochs=args.probe_epochs,
        n_folds=args.n_folds,
        seed=args.probe_seed,
    )
    _add_hard_neg_to_result(probe_results, hard_neg_mask, n_pos_full)
    probe_curve = train_probe_transfer_curve(
        embeddings.cpu(), conn_target, device,
        valid_mask=valid_mask,
        hidden_dim=args.probe_hidden_dim,
        proj_dim=args.probe_proj_dim,
        epochs=args.probe_epochs,
        train_pair_fracs=transfer_fracs,
        n_folds=args.n_folds,
        seed=args.probe_seed,
        verbose=False,
    )

    random_init_probe_results = None
    random_init_probe_curve = None
    if random_init_embeddings is not None:
        print("\n--- Random-Init Encoder Probe (K-fold neuron-disjoint) ---")
        random_init_probe_results = train_probe(
            random_init_embeddings.cpu(), conn_target, device,
            valid_mask=valid_mask,
            hidden_dim=args.probe_hidden_dim,
            proj_dim=args.probe_proj_dim,
            epochs=args.probe_epochs,
            n_folds=args.n_folds,
            seed=args.probe_seed,
        )
        random_init_probe_curve = train_probe_transfer_curve(
            random_init_embeddings.cpu(), conn_target, device,
            valid_mask=valid_mask,
            hidden_dim=args.probe_hidden_dim,
            proj_dim=args.probe_proj_dim,
            epochs=args.probe_epochs,
            train_pair_fracs=transfer_fracs,
            n_folds=args.n_folds,
            seed=args.probe_seed,
            verbose=False,
        )

    # 13. Summary
    print("\n" + "=" * 50)
    print("SUMMARY: C. elegans Zero-Shot Evaluation")
    print("=" * 50)
    print(f"  Neurons:           {n_neurons} ({int(valid_mask.sum())} with SWC)")
    print(f"  Positive pairs:    {conn_target.n_pos}")
    print(f"  Negative pairs:    {conn_target.n_neg}")
    print(f"  Eval mode:         {args.eval_mode}")
    print(f"  Morpho summary:    {'on' if cfg.include_morpho_summary else 'off'}")
    print(f"  ---")
    print(f"  Random baseline:   {baselines['random']:.4f}")
    print(f"  Soma proximity:    {baselines['soma_proximity']:.4f}")
    print(f"  Cosine similarity: {cosine_results['auroc']:.4f}")
    if scorer_results:
        print(f"  Drosophila scorer: {scorer_results['auroc']:.4f}")
    if raw_probe_results:
        print(f"  Raw feature probe (K-fold):      "
              f"{raw_probe_results.get('test_auroc_mean', float('nan')):.4f} "
              f"± {raw_probe_results.get('test_auroc_se', float('nan')):.4f}")
    if probe_results:
        print(f"  Frozen-encoder probe (K-fold):   "
              f"{probe_results.get('test_auroc_mean', float('nan')):.4f} "
              f"± {probe_results.get('test_auroc_se', float('nan')):.4f}")
    if random_init_probe_results:
        print(f"  Random-init probe (K-fold):      "
              f"{random_init_probe_results.get('test_auroc_mean', float('nan')):.4f} "
              f"± {random_init_probe_results.get('test_auroc_se', float('nan')):.4f}")
    if hybrid_results:
        print(f"  Hybrid scorer (zero-shot):       "
              f"{hybrid_results['auroc']:.4f}  "
              f"(alpha={hybrid_results.get('alpha', float('nan')):.3f})")
    if probe_curve and probe_curve.get("best"):
        best = probe_curve["best"]
        print(f"  Best few-shot AUROC: "
              f"{best.get('test_auroc_mean', float('nan')):.4f} "
              f"± {best.get('test_auroc_se', float('nan')):.4f} "
              f"at frac={best['train_pair_frac']:.3f}")
    print("=" * 50)

    # 14. Generate figures
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.data_dir) / "eval_figures"
    output_dir.mkdir(exist_ok=True)
    if scorer_results is not None:
        generate_figures(
            scorer_results, cosine_results, baselines,
            conn_target, coordinates, str(output_dir),
            probe_results=probe_results,
            raw_probe_results=raw_probe_results,
            probe_curve=probe_curve,
            raw_probe_curve=raw_probe_curve,
        )
        print(f"\nFigures saved to {output_dir}/")

    # Save embeddings for reuse.
    emb_path = output_dir / "embeddings.npz"
    np.savez(str(emb_path),
             embeddings=embeddings.cpu().numpy(),
             conn_repr=conn_repr.cpu().numpy(),
             neuron_ids=neuron_ids,
             valid_mask=valid_mask.numpy())
    print(f"Embeddings saved to {emb_path}")

    # Save machine-readable metrics for comparison across checkpoints.
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "eval_mode": args.eval_mode,
        "probe_seed": int(args.probe_seed),
        "random_init_seed": int(args.random_init_seed),
        "n_folds": int(args.n_folds),
        "probe_epochs": int(args.probe_epochs),
        "probe_hidden_dim": int(args.probe_hidden_dim),
        "probe_proj_dim": int(args.probe_proj_dim),
        "transfer_fracs": [float(v) for v in transfer_fracs],
        "primary_hard_neg_k": int(primary_hard_neg_k),
        "hard_neg_ks": [int(v) for v in sorted(hard_neg_masks)],
        "morpho_summary_conditioning": bool(cfg.include_morpho_summary),
        "disable_proximity_eval": bool(args.disable_proximity_eval),
        "token_positions_available": encoded_token_positions is not None,
        "baselines": baselines,
        "hard_neg_sensitivity": hard_neg_sensitivity,
        "cosine": _jsonable_metrics(cosine_results),
        "scorer": _jsonable_metrics(scorer_results),
        "hybrid_scorer": _jsonable_metrics(hybrid_results),
        "raw_probe": _jsonable_metrics(raw_probe_results),
        "encoder_probe": _jsonable_metrics(probe_results),
        "random_init_probe": _jsonable_metrics(random_init_probe_results),
        "neighbor_retrieval": nn_metrics,
        "raw_probe_curve": [
            {k: float(v) if isinstance(v, (int, float, np.floating)) else v
             for k, v in row.items() if k not in ("test_scores", "test_labels")}
            for row in raw_probe_curve.get("curve", [])
        ] if raw_probe_curve else [],
        "encoder_probe_curve": [
            {k: float(v) if isinstance(v, (int, float, np.floating)) else v
             for k, v in row.items() if k not in ("test_scores", "test_labels")}
            for row in probe_curve.get("curve", [])
        ] if probe_curve else [],
        "random_init_probe_curve": [
            {k: float(v) if isinstance(v, (int, float, np.floating)) else v
             for k, v in row.items() if k not in ("test_scores", "test_labels")}
            for row in random_init_probe_curve.get("curve", [])
        ] if random_init_probe_curve else [],
    }
    summary_path = output_dir / "celegans_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
