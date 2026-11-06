"""Zero-shot male-CNS connectivity evaluation.

Loads a Drosophila-trained Connectoformer checkpoint, encodes male-CNS
SWCs, and reports connectivity AUROC / AP / Hard-Neg / In-Type. Uses the
varlen branch-token cache produced by
`scripts/precompute_morpho_cache.py --dataset=malecns --task=9`.

This is a within-species cross-individual transfer: same Drosophila
biology, different fly, different reconstruction effort (Janelia
neuPrint vs Princeton CAVE). Complements the cross-region (within-fly)
and cross-species (C. elegans) tests in the paper.

Usage:
    python -m eval.malecns.evaluate \\
        --checkpoint /path/to/best.pt \\
        --data-dir data/malecns_data \\
        --output-dir results/malecns_zeroshot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from connectoformer.paths import MALECNS_DATA_DIR

# Reuse the celegans helpers — they're general-purpose, not species-specific.
from eval.celegans.evaluate import (
    build_config,
    load_checkpoint,
    encode_all,
    _build_encoded_token_positions,
    _build_varlen_batch,           # noqa: F401  (used inside encode_all)
    _collate_fn,                    # noqa: F401  (used inside encode_all)
    _filter_pairs_to_valid,
)

from connectoformer.data import (
    build_branch_sequences_varlen,
    MorphologyDataset,
)
from connectoformer.conn_target import FlyWireConnectivityTarget

from eval.malecns.connectivity_target import load_malecns_data


# ---------------------------------------------------------------------------
# Varlen subsetting (so we encode only the neurons that show up in pairs).
# ---------------------------------------------------------------------------
def _subset_varlen(varlen_data: dict, indices: list) -> dict:
    """Return a new varlen_data dict containing only the neurons at indices.

    All per-neuron lists are reindexed; (M,) tensors are sliced; scalar
    metadata (max_segments, branch_feat_dim, hierarchical_summary_tokens)
    is preserved as-is.
    """
    list_keys = (
        "node_features_list",
        "path_depths_list",
        "path_child_indices_list",
        "parent_token_idx_list",
        "token_type_list",
        "summary_anchor_segment_idx_list",
        "summary_level_list",
    )
    tensor_keys = ("seq_lengths", "cable_lengths")
    out = {}
    for k in list_keys:
        v = varlen_data.get(k)
        if v is None:
            continue
        out[k] = [v[i] for i in indices]
    idx_t = torch.tensor(indices, dtype=torch.long)
    for k in tensor_keys:
        v = varlen_data.get(k)
        if v is None:
            continue
        out[k] = v[idx_t]
    for k in ("max_segments", "branch_feat_dim", "hierarchical_summary_tokens"):
        if k in varlen_data:
            out[k] = varlen_data[k]
    return out


# ---------------------------------------------------------------------------
# Analytical baselines on the same pair set.
# ---------------------------------------------------------------------------
def compute_baselines(data, pairs_global, run_arbor_overlap=True):
    """Score the same (pos / hardneg / easyneg) pair set with two
    morphology-only baselines, so the male-CNS table mirrors the
    cross-species C. elegans table layout (Random / Soma proximity /
    Arbor overlap / Drosophila zero-shot).

    Args:
        data: malecns data bundle (has soma_positions, neuron_ids,
              swc_dir, cache_dir).
        pairs_global: dict with global-indexed (pos_src/pos_tgt,
              hardneg_src/hardneg_tgt, easyneg_src/easyneg_tgt) tensors,
              before subset reindexing.
        run_arbor_overlap: arbor overlap requires voxelizing every
              male-CNS SWC. First call writes a cache; subsequent calls
              are fast. Disable with ``--no-run-arbor-overlap`` to skip.

    Returns:
        dict[baseline_name → dict["pos_scores", "hardneg_scores",
        "easyneg_scores"]] with raw scores in numpy arrays. Compute
        AUROC / AP downstream so the metric construction matches
        ``compute_metrics``.
    """
    out = {}

    # 1. Soma proximity: -Euclidean distance.
    coords = (data.soma_positions
              if isinstance(data.soma_positions, torch.Tensor)
              else torch.as_tensor(data.soma_positions, dtype=torch.float32))

    def _dist(a, b):
        return torch.norm(coords[a].float() - coords[b].float(),
                          dim=-1).cpu().numpy()
    out["soma_proximity"] = {
        "pos_scores":     -_dist(pairs_global["pos_src"],
                                 pairs_global["pos_tgt"]),
        "hardneg_scores": -_dist(pairs_global["hardneg_src"],
                                 pairs_global["hardneg_tgt"]),
        "easyneg_scores": -_dist(pairs_global["easyneg_src"],
                                 pairs_global["easyneg_tgt"]),
    }

    # 2. Arbor overlap: voxelized SWC co-occupancy. Cached after first
    # build (the build itself takes O(M) and is the slow step).
    if run_arbor_overlap:
        from connectoformer.baselines import (
            load_or_build_arbor_overlap_csr, make_arbor_overlap_scorer)
        cache_path = os.path.join(data.cache_dir, "arbor_overlap_R128.pt")
        print(f"  Building / loading arbor overlap CSR -> {cache_path}")
        t0 = time.time()
        csr = load_or_build_arbor_overlap_csr(
            neuron_ids=data.neuron_ids,
            swc_dir=data.swc_dir,
            soma_positions_raw=data.soma_positions,
            grid_resolution=128,
            cache_path=cache_path,
        )
        scorer = make_arbor_overlap_scorer(csr)
        print(f"    arbor overlap CSR ready in {time.time()-t0:.1f}s")
        out["arbor_overlap"] = {
            "pos_scores":     np.asarray(scorer(
                pairs_global["pos_src"],
                pairs_global["pos_tgt"]), dtype=np.float32),
            "hardneg_scores": np.asarray(scorer(
                pairs_global["hardneg_src"],
                pairs_global["hardneg_tgt"]), dtype=np.float32),
            "easyneg_scores": np.asarray(scorer(
                pairs_global["easyneg_src"],
                pairs_global["easyneg_tgt"]), dtype=np.float32),
        }
    return out


# ---------------------------------------------------------------------------
# Pair sampling for the 165K-neuron scale.
# ---------------------------------------------------------------------------
def sample_pairs(target: FlyWireConnectivityTarget,
                 n_pos: int = 8192,
                 n_neg: int = 8192,
                 hard_neg_frac: float = 0.5,
                 seed: int = 42) -> dict:
    """Sample positive + (mixed easy/hard) negative pairs from the target.

    Returns a dict of {pos_src, pos_tgt, hardneg_src, hardneg_tgt,
                       easyneg_src, easyneg_tgt} long tensors.
    """
    rng = np.random.default_rng(seed)
    M = target.M

    # Positive pairs: sample n_pos from the target's directed edge set.
    pos_pairs = target.pos_pairs   # already directed if directed=True
    if len(pos_pairs) > n_pos:
        idx = rng.choice(len(pos_pairs), size=n_pos, replace=False)
        sampled = [pos_pairs[i] for i in idx]
    else:
        sampled = list(pos_pairs)
    pos_src = torch.tensor([p[0] for p in sampled], dtype=torch.long)
    pos_tgt = torch.tensor([p[1] for p in sampled], dtype=torch.long)

    # Soma-KNN hard negatives + easy random negatives.
    n_hard = int(round(n_neg * hard_neg_frac))
    n_easy = n_neg - n_hard
    if getattr(target, "directed", False):
        pos_set = set(target._pos_set_directed)
    else:
        pos_set = set(target._pos_set)

    # Hard negatives via soma-KNN (already built by FlyWireConnectivityTarget
    # when hard_negative_frac > 0).
    hardneg_pairs = []
    if target._knn_indices is not None and n_hard > 0:
        knn = target._knn_indices  # (M, k)
        max_attempts = n_hard * 50
        attempts = 0
        while len(hardneg_pairs) < n_hard and attempts < max_attempts:
            i = int(rng.integers(0, M))
            j_pool = knn[i]
            j = int(j_pool[rng.integers(0, len(j_pool))])
            if i != j and (i, j) not in pos_set:
                hardneg_pairs.append((i, j))
            attempts += 1
    if len(hardneg_pairs) < n_hard:
        print(f"  WARNING: only sampled {len(hardneg_pairs)}/{n_hard} hard "
              f"negatives — soma KNN exhausted")

    # Easy random negatives.
    easyneg_pairs = []
    max_attempts = n_easy * 50
    attempts = 0
    while len(easyneg_pairs) < n_easy and attempts < max_attempts:
        i = int(rng.integers(0, M))
        j = int(rng.integers(0, M))
        if i != j and (i, j) not in pos_set:
            easyneg_pairs.append((i, j))
        attempts += 1

    return {
        "pos_src": pos_src,
        "pos_tgt": pos_tgt,
        "hardneg_src": torch.tensor([p[0] for p in hardneg_pairs], dtype=torch.long),
        "hardneg_tgt": torch.tensor([p[1] for p in hardneg_pairs], dtype=torch.long),
        "easyneg_src": torch.tensor([p[0] for p in easyneg_pairs], dtype=torch.long),
        "easyneg_tgt": torch.tensor([p[1] for p in easyneg_pairs], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Hybrid scorer eval over sampled pairs.
# ---------------------------------------------------------------------------
def score_pairs(model, conn_repr, hidden_states, node_mask,
                src: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
    """Run the hybrid scorer on a list of (src, tgt) index pairs."""
    src = src.to(hidden_states.device)
    tgt = tgt.to(hidden_states.device)
    if len(src) == 0:
        return np.zeros(0, dtype=np.float32)

    if model.hybrid_cross is None:
        if getattr(model, "cross_scorer", None) is not None:
            with torch.no_grad():
                scores = model.cross_scorer.score_pairs(
                    hidden_states, node_mask, src, tgt)
            return scores.detach().cpu().numpy()

        # Fallback: pooled bilinear only.
        with torch.no_grad():
            src_emb, tgt_emb = model.conn_scorer(conn_repr)
            scores = model.conn_scorer.score(src_emb[src], tgt_emb[tgt])
        return scores.cpu().numpy()

    # Hybrid scorer: pooled + cross-attention. HybridCrossScorer.evaluate()
    # returns metrics, not raw scores, so compute the mixed logits directly.
    with torch.no_grad():
        param_device = next(model.hybrid_cross.parameters()).device
        param_dtype = next(model.hybrid_cross.conn_scorer.parameters()).dtype
        pair_chunk = max(1, int(getattr(model.hybrid_cross.cross_scorer,
                                        "chunk_size", 64) or 64))
        scores = []
        alpha = torch.sigmoid(model.hybrid_cross.alpha_logit)
        for start in range(0, len(src), pair_chunk):
            end = min(start + pair_chunk, len(src))
            s = src[start:end]
            t = tgt[start:end]
            unique = torch.unique(torch.cat([s, t], dim=0))
            local_map = torch.full(
                (conn_repr.shape[0],), -1, dtype=torch.long, device=src.device)
            local_map[unique] = torch.arange(len(unique), device=src.device)
            emb_chunk = conn_repr[unique].to(
                param_device, dtype=param_dtype, non_blocking=True)
            src_emb, tgt_emb = model.hybrid_cross.conn_scorer(emb_chunk)
            pooled = model.hybrid_cross.conn_scorer.score(
                src_emb[local_map[s]], tgt_emb[local_map[t]])
            cross = model.hybrid_cross.cross_scorer.score_pairs(
                hidden_states, node_mask, s, t)
            scores.append(alpha * pooled + (1.0 - alpha) * cross)
    return torch.cat(scores, dim=0).detach().cpu().numpy()


def compute_metrics(pos_scores: np.ndarray, neg_scores: np.ndarray,
                    name: str) -> dict:
    n_pos = (~np.isnan(pos_scores)).sum()
    n_neg = (~np.isnan(neg_scores)).sum()
    pos = pos_scores[~np.isnan(pos_scores)]
    neg = neg_scores[~np.isnan(neg_scores)]
    if n_pos == 0 or n_neg == 0:
        return {"name": name, "n_pos": int(n_pos), "n_neg": int(n_neg),
                "auroc": float("nan"), "ap": float("nan")}
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    auroc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    return {"name": name, "n_pos": int(n_pos), "n_neg": int(n_neg),
            "auroc": auroc, "ap": ap}


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True,
                   help="Path to a FlyWire-trained .pt checkpoint.")
    p.add_argument("--data-dir",
                   default=str(MALECNS_DATA_DIR),
                   help="Male-CNS dataset root (default: "
                        "CONNECTOFORMER_MALECNS_DIR or data/malecns_data).")
    p.add_argument("--output-dir", default="results/malecns_zeroshot",
                   help="Output directory for metrics JSON.")
    p.add_argument("--config", default=None,
                   help="Optional Python config file (uppercase vars become "
                        "MorphoEncoderConfig fields). If omitted, the "
                        "checkpoint's embedded config is used.")
    p.add_argument("--n-pos", type=int, default=8192)
    p.add_argument("--n-neg", type=int, default=8192)
    p.add_argument("--hard-neg-frac", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-mode", default="faithful",
                   choices=("faithful", "pure-token"))
    p.add_argument("--syn-threshold", type=int, default=5)
    p.add_argument("--run-arbor-overlap",
                   action=argparse.BooleanOptionalAction, default=True,
                   help="Compute the arbor-overlap baseline (voxelizes "
                        "every male-CNS SWC; cached after first build). "
                        "Disable with --no-run-arbor-overlap to skip.")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Male-CNS zero-shot evaluation")
    print(f"  checkpoint: {args.checkpoint}")
    print(f"  data dir:   {args.data_dir}")
    print(f"  device:     {device}")

    # 1. Load data.
    data = load_malecns_data(args.data_dir, syn_threshold=args.syn_threshold)
    M = data.M
    print(f"  M = {M:,} neurons")

    # 2. Build model from checkpoint.
    cfg = build_config(args.config)
    model, cfg = load_checkpoint(args.checkpoint, cfg, device,
                                  eval_mode=args.eval_mode)
    model.eval()

    # 3. Build varlen branch token cache (uses Task 9 cache if present).
    print("\nBuilding varlen branch sequences (uses cache if present)...")
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    hier_suffix = (f"_H{cfg.hierarchical_summary_tokens}"
                   if cfg.hierarchical_summary_tokens > 0 else "")
    cache_path = os.path.join(
        data.cache_dir,
        f"morpho_branch_sequences_varlen_max{cfg.max_branch_segments}_F"
        f"{cfg.branch_feat_dim}{hier_suffix}_{cfg.traversal_order}.pt"
    )
    t0 = time.time()
    varlen_data = build_branch_sequences_varlen(
        neuron_ids=data.neuron_ids,
        swc_dir=data.swc_dir,
        max_segments=cfg.max_branch_segments,
        branch_feat_dim=cfg.branch_feat_dim,
        n_workers=n_workers,
        traversal_order=cfg.traversal_order,
        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
        cache_path=cache_path,
    )
    print(f"  varlen tokens ready in {time.time()-t0:.1f}s")

    # 4. Build connectivity target.
    print("\nBuilding FlyWireConnectivityTarget...")
    target = FlyWireConnectivityTarget(
        connections_df=data.connections_df,
        neuron_ids=data.neuron_ids,
        soma_positions=data.soma_positions,
        hard_negative_frac=args.hard_neg_frac,
        knn_k=64,
        split_mode="random",       # all neurons are held out — no train split
        train_frac=0.0,
        seed=args.seed,
        directed=True,
    )

    # 5. Sample pairs FIRST so we can encode only the neurons that
    # actually appear in evaluation. At 165K-neuron scale a full encode
    # would preallocate a (M, K_max, D) tensor of multi-TB scale; the
    # subset of neurons that show up across n_pos+n_neg sampled pairs
    # is typically <20K and fits comfortably on one GPU.
    print(f"\nSampling pairs (n_pos={args.n_pos}, n_neg={args.n_neg}, "
          f"hard_neg_frac={args.hard_neg_frac})...")
    pairs = sample_pairs(target, n_pos=args.n_pos, n_neg=args.n_neg,
                          hard_neg_frac=args.hard_neg_frac, seed=args.seed)
    print(f"  pos: {len(pairs['pos_src']):,}  hard-neg: "
          f"{len(pairs['hardneg_src']):,}  easy-neg: "
          f"{len(pairs['easyneg_src']):,}")

    # Filter pairs whose endpoints exceed varlen_max_k. The model was
    # trained with this cap (long-tail neurons excluded), so eval must
    # respect it -- otherwise encode_all preallocates (M_sub, K_max, D)
    # at the absolute max length (e.g. 26K tokens at male-CNS scale,
    # giving 200+ GB on one GPU even after sub-indexing).
    cap = int(getattr(cfg, "varlen_max_k", 0) or 0)
    if cap > 0:
        seq_lengths = varlen_data["seq_lengths"].cpu()  # (M,) long
        valid = (seq_lengths <= cap).numpy()
        before = len(pairs["pos_src"])
        for k in ('pos_src', 'pos_tgt', 'hardneg_src', 'hardneg_tgt',
                  'easyneg_src', 'easyneg_tgt'):
            pairs[k] = pairs[k]   # leave as-is, filter via paired keys below
        # Filter each pair-pair (src, tgt) where either side's seq_length > cap.
        for prefix in ('pos', 'hardneg', 'easyneg'):
            src = pairs[f'{prefix}_src']
            tgt = pairs[f'{prefix}_tgt']
            mask = torch.tensor(valid[src.numpy()] & valid[tgt.numpy()])
            pairs[f'{prefix}_src'] = src[mask]
            pairs[f'{prefix}_tgt'] = tgt[mask]
        kept = len(pairs["pos_src"])
        print(f"  varlen_max_k={cap}: kept {kept:,}/{before:,} positive "
              f"pairs (dropped pairs where either endpoint exceeded the cap)")

    unique_idx = set()
    for k in ('pos_src', 'pos_tgt', 'hardneg_src', 'hardneg_tgt',
              'easyneg_src', 'easyneg_tgt'):
        unique_idx.update(pairs[k].tolist())
    sub_indices = sorted(unique_idx)
    full_to_sub = {full: sub for sub, full in enumerate(sub_indices)}
    print(f"  unique neurons across all sampled pairs: "
          f"{len(sub_indices):,} (of {M:,} total)")

    # Compute analytical baselines BEFORE reindexing — they use the
    # global (full-set) neuron indices since the soma_positions /
    # arbor-overlap CSR are keyed on the full neuron list.
    baseline_scores = compute_baselines(
        data, pairs, run_arbor_overlap=args.run_arbor_overlap)

    # Re-index pairs into the subset's index space.
    for k in pairs:
        pairs[k] = torch.tensor([full_to_sub[v] for v in pairs[k].tolist()],
                                 dtype=torch.long).to(device)

    # 6. Build the 25-D morpho summary if the checkpoint expects it.
    morpho_features = None
    if getattr(cfg, "include_morpho_summary", False):
        print("\nBuilding 25-D morpho summary (cached if present)...")
        from connectoformer.baselines import extract_morpho_features
        morpho_cache = os.path.join(data.cache_dir,
                                    "morpho_summary_25d.pt")
        t0 = time.time()
        # extract_morpho_features expects neuron_ids -- compute on the
        # full set (cached on disk) then index down to the subset below.
        morpho_features_full = extract_morpho_features(
            neuron_ids=data.neuron_ids,
            swc_dir=data.swc_dir,
            cache_path=morpho_cache,
            n_workers=n_workers,
        )
        morpho_features = morpho_features_full[sub_indices]
        print(f"  morpho summary: full shape="
              f"{tuple(morpho_features_full.shape)}, "
              f"subset shape={tuple(morpho_features.shape)} "
              f"in {time.time()-t0:.1f}s")

    # 7. Build a varlen subset for the chosen neurons.
    sub_varlen_data = _subset_varlen(varlen_data, sub_indices)
    M_sub = len(sub_indices)

    # 8. Build the dataset on the subset.
    print(f"\nBuilding MorphologyDataset for {M_sub:,}-neuron subset...")
    seq_data = {
        "node_features": torch.zeros(M_sub, 0, cfg.branch_feat_dim),
        "node_mask": torch.zeros(M_sub, 0, dtype=torch.bool),
        "cable_lengths": sub_varlen_data["cable_lengths"],
    }
    sub_soma_positions = data.soma_positions[sub_indices]
    dataset = MorphologyDataset(
        node_features=seq_data["node_features"],
        node_mask=seq_data["node_mask"],
        cable_lengths=seq_data["cable_lengths"],
        neuroblast_ids=torch.zeros(M_sub, dtype=torch.long),
        nt_probs=torch.zeros(M_sub, 6),
        soma_positions=sub_soma_positions,
        morpho_features=morpho_features,
    )
    # Varlen path_depths / path_child_indices / parent_token_idx are
    # consumed via setup_varlen below; the constructor doesn't accept
    # them as kwargs in the varlen path.
    dataset.setup_varlen(sub_varlen_data, sort_by_length=False)
    dataset.to_device(device)

    # 9. Encode the subset.
    print("\nEncoding subset...")
    t0 = time.time()
    probe_emb, conn_repr, hidden_states, node_mask = encode_all(
        model, dataset, device, cfg)
    print(f"  encoded {M_sub:,} neurons in {time.time()-t0:.1f}s")
    encoded_token_positions = _build_encoded_token_positions(dataset, node_mask, device)
    if (getattr(model, "hybrid_cross", None) is not None
            and encoded_token_positions is not None):
        cross_scorer = model.hybrid_cross.cross_scorer
        if getattr(cross_scorer, "use_proximity_sampling", False):
            cross_scorer._node_positions = encoded_token_positions
            print("  scorer token positions: enabled for proximity scoring")
    elif getattr(model, "hybrid_cross", None) is not None:
        cross_scorer = model.hybrid_cross.cross_scorer
        if getattr(cross_scorer, "use_proximity_sampling", False):
            print("  WARNING: checkpoint requests proximity scoring but "
                  "token positions are unavailable; falling back to uniform selection")

    # 10. Score each subset and compute metrics.
    print("\nScoring pairs through hybrid scorer...")
    pos_scores = score_pairs(model, conn_repr, hidden_states, node_mask,
                              pairs["pos_src"], pairs["pos_tgt"])
    hardneg_scores = score_pairs(model, conn_repr, hidden_states, node_mask,
                                  pairs["hardneg_src"], pairs["hardneg_tgt"])
    easyneg_scores = score_pairs(model, conn_repr, hidden_states, node_mask,
                                  pairs["easyneg_src"], pairs["easyneg_tgt"])

    overall = compute_metrics(
        pos_scores,
        np.concatenate([hardneg_scores, easyneg_scores]),
        "overall",
    )
    hardneg_only = compute_metrics(pos_scores, hardneg_scores, "hard_neg")
    easyneg_only = compute_metrics(pos_scores, easyneg_scores, "easy_neg")

    # Apply the same metric construction to each baseline's pre-saved
    # scores so the table rows are directly comparable.
    baseline_metrics = {}
    for bname, bscores in baseline_scores.items():
        b_overall = compute_metrics(
            bscores["pos_scores"],
            np.concatenate([bscores["hardneg_scores"],
                            bscores["easyneg_scores"]]),
            "overall")
        b_hard = compute_metrics(
            bscores["pos_scores"], bscores["hardneg_scores"], "hard_neg")
        b_easy = compute_metrics(
            bscores["pos_scores"], bscores["easyneg_scores"], "easy_neg")
        baseline_metrics[bname] = {
            "overall": b_overall,
            "hard_neg": b_hard,
            "easy_neg": b_easy,
        }

    print("\n=== Male-CNS zero-shot transfer ===")
    print(f"  {'method':<22s} {'overall':>20s} {'hard_neg':>20s} {'easy_neg':>20s}")
    rows = [("Connectoformer (zero-shot)",
             overall, hardneg_only, easyneg_only)]
    for bname, bm in baseline_metrics.items():
        rows.append((bname, bm["overall"], bm["hard_neg"], bm["easy_neg"]))
    for label, ov, hn, en in rows:
        print(f"  {label:<22s} "
              f"AUROC={ov['auroc']:.3f}/AP={ov['ap']:.3f}   "
              f"AUROC={hn['auroc']:.3f}/AP={hn['ap']:.3f}   "
              f"AUROC={en['auroc']:.3f}/AP={en['ap']:.3f}")

    metrics = {
        "checkpoint": args.checkpoint,
        "data_dir": args.data_dir,
        "M": M,
        "eval_mode": args.eval_mode,
        "n_pos": args.n_pos,
        "n_neg": args.n_neg,
        "hard_neg_frac": args.hard_neg_frac,
        "seed": args.seed,
        "overall": overall,
        "hard_neg": hardneg_only,
        "easy_neg": easyneg_only,
        "baselines": baseline_metrics,
    }
    out_path = out / "zero_shot_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nWrote metrics to {out_path}")


if __name__ == "__main__":
    main()
