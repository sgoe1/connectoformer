"""Build pair-specific per-node synapse labels.

For each connected pair (i, j), maps real synapse coordinates to
nearest FPS skeleton nodes on each side, producing binary labels:
  pre_nodes[pair] = set of node indices on neuron i with pre-synaptic sites
  post_nodes[pair] = set of node indices on neuron j with post-synaptic sites

Stored as a CSR-like cache for efficient lookup during training.

Cache: synapse_node_labels_K{k}.pt
"""

import os
import time

import numpy as np
import torch

from connectoformer.paths import FLYWIRE_FILES


def get_synapse_node_cache_path(
    cache_dir: str,
    k_nodes: int = 128,
    is_varlen: bool = False,
    traversal_order: str = None,
    hierarchical_summary_tokens: int = 0,
) -> str:
    """Return the on-disk cache path for synapse node labels."""
    if is_varlen:
        suffix = "varlen"
        if hierarchical_summary_tokens > 0:
            suffix = f"{suffix}_H{hierarchical_summary_tokens}"
        if traversal_order:
            suffix = f"{suffix}_{traversal_order}"
    else:
        suffix = f"K{k_nodes}"
    return os.path.join(cache_dir, f"synapse_node_labels_{suffix}.pt")


def _as_long_tensor(values) -> torch.Tensor:
    """Convert list/array/tensor metadata to a CPU int64 tensor."""
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().long()
    return torch.as_tensor(values, dtype=torch.int64)


def validate_synapse_node_cache(
    cache: dict,
    neuron_ids: list,
    k_nodes: int = 128,
    is_varlen: bool = False,
    traversal_order: str = None,
    hierarchical_summary_tokens: int = 0,
) -> tuple:
    """Check whether a loaded synapse-node cache matches the current dataset."""
    if not isinstance(cache, dict) or "pre_node_idx" not in cache:
        return False, "invalid cache format"

    issues = []
    expected_k = "varlen" if is_varlen else k_nodes
    if cache.get("K") != expected_k:
        issues.append(f"K={cache.get('K')!r} != {expected_k!r}")
    if cache.get("M_MAX") != len(neuron_ids):
        issues.append(f"M_MAX={cache.get('M_MAX')} != {len(neuron_ids)}")

    cached_neuron_ids = cache.get("neuron_ids")
    if cached_neuron_ids is None:
        issues.append("missing neuron_ids metadata")
    else:
        cached_neuron_ids = _as_long_tensor(cached_neuron_ids)
        expected_neuron_ids = _as_long_tensor(neuron_ids)
        if (cached_neuron_ids.shape != expected_neuron_ids.shape
                or not torch.equal(cached_neuron_ids, expected_neuron_ids)):
            issues.append("neuron_ids order mismatch")

    if is_varlen:
        cached_traversal = cache.get("traversal_order")
        if cached_traversal != traversal_order:
            issues.append(
                f"traversal_order={cached_traversal!r} != {traversal_order!r}")
        cached_h = int(cache.get("hierarchical_summary_tokens", 0) or 0)
        expected_h = int(hierarchical_summary_tokens or 0)
        if cached_h != expected_h:
            issues.append(
                f"hierarchical_summary_tokens={cached_h} != {expected_h}")

    if issues:
        return False, "; ".join(issues)
    return True, "ok"


class SynapseCacheCompatibilityError(ValueError):
    """Evaluation labels do not describe the encoded neuron/token ordering."""


def load_evaluation_synapse_cache(cfg, dataset, neuron_ids, *, required=True):
    """Load only the exact tokenization's cache and fail closed on mismatch.

    Unlike the training builder, evaluation never rebuilds labels or falls back
    to an H0 cache. Optional plots may omit absent labels, but not invalid ones.
    """
    spec = dict(k_nodes=cfg.k_nodes, is_varlen=dataset.is_varlen,
                traversal_order=cfg.traversal_order if dataset.is_varlen else None,
                hierarchical_summary_tokens=cfg.hierarchical_summary_tokens)
    path = get_synapse_node_cache_path(cfg.cache_dir or "flywire_data", **spec)
    if not os.path.isfile(path):
        if required:
            raise FileNotFoundError(f"Required token-aligned synapse cache is missing: {path}")
        print(f"  Synapse labels unavailable: {path}")
        return None
    cache = torch.load(path, map_location="cpu", weights_only=False)
    valid, reason = validate_synapse_node_cache(cache, neuron_ids, **spec)
    if not valid:
        raise SynapseCacheCompatibilityError(f"Incompatible synapse cache {path}: {reason}")
    return cache


def build_synapse_node_labels(
    neuron_ids: list,
    fps_positions=None,
    k_nodes: int = 128,
    cache_dir: str = "",
    chunk_size: int = 5_000_000,
    varlen_positions: list = None,
    traversal_order: str = None,
    hierarchical_summary_tokens: int = 0,
) -> dict:
    """Build per-pair per-node synapse labels from the synapse table.

    For each synapse, finds the nearest skeleton node on the pre-synaptic
    neuron (using pre_xyz) and the nearest node on the post-synaptic
    neuron (using post_xyz).

    Supports two modes:
      - Fixed-K (fps_positions): (M, K, 3) array, all neurons have K nodes.
      - Variable-length (varlen_positions): list of M arrays, each (Li, 3).

    Args:
        neuron_ids: ordered list of root_ids (index i → neuron i).
        fps_positions: (M, K, 3) absolute physical positions of FPS nodes.
            Used when varlen_positions is None.
        k_nodes: nodes per neuron (for fixed-K mode and cache naming).
        cache_dir: directory for cached .pt file.
        chunk_size: rows per chunk when reading the synapse table.
        varlen_positions: list of M arrays, each (Li, 3) in physical coords.
            Used for variable-length mode. Overrides fps_positions.

    Returns:
        dict with:
            "pair_keys":     (N_pairs,) int64 — sorted directed pair keys (pre*M + post)
            "pair_offsets":  (N_pairs+1,) int64 — CSR row pointers
            "pre_node_idx":  (N_total,) int32 — node index on pre-synaptic neuron
            "post_node_idx": (N_total,) int32 — node index on post-synaptic neuron
            "M_MAX":         int
            "K":             int or "varlen"
    """
    import pandas as pd
    from scipy.spatial import cKDTree

    is_varlen = varlen_positions is not None
    cache_dir = cache_dir or str(FLYWIRE_FILES["synapses"].parent)
    cache_path = get_synapse_node_cache_path(
        cache_dir=cache_dir,
        k_nodes=k_nodes,
        is_varlen=is_varlen,
        traversal_order=traversal_order,
        hierarchical_summary_tokens=hierarchical_summary_tokens,
    )
    if is_varlen:
        cache_label = "varlen"
        if hierarchical_summary_tokens > 0:
            cache_label = f"{cache_label}/H{hierarchical_summary_tokens}"
        if traversal_order:
            cache_label = f"{cache_label}/{traversal_order}"
    else:
        cache_label = f"K{k_nodes}"

    if os.path.exists(cache_path):
        print(f"  Loading cached synapse node labels from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        ok, reason = validate_synapse_node_cache(
            cached,
            neuron_ids=neuron_ids,
            k_nodes=k_nodes,
            is_varlen=is_varlen,
            traversal_order=traversal_order,
            hierarchical_summary_tokens=hierarchical_summary_tokens,
        )
        if ok:
            return cached
        print(f"  Cache mismatch ({reason}), rebuilding...")

    M = len(neuron_ids)
    synapse_path = FLYWIRE_FILES["synapses"]
    print(f"  Building synapse node labels ({cache_label}) for {M:,} neurons...")

    # Build vectorized suffix→idx mapping using numpy searchsorted.
    all_rids = np.array(neuron_ids, dtype=np.int64)
    all_suffixes = (all_rids % (10**9)).astype(np.int64)
    sort_order = np.argsort(all_suffixes)
    sorted_suffixes = all_suffixes[sort_order]
    # idx_for_sorted[i] = original neuron index for sorted position i
    idx_for_sorted = np.arange(M, dtype=np.int32)[sort_order]

    def _map_suffixes_to_idx(suffixes):
        """Map suffix array to neuron indices via searchsorted. Returns -1 for unknown."""
        pos = np.searchsorted(sorted_suffixes, suffixes)
        pos = np.clip(pos, 0, len(sorted_suffixes) - 1)
        matched = sorted_suffixes[pos] == suffixes
        result = np.full(len(suffixes), -1, dtype=np.int32)
        result[matched] = idx_for_sorted[pos[matched]]
        return result

    # Pre-build all KD-trees upfront (vectorized, avoids lazy dict lookups).
    print(f"    Building {M:,} KD-trees...")
    kd_trees = [None] * M
    for i in range(M):
        if is_varlen:
            pos = varlen_positions[i]
            if len(pos) > 0 and np.abs(pos).sum() > 1e-8:
                kd_trees[i] = cKDTree(np.asarray(pos))
        else:
            pos = fps_positions[i]
            if np.abs(pos).sum() > 1e-8:
                kd_trees[i] = cKDTree(pos)
    n_valid_trees = sum(1 for t in kd_trees if t is not None)
    print(f"    Built {n_valid_trees:,} KD-trees")

    # Accumulate per-pair directed key → (pre_node, post_node) arrays.
    # Use numpy arrays for bulk accumulation, convert to CSR at the end.
    all_pair_keys_list = []
    all_pre_nodes_list = []
    all_post_nodes_list = []

    usecols = [
        "pre_root_id_720575940", "pre_x", "pre_y", "pre_z",
        "post_root_id_720575940", "post_x", "post_y", "post_z",
    ]
    dtypes = {
        "pre_root_id_720575940": np.int64,
        "post_root_id_720575940": np.int64,
        "pre_x": np.float32, "pre_y": np.float32, "pre_z": np.float32,
        "post_x": np.float32, "post_y": np.float32, "post_z": np.float32,
    }

    total = 0
    assigned = 0
    t0 = time.time()

    for chunk_idx, chunk in enumerate(
        pd.read_csv(synapse_path, usecols=usecols, dtype=dtypes,
                     chunksize=chunk_size)
    ):
        total += len(chunk)

        # Vectorized rid→idx mapping via searchsorted on sorted suffixes.
        pre_suffix = chunk["pre_root_id_720575940"].values.astype(np.int64)
        post_suffix = chunk["post_root_id_720575940"].values.astype(np.int64)

        pre_nids = _map_suffixes_to_idx(pre_suffix)
        post_nids = _map_suffixes_to_idx(post_suffix)

        valid = (pre_nids >= 0) & (post_nids >= 0) & (pre_nids != post_nids)
        valid_idx = np.where(valid)[0]

        if len(valid_idx) == 0:
            if (chunk_idx + 1) % 2 == 0:
                print(f"    {total:,} rows, {assigned:,} assigned [{time.time()-t0:.0f}s]")
            continue

        v_pre_nids = pre_nids[valid_idx]
        v_post_nids = post_nids[valid_idx]
        pre_coords = chunk[["pre_x", "pre_y", "pre_z"]].values[valid_idx].astype(np.float64)
        post_coords = chunk[["post_x", "post_y", "post_z"]].values[valid_idx].astype(np.float64)

        # Batch KD-tree queries per unique neuron using argsort grouping
        # (avoids O(N_valid) boolean scan per neuron).
        pre_node_results = np.full(len(valid_idx), -1, dtype=np.int32)
        post_node_results = np.full(len(valid_idx), -1, dtype=np.int32)

        # Pre-synaptic side.
        pre_order = np.argsort(v_pre_nids)
        pre_sorted_nids = v_pre_nids[pre_order]
        pre_sorted_coords = pre_coords[pre_order]
        unique_pre_nids, pre_start = np.unique(pre_sorted_nids, return_index=True)
        pre_end = np.append(pre_start[1:], len(pre_sorted_nids))
        for nid, s, e in zip(unique_pre_nids.tolist(), pre_start.tolist(), pre_end.tolist()):
            tree = kd_trees[nid]
            if tree is None:
                continue
            _, nodes = tree.query(pre_sorted_coords[s:e])
            pre_node_results[pre_order[s:e]] = nodes

        # Post-synaptic side.
        post_order = np.argsort(v_post_nids)
        post_sorted_nids = v_post_nids[post_order]
        post_sorted_coords = post_coords[post_order]
        unique_post_nids, post_start = np.unique(post_sorted_nids, return_index=True)
        post_end = np.append(post_start[1:], len(post_sorted_nids))
        for nid, s, e in zip(unique_post_nids.tolist(), post_start.tolist(), post_end.tolist()):
            tree = kd_trees[nid]
            if tree is None:
                continue
            _, nodes = tree.query(post_sorted_coords[s:e])
            post_node_results[post_order[s:e]] = nodes

        ok = (pre_node_results >= 0) & (post_node_results >= 0)
        n_ok = int(ok.sum())
        if n_ok > 0:
            ok_idx = np.where(ok)[0]
            # Directed pair keys.
            pair_keys_chunk = v_pre_nids[ok_idx].astype(np.int64) * M + v_post_nids[ok_idx].astype(np.int64)
            all_pair_keys_list.append(pair_keys_chunk)
            all_pre_nodes_list.append(pre_node_results[ok_idx])
            all_post_nodes_list.append(post_node_results[ok_idx])
            assigned += n_ok

        if (chunk_idx + 1) % 2 == 0:
            elapsed = time.time() - t0
            print(f"    {total:,} rows, {assigned:,} assigned [{elapsed:.0f}s]")

    elapsed = time.time() - t0
    print(f"    Done: {total:,} rows, {assigned:,} assigned [{elapsed:.0f}s]")

    # Build CSR from accumulated arrays (no Python dict needed).
    if all_pair_keys_list:
        flat_keys = np.concatenate(all_pair_keys_list)
        flat_pre = np.concatenate(all_pre_nodes_list)
        flat_post = np.concatenate(all_post_nodes_list)
    else:
        flat_keys = np.array([], dtype=np.int64)
        flat_pre = np.array([], dtype=np.int32)
        flat_post = np.array([], dtype=np.int32)

    # Sort by pair key for CSR construction.
    sort_order = np.argsort(flat_keys, kind="mergesort")
    flat_keys = flat_keys[sort_order]
    flat_pre = flat_pre[sort_order]
    flat_post = flat_post[sort_order]

    # Build CSR: unique keys + offsets.
    if len(flat_keys) > 0:
        unique_keys, counts = np.unique(flat_keys, return_counts=True)
        pair_offsets = np.zeros(len(unique_keys) + 1, dtype=np.int64)
        np.cumsum(counts, out=pair_offsets[1:])
    else:
        unique_keys = np.array([], dtype=np.int64)
        pair_offsets = np.array([0], dtype=np.int64)

    result = {
        "pair_keys": torch.from_numpy(unique_keys),
        "pair_offsets": torch.from_numpy(pair_offsets),
        "pre_node_idx": torch.from_numpy(flat_pre),
        "post_node_idx": torch.from_numpy(flat_post),
        "M_MAX": M,
        "K": "varlen" if is_varlen else k_nodes,
        "neuron_ids": torch.as_tensor(neuron_ids, dtype=torch.int64),
        "traversal_order": traversal_order if is_varlen else None,
        "hierarchical_summary_tokens": (
            int(hierarchical_summary_tokens) if is_varlen else 0
        ),
        "cache_version": 2,
    }

    torch.save(result, cache_path)
    print(f"  Saved synapse node labels to {cache_path}")
    print(f"  {len(unique_keys):,} pairs, {len(flat_pre):,} total synapse-node entries")

    return result


def lookup_pair_node_labels(
    cache: dict,
    src_idx: torch.Tensor,
    tgt_idx: torch.Tensor,
    K: int,
) -> tuple:
    """Look up pair-specific per-node synapse labels.

    Args:
        cache: output of build_synapse_node_labels().
        src_idx: (P,) global neuron indices for pre-synaptic side.
        tgt_idx: (P,) global neuron indices for post-synaptic side.
        K: number of FPS nodes per neuron.

    Returns:
        pre_labels: (P, K) float — 1.0 at nodes with pre-synaptic sites for this pair.
        post_labels: (P, K) float — 1.0 at nodes with post-synaptic sites for this pair.
        has_data: (P,) bool — True for pairs with synapse data.
    """
    P = len(src_idx)
    M = cache["M_MAX"]
    pair_keys = cache["pair_keys"]
    pair_offsets = cache["pair_offsets"]
    pre_nodes = cache["pre_node_idx"]
    post_nodes = cache["post_node_idx"]

    # Try both directed key orderings: (src, tgt) and (tgt, src).
    # Undirected conn_target stores (lo, hi) pairs but the synapse cache
    # stores directed (pre, post) keys. A pair may match in either direction.
    query_fwd = src_idx.long() * M + tgt_idx.long()
    query_rev = tgt_idx.long() * M + src_idx.long()

    def _search(query_keys):
        pos = torch.searchsorted(pair_keys, query_keys.cpu())
        pos = pos.clamp(max=len(pair_keys) - 1)
        return pos, pair_keys[pos] == query_keys.cpu()

    insert_fwd, found_fwd = _search(query_fwd)
    insert_rev, found_rev = _search(query_rev)
    found = found_fwd | found_rev

    pre_labels = torch.zeros(P, K, dtype=torch.float32)
    post_labels = torch.zeros(P, K, dtype=torch.float32)

    if not found.any():
        return pre_labels, post_labels, found

    for p in range(P):
        # Try forward direction first.
        if found_fwd[p]:
            start = pair_offsets[insert_fwd[p]].item()
            end = pair_offsets[insert_fwd[p] + 1].item()
            if end > start:
                pn = pre_nodes[start:end].long()
                qn = post_nodes[start:end].long()
                valid = (pn < K) & (qn < K)
                if valid.any():
                    pre_labels[p].scatter_(0, pn[valid], 1.0)
                    post_labels[p].scatter_(0, qn[valid], 1.0)
        # Try reverse direction (swap pre/post labels).
        elif found_rev[p]:
            start = pair_offsets[insert_rev[p]].item()
            end = pair_offsets[insert_rev[p] + 1].item()
            if end > start:
                pn = pre_nodes[start:end].long()
                qn = post_nodes[start:end].long()
                valid = (pn < K) & (qn < K)
                if valid.any():
                    # Reversed: pre of cache = post of query, and vice versa.
                    post_labels[p].scatter_(0, pn[valid], 1.0)
                    pre_labels[p].scatter_(0, qn[valid], 1.0)

    return pre_labels, post_labels, found
