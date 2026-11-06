"""Skeleton token positions used to map synapses onto tokens.

``extract_fps_positions`` returns the FPS-selected node positions of each
neuron (fixed-K node tokens) and ``extract_branch_midpoints`` the selected
branch-segment midpoints (fixed-K branch tokens), in the same order as the
encoder's token sequences. The synapse node-label pipeline
(``synapse_node_labels.py``) assigns synapses to these positions.
"""

import os
import time
from pathlib import Path

import numpy as np
import torch


def extract_fps_positions(
    neuron_ids: list,
    swc_dir: str,
    k_nodes: int = 128,
    cache_dir: str = "",
    n_workers: int = 4,
) -> np.ndarray:
    """Extract absolute FPS node positions for all neurons.

    Reuses the same parse_swc_tree + farthest_point_sample pipeline
    as data.py to guarantee identical node selection.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        k_nodes: nodes per neuron.
        cache_dir: directory for cache. Empty → flywire_data/.
        n_workers: parallel workers.

    Returns:
        (M, K, 3) float64 array of absolute node positions.
    """
    from connectoformer.paths import FLYWIRE_DATA_DIR
    cache_dir = cache_dir or str(FLYWIRE_DATA_DIR)
    cache_path = os.path.join(cache_dir, f"fps_positions_K{k_nodes}.pt")

    if os.path.exists(cache_path):
        print(f"  Loading cached FPS positions from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.shape == (len(neuron_ids), k_nodes, 3):
            return cached.numpy()
        print(f"  Cache shape {cached.shape} != "
              f"({len(neuron_ids)}, {k_nodes}, 3), rebuilding...")

    from concurrent.futures import ProcessPoolExecutor

    M = len(neuron_ids)
    print(f"  Extracting FPS positions (K={k_nodes}) for {M:,} neurons...")

    args_list = [(rid, swc_dir, k_nodes) for rid in neuron_ids]
    all_positions = np.zeros((M, k_nodes, 3), dtype=np.float64)

    t0 = time.time()
    log_interval = max(M // 20, 1000)

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(_extract_fps_worker, args_list, chunksize=256)
            for i, positions in enumerate(results):
                all_positions[i] = positions
                if (i + 1) % log_interval == 0 or i == M - 1:
                    elapsed = time.time() - t0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"[{elapsed:.0f}s]", flush=True)
    else:
        for i, args in enumerate(args_list):
            all_positions[i] = _extract_fps_worker(args)
            if (i + 1) % log_interval == 0 or i == M - 1:
                elapsed = time.time() - t0
                print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                      f"[{elapsed:.0f}s]", flush=True)

    # Cache.
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(torch.from_numpy(all_positions), cache_path)
    print(f"  Cached FPS positions to {cache_path}")

    return all_positions


def _extract_fps_worker(args) -> np.ndarray:
    """Worker: parse SWC and return absolute FPS positions.

    Args:
        args: (root_id, swc_dir, k_nodes)

    Returns:
        (K, 3) float64 array of absolute positions.
    """
    root_id, swc_dir, k_nodes = args
    from connectoformer.data import parse_swc_tree
    from connectoformer.morpho_utils import farthest_point_sample

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    result = np.zeros((k_nodes, 3), dtype=np.float64)

    if not swc_path.exists():
        return result

    tree = parse_swc_tree(swc_path)
    positions = tree["positions"]
    N = len(positions)

    if N == 0:
        return result

    # FPS to select k_nodes points (same as data.py _build_node_features).
    fps_pts = farthest_point_sample(positions.astype(np.float32), k_nodes)

    if N <= k_nodes:
        result[:N] = positions[:N]
    else:
        # Match FPS points back to original positions via nearest neighbor.
        from scipy.spatial import cKDTree
        tree_kd = cKDTree(positions)
        _, selected_idx = tree_kd.query(fps_pts, k=1)
        selected_idx = np.unique(selected_idx)
        n_valid = min(len(selected_idx), k_nodes)
        result[:n_valid] = positions[selected_idx[:n_valid]]

    return result


def extract_branch_midpoints(
    neuron_ids: list,
    swc_dir: str,
    k_branches: int = 128,
    cache_dir: str = "",
    n_workers: int = 4,
) -> np.ndarray:
    """Extract absolute branch-segment midpoint positions for all neurons.

    Mirrors extract_fps_positions() but for branch-segment midpoints.
    Uses the same parse_swc → _compute_tree_features → _decompose_segments
    pipeline as data.py, then computes midpoints (mean of node positions
    per segment), FPS-subsamples, and sorts by depth.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        k_branches: branch segments per neuron.
        cache_dir: directory for cache. Empty → flywire_data/.
        n_workers: parallel workers.

    Returns:
        (M, K, 3) float64 array of absolute midpoint positions.
    """
    from connectoformer.paths import FLYWIRE_DATA_DIR
    cache_dir = cache_dir or str(FLYWIRE_DATA_DIR)
    cache_path = os.path.join(cache_dir, f"branch_midpoints_K{k_branches}_dfs.pt")

    if os.path.exists(cache_path):
        print(f"  Loading cached branch midpoints from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.shape == (len(neuron_ids), k_branches, 3):
            return cached.numpy()
        print(f"  Cache shape {cached.shape} != "
              f"({len(neuron_ids)}, {k_branches}, 3), rebuilding...")

    from concurrent.futures import ProcessPoolExecutor

    M = len(neuron_ids)
    print(f"  Extracting branch midpoints (K={k_branches}) for {M:,} neurons...")

    args_list = [(rid, swc_dir, k_branches) for rid in neuron_ids]
    all_positions = np.zeros((M, k_branches, 3), dtype=np.float64)

    t0 = time.time()
    log_interval = max(M // 20, 1000)

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(
                _extract_branch_midpoints_worker, args_list, chunksize=256)
            for i, positions in enumerate(results):
                all_positions[i] = positions
                if (i + 1) % log_interval == 0 or i == M - 1:
                    elapsed = time.time() - t0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"[{elapsed:.0f}s]", flush=True)
    else:
        for i, args in enumerate(args_list):
            all_positions[i] = _extract_branch_midpoints_worker(args)
            if (i + 1) % log_interval == 0 or i == M - 1:
                elapsed = time.time() - t0
                print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                      f"[{elapsed:.0f}s]", flush=True)

    # Cache.
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(torch.from_numpy(all_positions), cache_path)
    print(f"  Cached branch midpoints to {cache_path}")

    return all_positions


def _extract_branch_midpoints_worker(args) -> np.ndarray:
    """Worker: parse SWC, decompose into segments, return midpoints.

    Mirrors _extract_fps_worker but for branch-segment midpoints.
    Uses FPS on midpoints + sort-by-depth (same as _build_branch_segments).

    Args:
        args: (root_id, swc_dir, k_branches)

    Returns:
        (K, 3) float64 array of absolute midpoint positions.
    """
    root_id, swc_dir, k_branches = args
    from connectoformer.data import (
        parse_swc_tree, _compute_tree_features, _decompose_segments,
        _dfs_order_selected,
    )
    from connectoformer.morpho_utils import farthest_point_sample

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    result = np.zeros((k_branches, 3), dtype=np.float64)

    if not swc_path.exists():
        return result

    tree = parse_swc_tree(swc_path)
    positions = tree["positions"]
    N = len(positions)

    if N < 2:
        return result

    tree_feats = _compute_tree_features(tree)
    segments = _decompose_segments(tree, tree_feats)
    n_seg = len(segments)

    if n_seg == 0:
        return result

    # Compute midpoints (mean of node positions per segment).
    seg_midpoints = np.zeros((n_seg, 3), dtype=np.float64)
    for si, seg in enumerate(segments):
        pts = positions[seg["node_indices"]]
        seg_midpoints[si] = pts.mean(axis=0)

    # Select segments: FPS on midpoints if too many (matches _build_branch_segments).
    if n_seg <= k_branches:
        selected_idx = np.arange(n_seg)
    else:
        fps_pts = farthest_point_sample(
            seg_midpoints.astype(np.float32), k_branches)
        from scipy.spatial import cKDTree
        tree_kd = cKDTree(seg_midpoints)
        _, selected_idx = tree_kd.query(fps_pts, k=1)
        selected_idx = np.unique(selected_idx)

    # DFS-order selected segments — same as _build_branch_segments.
    selected_idx, _ = _dfs_order_selected(segments, selected_idx)

    n_valid = min(len(selected_idx), k_branches)
    result[:n_valid] = seg_midpoints[selected_idx[:n_valid]]

    return result
