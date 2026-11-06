"""Precompute all morpho encoder cache files needed for sweeps.

Each cache variant is a numbered task that can run independently.
Use --task N to run a single task (for SLURM array parallelism),
or omit to run all tasks sequentially.

Tasks:
  0. Node sequences F15
  1. Branch sequences F15 DFS
  2. Branch sequences F18 DFS
  (3, 4: retired walk-token caches)
  5. FPS positions + synapse node/branch pairs + synapse node labels
  6. Variable-length branch sequences F18 DFS (max 32768)
  7. Branch sequences F15 BFS
  8. Branch sequences F18 BFS
  9. Variable-length branch sequences F18 BFS (max 32768)
  10. Startup caches (numeric coordinates, weak connections, eval metadata)
  (11: retired skeleton-KNN cache)
  12. Morpho features in varlen-sorted order (for baselines with varlen)
  13. Branch-prune robustness caches (varlen DFS+BFS, standard eval levels)
  14. Gap-error robustness caches (varlen DFS+BFS, standard eval levels)
  15. Hierarchical varlen branch caches F18 (DFS+BFS, H16 summary tokens)

Tasks 0-2, 6-9 are independent full SWC passes (~30-60 min each).
Task 5 needs the varlen caches from tasks 6, 9 and 15; task 12 needs task 9.
Training builds any missing cache on first use, so this script is optional.

Usage:
    # All tasks sequentially (backward compat):
    python scripts/precompute_morpho_cache.py

    # Single task (for SLURM array):
    python scripts/precompute_morpho_cache.py --task 2

    # Auto-detect from SLURM_ARRAY_TASK_ID:
    sbatch scripts/precompute_morpho_cache.slurm
"""

import argparse
import os
import sys
import time

import torch

# Ensure project root is on path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connectoformer.paths import FLYWIRE_DATA_DIR, MALECNS_DATA_DIR
from connectoformer.loaders import load_neuron_coordinates, load_connections
from connectoformer.data import (
    build_growth_ordered_sequences,
    build_branch_sequences,
    build_branch_sequences_varlen,
)

N_TASKS = 16  # one past the highest task index

# Order for the run-all mode: task 5 reads the varlen caches from tasks 6, 9
# and 15, and task 12 reads task 9's cache, so they run after those.
RUN_ALL_ORDER = (0, 1, 2, 6, 7, 8, 9, 10, 13, 14, 15, 5, 12)

import numpy as np

from connectoformer.robustness import (
    BRANCH_PRUNE_CACHE_LEVELS,
    GAP_ERROR_CACHE_LEVELS,
    build_branch_prune_varlen_cache,
    build_gap_error_varlen_cache,
    get_branch_prune_cache_path,
    get_gap_error_cache_path,
)


def _get_soma_extent_worker(args):
    """Extract soma position and bounding-box extent from SWC (module-level for pickling)."""
    rid, sdir = args
    from pathlib import Path
    from connectoformer.data import parse_swc_tree
    swc_path = Path(sdir) / f"{rid}.swc"
    if not swc_path.exists():
        return (np.zeros(3), np.ones(3))
    tree = parse_swc_tree(swc_path)
    pos = tree["positions"]
    if len(pos) < 2:
        return (np.zeros(3), np.ones(3))
    parent_ids = tree["parent_ids"]
    node_ids = tree["node_ids"]
    id_to_idx = {nid: j for j, nid in enumerate(node_ids)}
    root_idx = 0
    for j, pid in enumerate(parent_ids):
        if pid == -1 or pid not in id_to_idx:
            root_idx = j
            break
    soma = pos[root_idx].copy()
    extent = pos.max(axis=0) - pos.min(axis=0)
    extent = np.maximum(extent, 1e-6)
    return (soma, extent)


def _load_neuron_ids():
    """Load neuron IDs (shared across all tasks). FlyWire path."""
    print("Loading FlyWire neuron coordinates...")
    coord_df = load_neuron_coordinates()

    print("Loading FlyWire connections...")
    conn_df = load_connections(use_threshold=True)

    conn_rids = set(conn_df["pre_root_id"]) | set(conn_df["post_root_id"])
    coord_rids = set(coord_df.index)
    common_rids = coord_rids & conn_rids
    neuron_ids = sorted(common_rids)
    print(f"  Neurons: {len(neuron_ids):,}")
    return neuron_ids


def _load_neuron_ids_malecns(data_dir: str, syn_threshold: int = 5):
    """Load male-CNS neuron IDs from a neuPrint-style export.

    Mirrors `_load_neuron_ids` for the male-cns:v0.9 layout produced by
    `scripts/fetch_neuprint_dataset.py` (columns already renamed to FlyWire
    convention: pre_root_id, post_root_id, syn_count). Filters to the
    intersection of (a) neurons with a soma coordinate, (b) neurons with an
    SWC file on disk, and (c) neurons appearing in at least one
    >=syn_threshold connection — same triple-intersection FlyWire uses.
    """
    import pandas as pd
    from eval.malecns.connectivity_target import _parse_position

    print(f"Loading male-CNS neuron coordinates from {data_dir}/coordinates.csv ...")
    coord_df = pd.read_csv(os.path.join(data_dir, "coordinates.csv"))
    coord_df["root_id"] = coord_df["root_id"].astype(int)
    if "position" in coord_df.columns:
        coord_df["xyz"] = coord_df["position"].apply(_parse_position)
        coord_df = coord_df.dropna(subset=["xyz"]).reset_index(drop=True)
    coord_rids = set(coord_df["root_id"])

    print(f"Loading male-CNS connections from {data_dir}/connections.csv ...")
    conn_df = pd.read_csv(os.path.join(data_dir, "connections.csv"))
    if "syn_count" in conn_df.columns:
        before = len(conn_df)
        conn_df = conn_df[conn_df["syn_count"] >= syn_threshold]
        print(f"  Filtered to syn_count >= {syn_threshold}: "
              f"{len(conn_df):,}/{before:,} edges")
    conn_rids = (set(conn_df["pre_root_id"].astype(int))
                 | set(conn_df["post_root_id"].astype(int)))

    swc_dir = os.path.join(data_dir, "sk_lod1")
    if os.path.isdir(swc_dir):
        swc_rids = {int(f.split(".swc")[0])
                    for f in os.listdir(swc_dir) if f.endswith(".swc")}
    else:
        swc_rids = set()
    common_rids = coord_rids & conn_rids & swc_rids
    neuron_ids = sorted(common_rids)
    print(f"  Neurons in coords∩conns∩swcs: {len(neuron_ids):,} "
          f"(coords={len(coord_rids):,}, conns={len(conn_rids):,}, "
          f"swcs={len(swc_rids):,})")
    return neuron_ids


def _skip_if_exists(path, desc, force=False):
    """Return True if cache already exists (and force is not set)."""
    if os.path.exists(path) and not force:
        print(f"  {desc} — SKIPPING (already exists)")
        return True
    if os.path.exists(path) and force:
        print(f"  {desc} — FORCE rebuild (deleting existing cache)")
        os.remove(path)
    return False


def _build_varlen_synapse_node_cache(
    neuron_ids,
    swc_dir,
    cache_dir,
    n_workers,
    traversal_order,
    hierarchical_summary_tokens=0,
    force=False,
):
    """Build varlen synapse-node labels aligned to the training-time sort order."""
    from concurrent.futures import ProcessPoolExecutor

    from connectoformer.synapse_node_labels import (
        build_synapse_node_labels,
        get_synapse_node_cache_path,
    )

    F = 18
    MAX_SEG = 32768
    cache_path = get_synapse_node_cache_path(
        cache_dir=cache_dir,
        is_varlen=True,
        traversal_order=traversal_order,
        hierarchical_summary_tokens=hierarchical_summary_tokens,
    )
    hier_suffix = (f", H{hierarchical_summary_tokens}"
                   if hierarchical_summary_tokens > 0 else "")
    desc = f"Synapse node labels varlen ({traversal_order}{hier_suffix})"
    print(f"\n[Task 5e:{traversal_order}{hier_suffix}] {desc}")
    if _skip_if_exists(cache_path, desc, force=force):
        return

    varlen_cache_path = os.path.join(
        cache_dir,
        f"morpho_branch_sequences_varlen_max{MAX_SEG}_F{F}"
        f"{f'_H{hierarchical_summary_tokens}' if hierarchical_summary_tokens > 0 else ''}"
        f"_{traversal_order}.pt",
    )
    if not os.path.exists(varlen_cache_path):
        if hierarchical_summary_tokens > 0:
            task_hint = 15
        else:
            task_hint = 6 if traversal_order == "dfs" else 9
        print(f"    WARNING: Varlen cache not found at {varlen_cache_path}")
        print(f"    Run task {task_hint} first to build the {traversal_order.upper()} varlen cache.")
        return

    t1 = time.time()
    print(f"    Loading varlen cache for segment midpoints...")
    varlen_cache = torch.load(varlen_cache_path, map_location="cpu", weights_only=False)
    sort_idx = torch.argsort(varlen_cache["seq_lengths"]).long().cpu().tolist()
    sorted_neuron_ids = [neuron_ids[i] for i in sort_idx]
    sorted_feats = [varlen_cache["node_features_list"][i] for i in sort_idx]
    M = len(sorted_neuron_ids)

    # Match training-time varlen ordering: neurons are sorted by sequence length
    # before conn_target is rebuilt, so cache indices must follow that same order.
    print(f"    Extracting physical midpoints for {M:,} neurons...")
    args_list = [(rid, swc_dir) for rid in sorted_neuron_ids]
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        soma_extents = list(executor.map(_get_soma_extent_worker, args_list,
                                         chunksize=256))

    varlen_positions = []
    for i in range(M):
        feats = sorted_feats[i]
        n_seg = len(feats)
        if n_seg == 0:
            varlen_positions.append(np.zeros((0, 3), dtype=np.float64))
            continue
        norm_pos = feats[:, 15:18].numpy().astype(np.float64)
        soma, extent = soma_extents[i]
        phys_pos = norm_pos * extent + soma
        varlen_positions.append(phys_pos)

    build_synapse_node_labels(
        neuron_ids=sorted_neuron_ids,
        varlen_positions=varlen_positions,
        cache_dir=cache_dir,
        traversal_order=traversal_order,
        hierarchical_summary_tokens=hierarchical_summary_tokens,
    )
    print(f"  Done in {time.time() - t1:.1f}s")


# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

def task_0_node_f15(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Node sequences F15."""
    K, F = 128, 15
    path = os.path.join(cache_dir, f"morpho_sequences_K{K}_F{F}.pt")

    print(f"\n[Task 0] Node sequences ({F}D)")
    if not _skip_if_exists(path, "Node F15", force=force):
        t1 = time.time()
        build_growth_ordered_sequences(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_nodes=K, node_feat_dim=F,
            cache_path=path, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_1_branch_f15(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Branch sequences F15 (DFS)."""
    K, F = 128, 15
    path = os.path.join(cache_dir, f"morpho_branch_sequences_K{K}_F{F}_dfs.pt")

    print(f"\n[Task 1] Branch sequences ({F}D)")
    if not _skip_if_exists(path, "Branch F15", force=force):
        t1 = time.time()
        build_branch_sequences(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_branches=K, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_2_branch_f18(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Branch sequences F18 (DFS)."""
    K, F = 128, 18
    path = os.path.join(cache_dir, f"morpho_branch_sequences_K{K}_F{F}_dfs.pt")

    print(f"\n[Task 2] Branch sequences ({F}D)")
    if not _skip_if_exists(path, "Branch F18", force=force):
        t1 = time.time()
        build_branch_sequences(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_branches=K, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_5_synapse_caches(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """FPS positions + synapse node/branch pairs."""
    K_NODES = 128
    K_BRANCHES = 128

    # FPS positions.
    fps_path = os.path.join(cache_dir, f"fps_positions_K{K_NODES}.pt")
    print(f"\n[Task 5a] FPS positions (K={K_NODES})")
    if not _skip_if_exists(fps_path, "FPS positions", force=force):
        from connectoformer.synapse_density import extract_fps_positions
        t1 = time.time()
        extract_fps_positions(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_nodes=K_NODES, cache_dir=cache_dir, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")

    # Branch midpoints (DFS ordering — new cache name).
    bmp_path = os.path.join(cache_dir, f"branch_midpoints_K{K_BRANCHES}_dfs.pt")
    print(f"\n[Task 5c] Branch midpoints DFS (K={K_BRANCHES})")
    if not _skip_if_exists(bmp_path, "Branch midpoints DFS", force=force):
        from connectoformer.synapse_density import extract_branch_midpoints
        t1 = time.time()
        extract_branch_midpoints(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_branches=K_BRANCHES, cache_dir=cache_dir, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")

    # Synapse node labels — fixed K=128.
    snl_path = os.path.join(cache_dir, f"synapse_node_labels_K{K_NODES}.pt")
    print(f"\n[Task 5d] Synapse node labels (K={K_NODES})")
    if not _skip_if_exists(snl_path, "Synapse node labels K128", force=force):
        from connectoformer.synapse_node_labels import build_synapse_node_labels
        from connectoformer.synapse_density import extract_fps_positions
        t1 = time.time()
        fps_pos = extract_fps_positions(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_nodes=K_NODES, cache_dir=cache_dir, n_workers=n_workers,
        )
        build_synapse_node_labels(
            neuron_ids=neuron_ids, fps_positions=fps_pos,
            k_nodes=K_NODES, cache_dir=cache_dir,
        )
        print(f"  Done in {time.time() - t1:.1f}s")

    # Synapse node labels — varlen, built separately for DFS and BFS ordering.
    _build_varlen_synapse_node_cache(
        neuron_ids=neuron_ids,
        swc_dir=swc_dir,
        cache_dir=cache_dir,
        n_workers=n_workers,
        traversal_order="dfs",
        hierarchical_summary_tokens=0,
        force=force,
    )
    _build_varlen_synapse_node_cache(
        neuron_ids=neuron_ids,
        swc_dir=swc_dir,
        cache_dir=cache_dir,
        n_workers=n_workers,
        traversal_order="bfs",
        hierarchical_summary_tokens=0,
        force=force,
    )
    _build_varlen_synapse_node_cache(
        neuron_ids=neuron_ids,
        swc_dir=swc_dir,
        cache_dir=cache_dir,
        n_workers=n_workers,
        traversal_order="dfs",
        hierarchical_summary_tokens=16,
        force=force,
    )
    _build_varlen_synapse_node_cache(
        neuron_ids=neuron_ids,
        swc_dir=swc_dir,
        cache_dir=cache_dir,
        n_workers=n_workers,
        traversal_order="bfs",
        hierarchical_summary_tokens=16,
        force=force,
    )


def task_6_varlen_branch_f18(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Variable-length branch sequences F18 (max 32768)."""
    MAX_SEG, F = 32768, 18
    path = os.path.join(
        cache_dir,
        f"morpho_branch_sequences_varlen_max{MAX_SEG}_F{F}_dfs.pt",
    )

    print(f"\n[Task 6] Varlen branch sequences ({F}D, max={MAX_SEG})")
    if not _skip_if_exists(path, f"Varlen branch F{F} max{MAX_SEG}", force=force):
        t1 = time.time()
        build_branch_sequences_varlen(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            max_segments=MAX_SEG, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_7_branch_f15_bfs(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Branch sequences F15 BFS."""
    K, F = 128, 15
    path = os.path.join(cache_dir, f"morpho_branch_sequences_K{K}_F{F}_bfs.pt")

    print(f"\n[Task 7] Branch sequences BFS ({F}D)")
    if not _skip_if_exists(path, "Branch F15 BFS", force=force):
        t1 = time.time()
        build_branch_sequences(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_branches=K, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
            traversal_order="bfs",
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_8_branch_f18_bfs(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Branch sequences F18 BFS."""
    K, F = 128, 18
    path = os.path.join(cache_dir, f"morpho_branch_sequences_K{K}_F{F}_bfs.pt")

    print(f"\n[Task 8] Branch sequences BFS ({F}D)")
    if not _skip_if_exists(path, "Branch F18 BFS", force=force):
        t1 = time.time()
        build_branch_sequences(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            k_branches=K, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
            traversal_order="bfs",
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_9_varlen_branch_f18_bfs(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Variable-length branch sequences F18 BFS (max 32768)."""
    MAX_SEG, F = 32768, 18
    path = os.path.join(
        cache_dir,
        f"morpho_branch_sequences_varlen_max{MAX_SEG}_F{F}_bfs.pt",
    )

    print(f"\n[Task 9] Varlen branch sequences BFS ({F}D, max={MAX_SEG})")
    if not _skip_if_exists(path, f"Varlen branch F{F} BFS max{MAX_SEG}", force=force):
        t1 = time.time()
        build_branch_sequences_varlen(
            neuron_ids=neuron_ids, swc_dir=swc_dir,
            max_segments=MAX_SEG, branch_feat_dim=F,
            cache_path=path, n_workers=n_workers,
            traversal_order="bfs",
        )
        print(f"  Done in {time.time() - t1:.1f}s")


def task_10_startup_caches(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Build startup caches used by training/eval bootstrap."""
    from connectoformer.loaders import (
        build_coordinate_cache,
        build_eval_metadata_cache,
        build_weak_connections_cache,
        get_startup_cache_paths,
    )
    from connectoformer.loaders import load_neuron_coordinates
    from connectoformer.baselines import load_or_build_arbor_overlap_csr

    cache_paths = get_startup_cache_paths(cache_dir)

    print(f"\n[Task 10a] Numeric coordinate cache")
    build_coordinate_cache(
        cache_path=str(cache_paths["coordinates"]),
        force=force,
    )

    print(f"\n[Task 10b] Weak-connection cache")
    build_weak_connections_cache(
        neuron_ids=neuron_ids,
        cache_path=str(cache_paths["weak_connections"]),
        force=force,
    )

    print(f"\n[Task 10c] Eval metadata cache")
    build_eval_metadata_cache(
        neuron_ids=neuron_ids,
        cache_path=str(cache_paths["eval_metadata"]),
        force=force,
    )

    coord_df = load_neuron_coordinates()
    soma_np = coord_df.loc[neuron_ids, ["x", "y", "z"]].values.astype(np.float32)
    for R in [32, 128]:
        print(f"\n[Task 10d] Arbor overlap cache (R={R})")
        load_or_build_arbor_overlap_csr(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            soma_positions_raw=torch.from_numpy(soma_np),
            grid_resolution=R,
            cache_path=os.path.join(cache_dir, f"arbor_overlap_R{R}.pt"),
            n_workers=n_workers,
        )


def task_12_morpho_features_varlen(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Build 25D morpho features in varlen-sorted neuron order.

    The varlen BFS cache sorts neurons by sequence length. Morpho features
    must be in the same order for baselines to work correctly.
    """
    from connectoformer.data import build_branch_sequences_varlen

    cache_path = os.path.join(cache_dir, "morpho_summary_features_varlen_sorted.pt")
    desc = "Morpho features (varlen-sorted)"
    print(f"\n[Task 12] {desc}")
    if _skip_if_exists(cache_path, desc, force=force):
        return

    # Load varlen cache to get sort order.
    varlen_cache_path = os.path.join(
        cache_dir, "morpho_branch_sequences_varlen_max32768_F18_bfs.pt")
    if not os.path.exists(varlen_cache_path):
        print(f"  WARNING: Varlen BFS cache not found at {varlen_cache_path}")
        print(f"  Run task 9 first.")
        return

    print(f"  Loading varlen cache for sort order...")
    varlen_cache = torch.load(varlen_cache_path, map_location="cpu", weights_only=False)
    sort_idx = torch.argsort(varlen_cache["seq_lengths"]).long().cpu().tolist()
    sorted_neuron_ids = [neuron_ids[i] for i in sort_idx]

    # Build morpho features in sorted order.
    from connectoformer.baselines import extract_morpho_features
    print(f"  Extracting 25D morpho features for {len(sorted_neuron_ids):,} neurons (sorted)...")
    features = extract_morpho_features(
        neuron_ids=sorted_neuron_ids,
        swc_dir=swc_dir,
        cache_path=cache_path,
        n_workers=n_workers,
    )
    print(f"  Saved: {cache_path} (shape={features.shape})")


def _sort_varlen_cache(varlen_cache: dict, neuron_ids: list[int]) -> tuple[dict, list[int]]:
    """Reorder a raw varlen cache into training/eval varlen order."""
    sort_idx = torch.argsort(varlen_cache["seq_lengths"]).long().cpu().tolist()
    sorted_neuron_ids = [neuron_ids[i] for i in sort_idx]
    sorted_cache = {
        "node_features_list": [varlen_cache["node_features_list"][i] for i in sort_idx],
        "seq_lengths": varlen_cache["seq_lengths"][sort_idx].clone(),
        "cable_lengths": varlen_cache["cable_lengths"][sort_idx].clone(),
        "path_depths_list": [varlen_cache["path_depths_list"][i] for i in sort_idx],
        "path_child_indices_list": [
            varlen_cache["path_child_indices_list"][i] for i in sort_idx
        ],
        "parent_token_idx_list": [
            varlen_cache["parent_token_idx_list"][i] for i in sort_idx
        ],
    }
    if varlen_cache.get("token_type_list") is not None:
        sorted_cache["token_type_list"] = [
            varlen_cache["token_type_list"][i] for i in sort_idx
        ]
    if varlen_cache.get("summary_anchor_segment_idx_list") is not None:
        sorted_cache["summary_anchor_segment_idx_list"] = [
            varlen_cache["summary_anchor_segment_idx_list"][i] for i in sort_idx
        ]
    if varlen_cache.get("summary_level_list") is not None:
        sorted_cache["summary_level_list"] = [
            varlen_cache["summary_level_list"][i] for i in sort_idx
        ]
    return sorted_cache, sorted_neuron_ids


def task_13_branch_prune_robustness(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Build cached branch-prune perturbation views for robustness eval."""
    max_seg, feat_dim = 32768, 18
    print(f"\n[Task 13] Branch-prune robustness caches")
    print(f"  Levels: {', '.join(f'{l:.0%}' for l in BRANCH_PRUNE_CACHE_LEVELS)}")

    # Build caches for both H=0 (no hierarchical) and H=16 source datasets.
    hier_variants = [0, 16]

    for hier_tokens in hier_variants:
        hier_suffix = f"_H{hier_tokens}" if hier_tokens > 0 else ""
        for traversal_order in ("dfs", "bfs"):
            src_path = os.path.join(
                cache_dir,
                f"morpho_branch_sequences_varlen_max{max_seg}_F{feat_dim}{hier_suffix}_{traversal_order}.pt",
            )
            if not os.path.exists(src_path):
                if hier_tokens == 0:
                    print(f"  {traversal_order.upper()}: source cache missing at {src_path}")
                continue

            print(f"  {traversal_order.upper()} H={hier_tokens}: loading varlen cache...")
            varlen_cache = torch.load(src_path, map_location="cpu", weights_only=False)
            sorted_cache, sorted_neuron_ids = _sort_varlen_cache(varlen_cache, neuron_ids)

            for level in BRANCH_PRUNE_CACHE_LEVELS:
                out_path = get_branch_prune_cache_path(
                    cache_dir=cache_dir,
                    level=level,
                    traversal_order=traversal_order,
                    max_segments=max_seg,
                    branch_feat_dim=feat_dim,
                    seed=42,
                    hierarchical_summary_tokens=hier_tokens,
                    )
                desc = f"Branch-prune cache {traversal_order} H={hier_tokens} {level:.0%}"
                if _skip_if_exists(out_path, desc, force=force):
                    continue

                t1 = time.time()
                cache = build_branch_prune_varlen_cache(
                    sorted_cache,
                    sorted_neuron_ids,
                    frac=level,
                    seed=42,
                )
                cache.update({
                    "traversal_order": traversal_order,
                    "max_segments": max_seg,
                    "branch_feat_dim": feat_dim,
                    "sorted_by_length": True,
                    "hierarchical_summary_tokens": hier_tokens,
                })
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                torch.save(cache, out_path)
                print(
                    f"    Saved {os.path.basename(out_path)} "
                    f"(removed={cache['actual_removed_frac']:.1%}, {time.time() - t1:.1f}s)"
                )


def task_14_gap_error_robustness(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Build cached gap/split perturbation views for robustness eval."""
    max_seg, feat_dim = 32768, 18
    print(f"\n[Task 14] Gap-error robustness caches")
    print(f"  Levels: {', '.join(f'{l:.0%}' for l in GAP_ERROR_CACHE_LEVELS)}")

    hier_variants = [0, 16]

    for hier_tokens in hier_variants:
        hier_suffix = f"_H{hier_tokens}" if hier_tokens > 0 else ""
        for traversal_order in ("dfs", "bfs"):
            src_path = os.path.join(
                cache_dir,
                f"morpho_branch_sequences_varlen_max{max_seg}_F{feat_dim}{hier_suffix}_{traversal_order}.pt",
            )
            if not os.path.exists(src_path):
                if hier_tokens == 0:
                    print(f"  {traversal_order.upper()}: source cache missing at {src_path}")
                continue

            print(f"  {traversal_order.upper()} H={hier_tokens}: loading varlen cache...")
            varlen_cache = torch.load(src_path, map_location="cpu", weights_only=False)
            sorted_cache, sorted_neuron_ids = _sort_varlen_cache(varlen_cache, neuron_ids)

            for level in GAP_ERROR_CACHE_LEVELS:
                out_path = get_gap_error_cache_path(
                    cache_dir=cache_dir,
                    level=level,
                    traversal_order=traversal_order,
                    max_segments=max_seg,
                    branch_feat_dim=feat_dim,
                    seed=42,
                    hierarchical_summary_tokens=hier_tokens,
                )
                desc = f"Gap-error cache {traversal_order} H={hier_tokens} {level:.0%}"
                if _skip_if_exists(out_path, desc, force=force):
                    continue

                t1 = time.time()
                cache = build_gap_error_varlen_cache(
                    sorted_cache,
                    sorted_neuron_ids,
                    frac=level,
                    seed=42,
                )
                cache.update({
                    "traversal_order": traversal_order,
                    "max_segments": max_seg,
                    "branch_feat_dim": feat_dim,
                    "sorted_by_length": True,
                    "hierarchical_summary_tokens": hier_tokens,
                })
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                torch.save(cache, out_path)
                print(
                    f"    Saved {os.path.basename(out_path)} "
                    f"(orphaned={cache['actual_orphan_frac']:.1%}, {time.time() - t1:.1f}s)"
                )


def task_15_hierarchical_varlen_branch_f18(neuron_ids, swc_dir, cache_dir, n_workers, force=False):
    """Build hierarchical varlen branch caches with subtree-summary tokens."""
    from connectoformer.data import build_branch_sequences_varlen

    max_seg, feat_dim = 32768, 18
    summary_tokens = 16
    print(f"\n[Task 15] Hierarchical varlen branch caches")
    print(f"  Summary tokens: {summary_tokens}")

    for traversal_order in ("dfs", "bfs"):
        cache_path = os.path.join(
            cache_dir,
            f"morpho_branch_sequences_varlen_max{max_seg}"
            f"_F{feat_dim}_H{summary_tokens}_{traversal_order}.pt",
        )
        desc = f"Hierarchical varlen branch F{feat_dim} {traversal_order.upper()}"
        if _skip_if_exists(cache_path, desc, force=force):
            continue

        print(
            f"  Building hierarchical varlen branch sequences "
            f"(max={max_seg}, F={feat_dim}, H={summary_tokens}, order={traversal_order})..."
        )
        build_branch_sequences_varlen(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            max_segments=max_seg,
            branch_feat_dim=feat_dim,
            cache_path=cache_path,
            n_workers=n_workers,
            traversal_order=traversal_order,
            hierarchical_summary_tokens=summary_tokens,
        )


TASKS = {
    0: ("Node F15", task_0_node_f15),
    1: ("Branch F15", task_1_branch_f15),
    2: ("Branch F18", task_2_branch_f18),
    5: ("Synapse caches", task_5_synapse_caches),
    6: ("Varlen branch F18 max32768", task_6_varlen_branch_f18),
    7: ("Branch F15 BFS", task_7_branch_f15_bfs),
    8: ("Branch F18 BFS", task_8_branch_f18_bfs),
    9: ("Varlen branch F18 BFS max32768", task_9_varlen_branch_f18_bfs),
    10: ("Startup caches", task_10_startup_caches),
    12: ("Morpho features (varlen-sorted)", task_12_morpho_features_varlen),
    13: ("Branch-prune robustness caches", task_13_branch_prune_robustness),
    14: ("Gap-error robustness caches", task_14_gap_error_robustness),
    15: ("Hierarchical varlen branch F18", task_15_hierarchical_varlen_branch_f18),
}


def main():
    parser = argparse.ArgumentParser(description="Precompute morpho encoder caches")
    parser.add_argument("--task", type=int, default=None,
                        help=f"Task index, one of {sorted(TASKS)} (default: run all). "
                             "Auto-reads SLURM_ARRAY_TASK_ID if set.")
    parser.add_argument("--force", action="store_true",
                        help="Force rebuild even if cache exists.")
    parser.add_argument("--dataset", default="flywire",
                        choices=("flywire", "malecns"),
                        help="Which dataset to precompute against. Default "
                             "is flywire (existing behavior unchanged); set "
                             "to 'malecns' to point at a neuPrint-style "
                             "export under --data-dir.")
    parser.add_argument("--data-dir", default=None,
                        help="Override dataset root (default: FLYWIRE_DATA_DIR "
                             "for flywire, MALECNS_DATA_DIR for malecns; see "
                             "connectoformer/paths.py).")
    args = parser.parse_args()

    # Auto-detect SLURM array task ID.
    task_id = args.task
    if task_id is None:
        slurm_task = os.environ.get("SLURM_ARRAY_TASK_ID")
        if slurm_task is not None:
            task_id = int(slurm_task)

    t0 = time.time()
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))

    # Load neuron IDs and resolve dataset paths.
    if args.dataset == "flywire":
        neuron_ids = _load_neuron_ids()
        data_dir = args.data_dir or str(FLYWIRE_DATA_DIR)
        swc_dir = os.path.join(data_dir, "sk_lod1_783_healed")
        cache_dir = data_dir
    elif args.dataset == "malecns":
        data_dir = args.data_dir or str(MALECNS_DATA_DIR)
        neuron_ids = _load_neuron_ids_malecns(data_dir)
        swc_dir = os.path.join(data_dir, "sk_lod1")
        cache_dir = data_dir
    else:
        raise ValueError(f"Unknown --dataset: {args.dataset!r}")

    print(f"  Dataset: {args.dataset}")
    print(f"  Workers: {n_workers}")
    print(f"  SWC dir: {swc_dir}")
    print(f"  Cache dir: {cache_dir}")
    if args.force:
        print(f"  FORCE rebuild enabled")

    if task_id is not None:
        # Run single task.
        if task_id not in TASKS:
            print(f"ERROR: --task must be one of {sorted(TASKS)}, got {task_id}")
            sys.exit(1)
        name, fn = TASKS[task_id]
        print(f"\n{'='*50}")
        print(f"Running task {task_id}: {name}")
        print(f"{'='*50}")
        fn(neuron_ids, swc_dir, cache_dir, n_workers, force=args.force)
    else:
        # Run all tasks sequentially, dependencies first.
        print(f"\nRunning all {len(TASKS)} tasks sequentially...")
        for i in RUN_ALL_ORDER:
            name, fn = TASKS[i]
            print(f"\n{'='*50}")
            print(f"Task {i}/{N_TASKS}: {name}")
            print(f"{'='*50}")
            fn(neuron_ids, swc_dir, cache_dir, n_workers, force=args.force)

    total = time.time() - t0
    print(f"\nCompleted in {total:.1f}s")


if __name__ == "__main__":
    main()
