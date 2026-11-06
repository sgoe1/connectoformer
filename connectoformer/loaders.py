"""
Data loaders for FlyWire connectome data.
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List, Set, Dict, Tuple

from connectoformer.paths import FLYWIRE_FILES


STARTUP_CACHE_FILES = {
    "coordinates": "coordinates_numeric.pt",
    "weak_connections": "weak_connections_1_4_common.pt",
    "eval_metadata": "eval_metadata_common.pt",
    "skeleton_knn": "skeleton_knn_K64.pt",
}


def get_startup_cache_paths(cache_dir: Optional[str] = None) -> Dict[str, Path]:
    """Return standard startup-cache paths for morpho encoder jobs."""
    base = Path(cache_dir) if cache_dir else FLYWIRE_FILES["coordinates"].parent
    return {
        key: base / filename
        for key, filename in STARTUP_CACHE_FILES.items()
    }


def build_coordinate_cache(
    cache_path: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Build numeric root_id -> xyz cache for FlyWire coordinates."""
    cache_file = Path(cache_path) if cache_path else get_startup_cache_paths()["coordinates"]
    if cache_file.exists() and not force:
        print(f"  Coordinate cache exists: {cache_file}")
        return cache_file

    print("Building numeric coordinate cache...")
    df = pd.read_csv(FLYWIRE_FILES["coordinates"], usecols=["root_id", "position"])
    coords = (
        df["position"]
        .str.strip("[]")
        .str.split(expand=True)
        .astype(np.float32)
    )
    coords.columns = ["x", "y", "z"]
    df = pd.concat([df[["root_id"]], coords], axis=1)
    coord_df = df.groupby("root_id")[["x", "y", "z"]].mean().sort_index()

    cache = {
        "root_ids": torch.from_numpy(coord_df.index.to_numpy(dtype=np.int64)),
        "coords": torch.from_numpy(coord_df[["x", "y", "z"]].to_numpy(dtype=np.float32)),
        "cache_version": 1,
    }
    torch.save(cache, cache_file)
    print(f"  Saved coordinate cache to {cache_file}")
    return cache_file


def build_weak_connections_cache(
    neuron_ids: List[int],
    cache_path: Optional[str] = None,
    min_syn: int = 1,
    max_syn: int = 4,
    force: bool = False,
) -> Path:
    """Build weak-connection cache in a stable neuron-id index space."""
    cache_file = Path(cache_path) if cache_path else get_startup_cache_paths()["weak_connections"]
    if cache_file.exists() and not force:
        print(f"  Weak-connection cache exists: {cache_file}")
        return cache_file

    print(f"Building weak-connection cache ({min_syn}-{max_syn} synapses)...")
    neuron_ids_arr = np.asarray(sorted(neuron_ids), dtype=np.int64)
    neuron_id_set = set(neuron_ids_arr.tolist())
    M = len(neuron_ids_arr)

    full_df = pd.read_csv(
        FLYWIRE_FILES["connections_full"],
        usecols=["pre_root_id", "post_root_id", "syn_count"],
    )
    mask = (full_df["syn_count"] >= min_syn) & (full_df["syn_count"] <= max_syn)
    weak_df = full_df.loc[mask]
    keep = (
        weak_df["pre_root_id"].isin(neuron_id_set)
        & weak_df["post_root_id"].isin(neuron_id_set)
    )
    weak_df = weak_df.loc[keep, ["pre_root_id", "post_root_id"]]

    pre_root = weak_df["pre_root_id"].to_numpy(dtype=np.int64)
    post_root = weak_df["post_root_id"].to_numpy(dtype=np.int64)
    pre_idx = np.searchsorted(neuron_ids_arr, pre_root).astype(np.int64)
    post_idx = np.searchsorted(neuron_ids_arr, post_root).astype(np.int64)

    directed_keys = np.unique(pre_idx * M + post_idx)
    pre_idx = (directed_keys // M).astype(np.int32)
    post_idx = (directed_keys % M).astype(np.int32)

    cache = {
        "neuron_ids": torch.from_numpy(neuron_ids_arr),
        "pre_idx": torch.from_numpy(pre_idx),
        "post_idx": torch.from_numpy(post_idx),
        "min_syn": int(min_syn),
        "max_syn": int(max_syn),
        "cache_version": 1,
    }
    torch.save(cache, cache_file)
    print(f"  Saved weak-connection cache to {cache_file}")
    return cache_file


def build_eval_metadata_cache(
    neuron_ids: List[int],
    cache_path: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Build eval-only metadata cache aligned to a stable neuron-id order."""
    cache_file = Path(cache_path) if cache_path else get_startup_cache_paths()["eval_metadata"]
    if cache_file.exists() and not force:
        print(f"  Eval metadata cache exists: {cache_file}")
        return cache_file

    print("Building eval metadata cache...")
    neuron_ids_arr = np.asarray(sorted(neuron_ids), dtype=np.int64)
    neuron_id_set = set(neuron_ids_arr.tolist())
    M = len(neuron_ids_arr)

    cell_type_ids = np.full(M, -1, dtype=np.int32)
    cell_types_df = pd.read_csv(
        FLYWIRE_FILES["cell_types"],
        usecols=["root_id", "primary_type"],
    )
    cell_types_df = cell_types_df[
        cell_types_df["root_id"].isin(neuron_id_set)
        & cell_types_df["primary_type"].notna()
    ].copy()
    cell_types_df["primary_type"] = cell_types_df["primary_type"].astype(str).str.strip()
    cell_types_df = cell_types_df[cell_types_df["primary_type"] != ""]
    unique_types = sorted(cell_types_df["primary_type"].unique().tolist())
    type_to_id = {name: i for i, name in enumerate(unique_types)}
    if len(cell_types_df) > 0:
        pos = np.searchsorted(
            neuron_ids_arr,
            cell_types_df["root_id"].to_numpy(dtype=np.int64),
        )
        cell_type_ids[pos] = np.asarray(
            [type_to_id[name] for name in cell_types_df["primary_type"].tolist()],
            dtype=np.int32,
        )

    tag_names = [
        "reciprocal",
        "feedforward_loop_participant",
        "rich_club",
        "3_cycle_participant",
    ]
    tag_matrix = np.zeros((M, len(tag_names)), dtype=bool)
    tag_df = pd.read_csv(
        FLYWIRE_FILES["connectivity_tags"],
        usecols=["root_id", "connectivity_tag"],
    )
    tag_df = tag_df[tag_df["root_id"].isin(neuron_id_set)]
    if len(tag_df) > 0:
        pos = np.searchsorted(
            neuron_ids_arr,
            tag_df["root_id"].to_numpy(dtype=np.int64),
        )
        tag_strs = tag_df["connectivity_tag"].fillna("").astype(str).tolist()
        for row_idx, tags_raw in enumerate(tag_strs):
            tags = {t.strip() for t in tags_raw.replace('"', '').split(",")}
            for j, name in enumerate(tag_names):
                if name in tags:
                    tag_matrix[pos[row_idx], j] = True

    flow_map = {"intrinsic": 0, "afferent": 1, "efferent": 2}
    flow_labels = np.full(M, -1, dtype=np.int16)
    cls_df = pd.read_csv(
        FLYWIRE_FILES["classification"],
        usecols=["root_id", "flow"],
    )
    cls_df = cls_df[cls_df["root_id"].isin(neuron_id_set) & cls_df["flow"].notna()]
    if len(cls_df) > 0:
        pos = np.searchsorted(
            neuron_ids_arr,
            cls_df["root_id"].to_numpy(dtype=np.int64),
        )
        flows = cls_df["flow"].astype(str).str.strip().tolist()
        vals = np.asarray([flow_map.get(flow, -1) for flow in flows], dtype=np.int16)
        flow_labels[pos] = vals

    cache = {
        "neuron_ids": torch.from_numpy(neuron_ids_arr),
        "cell_type_ids": torch.from_numpy(cell_type_ids),
        "cell_type_names": unique_types,
        "tag_matrix": torch.from_numpy(tag_matrix),
        "tag_names": tag_names,
        "flow_labels": torch.from_numpy(flow_labels),
        "cache_version": 1,
    }
    torch.save(cache, cache_file)
    print(f"  Saved eval metadata cache to {cache_file}")
    return cache_file


def load_weak_connection_cache(cache_path: Optional[str] = None) -> Optional[dict]:
    """Load weak-connection startup cache if it exists."""
    cache_file = Path(cache_path) if cache_path else get_startup_cache_paths()["weak_connections"]
    if not cache_file.exists():
        return None
    return torch.load(cache_file, map_location="cpu", weights_only=False)


def load_eval_metadata_cache(cache_path: Optional[str] = None) -> Optional[dict]:
    """Load eval metadata startup cache if it exists."""
    cache_file = Path(cache_path) if cache_path else get_startup_cache_paths()["eval_metadata"]
    if not cache_file.exists():
        return None
    return torch.load(cache_file, map_location="cpu", weights_only=False)


def load_connections(
    use_threshold: bool = True,
    neuropils: Optional[List[str]] = None,
    neuron_ids: Optional[Set[int]] = None,
) -> pd.DataFrame:
    """
    Load synaptic connection data from FlyWire.

    Parameters
    ----------
    use_threshold : bool
        If True, use filtered connections (recommended). If False, use all connections.
    neuropils : list of str, optional
        Filter to specific neuropil regions (e.g., ['ME_R', 'LO_R', 'LOP_R'])
    neuron_ids : set of int, optional
        Filter to specific neuron root_ids

    Returns
    -------
    pd.DataFrame
        Columns: pre_root_id, post_root_id, neuropil, syn_count, nt_type
    """
    file_key = "connections" if use_threshold else "connections_full"
    filepath = FLYWIRE_FILES[file_key]

    # Try cached parquet first (5x faster than CSV).
    parquet_path = filepath.with_suffix(".parquet")
    if parquet_path.exists():
        print(f"Loading connections from {parquet_path.name} (cached)...")
        df = pd.read_parquet(parquet_path)
    else:
        print(f"Loading connections from {filepath.name}...")
        df = pd.read_csv(filepath)
        # Cache as parquet for next time.
        try:
            df.to_parquet(parquet_path, index=False)
            print(f"  Cached to {parquet_path.name}")
        except Exception:
            pass  # read-only filesystem, skip caching

    # Filter by neuropil if specified
    if neuropils is not None:
        df = df[df["neuropil"].isin(neuropils)]

    # Filter by neuron IDs if specified
    if neuron_ids is not None:
        df = df[
            df["pre_root_id"].isin(neuron_ids) |
            df["post_root_id"].isin(neuron_ids)
        ]

    print(f"Loaded {len(df):,} connections")
    return df


def load_coordinates() -> pd.DataFrame:
    """
    Load neuron 3D coordinates.

    Returns
    -------
    pd.DataFrame
        Columns: root_id, position (as [x,y,z]), supervoxel_id
    """
    print("Loading coordinates...")
    df = pd.read_csv(FLYWIRE_FILES["coordinates"])
    print(f"Loaded coordinates for {len(df):,} entries")
    return df


def load_neuron_coordinates(neuron_ids: Optional[Set[int]] = None) -> pd.DataFrame:
    """
    Load 3D coordinates for neurons.

    Some neurons have multiple marked positions; we take the mean.

    Parameters
    ----------
    neuron_ids : set of int, optional
        Filter to specific neurons

    Returns
    -------
    pd.DataFrame
        Columns: x, y, z (in nanometers), indexed by root_id
    """
    print("Loading neuron coordinates...")
    cache_path = get_startup_cache_paths()["coordinates"]
    if cache_path.exists():
        print(f"  Loading cached numeric coordinates from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        root_ids = cached["root_ids"].cpu().numpy()
        coords = cached["coords"].cpu().numpy()
        coord_df = pd.DataFrame(coords, index=root_ids, columns=["x", "y", "z"])
    else:
        df = pd.read_csv(FLYWIRE_FILES["coordinates"], usecols=["root_id", "position"])
        coords = (
            df["position"]
            .str.strip("[]")
            .str.split(expand=True)
            .astype(np.float32)
        )
        coords.columns = ["x", "y", "z"]
        df = pd.concat([df[["root_id"]], coords], axis=1)
        coord_df = df.groupby("root_id")[["x", "y", "z"]].mean()

    if neuron_ids is not None:
        valid_ids = set(coord_df.index) & neuron_ids
        coord_df = coord_df.loc[sorted(valid_ids)]

    print(f"  Loaded coordinates for {len(coord_df):,} neurons")
    return coord_df


def load_connectivity_tags(neuron_ids: Optional[Set[int]] = None) -> pd.DataFrame:
    """
    Load connectivity tags for neurons.

    Tags include: rich_club, reciprocal, feedforward_loop_participant,
    3_cycle_participant, broadcaster, integrator, attractor, repeller, etc.

    Parameters
    ----------
    neuron_ids : set of int, optional
        Filter to specific neurons

    Returns
    -------
    pd.DataFrame
        Boolean columns for each tag, indexed by root_id
    """
    print("Loading connectivity tags...")
    df = pd.read_csv(FLYWIRE_FILES["connectivity_tags"])

    # Parse tags (comma-separated, may have quotes)
    def parse_tags(tag_str):
        if pd.isna(tag_str):
            return []
        # Remove quotes and split by comma
        cleaned = tag_str.replace('"', '').strip()
        if not cleaned:
            return []
        return [t.strip() for t in cleaned.split(",")]

    df["tags_list"] = df["connectivity_tag"].apply(parse_tags)

    # Get all unique tags
    all_tags = set()
    for tags in df["tags_list"]:
        all_tags.update(tags)
    all_tags.discard("")

    # Create boolean columns for each tag
    tag_df = pd.DataFrame(index=df["root_id"])
    for tag in sorted(all_tags):
        tag_df[f"tag_{tag}"] = df["tags_list"].apply(lambda x: tag in x).values

    tag_df = tag_df.reset_index().set_index("root_id")

    if neuron_ids is not None:
        valid_ids = set(tag_df.index) & neuron_ids
        tag_df = tag_df.loc[sorted(valid_ids)]

    print(f"  Loaded {len(all_tags)} tag types for {len(tag_df):,} neurons")
    return tag_df


def load_weak_connections(
    neuron_ids: Optional[Set[int]] = None,
    min_syn: int = 1,
    max_syn: int = 4,
) -> Set[Tuple[int, int]]:
    """
    Load weak connection pairs (1-4 synapses) that didn't pass the 5+ threshold.

    These are biologically meaningful "almost connections" that make excellent
    hard negatives for training. They represent cases where neurons attempted
    to form synapses but didn't establish strong functional connections.

    Parameters
    ----------
    neuron_ids : set of int, optional
        Only return pairs involving these neurons. If None, returns all.
    min_syn : int
        Minimum synapse count (inclusive)
    max_syn : int
        Maximum synapse count (inclusive)

    Returns
    -------
    set of tuple
        Set of (pre_root_id, post_root_id) tuples for weak connections
    """
    print(f"Loading weak connections ({min_syn}-{max_syn} synapses)...")

    cache = load_weak_connection_cache()
    if cache is not None:
        print("  Loading cached weak connections...")
        cache_root_ids = cache["neuron_ids"].cpu().numpy()
        pre_idx = cache["pre_idx"].cpu().numpy()
        post_idx = cache["post_idx"].cpu().numpy()
        pre_root = cache_root_ids[pre_idx]
        post_root = cache_root_ids[post_idx]

        if neuron_ids is not None:
            target_ids = np.asarray(sorted(neuron_ids), dtype=np.int64)
            keep = np.isin(pre_root, target_ids) & np.isin(post_root, target_ids)
            pre_root = pre_root[keep]
            post_root = post_root[keep]
            print(f"  After filtering to target neurons: {len(pre_root):,}")

        weak_pairs = set(zip(pre_root.tolist(), post_root.tolist()))
        print(f"  Unique weak pairs: {len(weak_pairs):,}")
        return weak_pairs

    # Load unfiltered connections (all synapses)
    full_df = pd.read_csv(
        FLYWIRE_FILES["connections_full"],
        usecols=["pre_root_id", "post_root_id", "syn_count"],
    )

    # Filter to weak connections (1-4 synapses)
    mask = (full_df["syn_count"] >= min_syn) & (full_df["syn_count"] <= max_syn)
    weak_df = full_df[mask]

    print(f"  Total weak connections: {len(weak_df):,}")

    # Filter by neuron IDs if specified
    if neuron_ids is not None:
        mask = (
            weak_df["pre_root_id"].isin(neuron_ids) &
            weak_df["post_root_id"].isin(neuron_ids)
        )
        weak_df = weak_df[mask]
        print(f"  After filtering to target neurons: {len(weak_df):,}")

    # Convert to set of tuples
    weak_pairs = set(zip(weak_df["pre_root_id"], weak_df["post_root_id"]))
    print(f"  Unique weak pairs: {len(weak_pairs):,}")

    return weak_pairs
