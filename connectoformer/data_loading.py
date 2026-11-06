"""Shared data loading for morpho encoder train/eval scripts.

Centralises the data loading logic shared by the training and evaluation
scripts, so this module is the single source of truth.

Usage from scripts:
    from connectoformer.data_loading import (
        load_config_file, build_config, load_data,
    )
"""

from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import torch

from connectoformer.config import MorphoEncoderConfig
from connectoformer.data import (
    MorphologyDataset,
    build_growth_ordered_sequences,
    build_branch_sequences,
    build_branch_sequences_varlen,
    generate_synthetic_sequences,
    generate_synthetic_branch_sequences,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shuffle_morphology(seq_data: dict, n_neurons: int, seed: int) -> None:
    """Shuffle skeleton-neuron assignment in-place (ablation).

    Permutes ALL morphology-derived fields with the same permutation.
    Identity fields (soma_positions, neuroblast_ids, etc.) are NOT shuffled
    — they stay matched to the original neuron.
    """
    rng = np.random.RandomState(seed + 1)
    perm = rng.permutation(n_neurons)
    # Core skeleton data.
    if seq_data.get("node_features") is not None:
        seq_data["node_features"] = seq_data["node_features"][perm]
    if seq_data.get("node_mask") is not None:
        seq_data["node_mask"] = seq_data["node_mask"][perm]
    for key in ("path_depths", "path_child_indices",
                "parent_token_idx", "cable_lengths",
                "seq_lengths", "morpho_features"):
        if seq_data.get(key) is not None:
            seq_data[key] = seq_data[key][perm]
    # Varlen lists.
    for key in ("node_features_list", "path_depths_list",
                "path_child_indices_list", "parent_token_idx_list",
                "token_type_list", "summary_anchor_segment_idx_list",
                "summary_level_list"):
        if key in seq_data and isinstance(seq_data[key], list):
            seq_data[key] = [seq_data[key][i] for i in perm]
    print("  Shuffled morphology (skeleton-neuron assignment randomized)")


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config_file(path: str) -> dict:
    """Load a Python config file and return uppercase variables as dict."""
    spec = importlib.util.spec_from_file_location("config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: getattr(mod, k) for k in dir(mod) if k.isupper()}


def _json_ready(obj):
    """Convert config values into JSON-serializable primitives."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.dtype):
        return str(obj)
    return str(obj)


def save_resolved_run_configs(
    output_dir: str,
    cfg: MorphoEncoderConfig,
    file_vals: dict,
    metadata: dict | None = None,
) -> None:
    """Persist the fully resolved model/file configs for reproducible eval.

    These files let future evals reconstruct the exact data-loading context
    even if the repo's default config files drift over time.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_cfg_path = os.path.join(output_dir, "resolved_model_config.json")
    file_cfg_path = os.path.join(output_dir, "resolved_file_config.json")
    manifest_path = os.path.join(output_dir, "run_manifest.json")

    with open(model_cfg_path, "w", encoding="utf-8") as f:
        json.dump(_json_ready(vars(cfg)), f, indent=2, sort_keys=True)
    with open(file_cfg_path, "w", encoding="utf-8") as f:
        json.dump(_json_ready(file_vals), f, indent=2, sort_keys=True)
    if metadata is not None:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(_json_ready(metadata), f, indent=2, sort_keys=True)


def load_resolved_run_configs(
    run_dir: str,
    fallback_config_path: str | None = None,
) -> tuple[dict, dict]:
    """Load resolved run configs from a run directory.

    Returns:
        (model_cfg_dict, file_vals_dict)
    """
    model_cfg = {}
    file_vals = (
        load_config_file(fallback_config_path)
        if fallback_config_path else {}
    )

    model_cfg_path = os.path.join(run_dir, "resolved_model_config.json")
    file_cfg_path = os.path.join(run_dir, "resolved_file_config.json")

    if os.path.exists(model_cfg_path):
        with open(model_cfg_path, "r", encoding="utf-8") as f:
            model_cfg = json.load(f)
    if os.path.exists(file_cfg_path):
        with open(file_cfg_path, "r", encoding="utf-8") as f:
            file_vals.update(json.load(f))

    return model_cfg, file_vals


def build_config(config_path: str) -> tuple:
    """Build MorphoEncoderConfig from a config file.

    Returns:
        (cfg, file_vals) — config object and raw uppercase dict.
    """
    file_vals = {}
    if config_path:
        file_vals = load_config_file(config_path)

    kwargs = {}
    for field_name in MorphoEncoderConfig.__dataclass_fields__:
        upper = field_name.upper()
        if upper in file_vals:
            kwargs[field_name] = file_vals[upper]

    return MorphoEncoderConfig(**kwargs), file_vals


# ---------------------------------------------------------------------------
# Morpho features (shared by baselines + Transformer)
# ---------------------------------------------------------------------------

_MORPHO_BASELINE_MODES = frozenset({
    "mlp_morpho", "mlp_morpho_global", "mlp_morpho_nospatial",
    "mlp_token_stats_morpho",
})


def _load_morpho_features(
    cfg: MorphoEncoderConfig,
    dataset,
    neuron_ids: list,
    use_real_data: bool,
    output_dir: str = "",
    normalization_indices=None,
) -> None:
    """Load 25D morpho summary features onto dataset.morpho_features.

    Handles varlen-sorted cache path and shuffle permutation.
    Mutates dataset.morpho_features in-place.
    """
    from connectoformer.baselines import extract_morpho_features

    if use_real_data:
        from connectoformer.paths import FLYWIRE_DATA_DIR
        swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
        cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
    else:
        swc_dir = cfg.swc_dir or ""
        cache_dir = output_dir

    cache_path = (os.path.join(cache_dir, "morpho_summary_features.pt")
                  if cache_dir else None)
    # Use a separate cache for varlen-sorted neuron order.
    sort_idx = getattr(dataset, '_varlen_sort_indices', None)
    if sort_idx is not None and cache_path:
        suffix = "_varlen_sorted"
        if getattr(cfg, "hierarchical_summary_tokens", 0) > 0:
            suffix += f"_H{cfg.hierarchical_summary_tokens}"
        cache_path = cache_path.replace('.pt', f'{suffix}.pt')

    dataset.morpho_features = extract_morpho_features(
        neuron_ids=neuron_ids,
        swc_dir=swc_dir,
        cache_path=cache_path,
        k_visible=cfg.k_visible,
        normalization_indices=normalization_indices,
    )

    if cfg.shuffle_morphology:
        perm = np.random.RandomState(cfg.random_seed + 1).permutation(
            len(dataset.morpho_features))
        dataset.morpho_features = dataset.morpho_features[perm]
        print("  Shuffled morpho_features (same permutation as skeleton tokens)")


# ---------------------------------------------------------------------------
# Unified experiment preparation
# ---------------------------------------------------------------------------

def prepare_experiment(
    cfg: MorphoEncoderConfig,
    file_vals: dict,
    output_dir: str = "",
) -> dict:
    """Load dataset with all transforms applied — single entry point for all models.

    Calls load_data() then applies:
    1. strip_spatial (if cfg.strip_node_spatial)
    2. truncate (if cfg.k_visible > 0)
    3. morpho_features loading (if needed by baseline or Transformer)

    Returns dict with same keys as load_data().
    """
    use_real_data = file_vals.get("USE_REAL_DATA", False)
    data = load_data(cfg, file_vals)

    dataset = data["dataset"]

    # Shared transforms.
    if cfg.strip_node_spatial:
        dataset.strip_spatial()
        print("  Stripped rel_pos (cols 0-2) AND abs pos (cols 15-17) from node features")
    elif cfg.strip_node_abs_position:
        dataset.strip_abs_position()
        print("  Stripped abs pos (cols 15-17) from node features "
              "(local directions retained)")

    if cfg.k_visible > 0:
        dataset.truncate(cfg.k_visible)
        print(f"  Truncated skeletons to k_visible={cfg.k_visible} nodes")

    # Morpho features (needed by morpho baselines and Transformer morpho conditioning).
    # (The synthetic-data path provides its own features.)
    needs_morpho = (
        (cfg.baseline_mode in _MORPHO_BASELINE_MODES or cfg.include_morpho_summary)
        and dataset.morpho_features is None
    )
    if needs_morpho:
        neuron_ids = data.get("neuron_ids", [])
        norm_indices = getattr(data.get("conn_target"), "_train_neuron_indices", None)
        _load_morpho_features(
            cfg,
            dataset,
            neuron_ids,
            use_real_data,
            output_dir,
            normalization_indices=norm_indices,
        )

    return data


# ---------------------------------------------------------------------------
# Shared data loading
# ---------------------------------------------------------------------------

def load_data(cfg: MorphoEncoderConfig, file_vals: dict) -> dict:
    """Load dataset and connectivity target from config.

    Returns dict with keys:
        dataset: MorphologyDataset
        conn_target: connectivity target object
        n_neuroblasts: int
        neuron_ids: list[int]  (real data only)
        soma_positions_raw: (M, 3) Tensor in physical nm  (real data only)
    """
    use_real_data = file_vals.get("USE_REAL_DATA", False)
    if use_real_data:
        return _load_real_data(cfg, file_vals)
    else:
        return _load_synthetic_data(cfg, file_vals)


def _load_real_data(cfg: MorphoEncoderConfig, file_vals: dict) -> dict:
    """Load real FlyWire data for morphology encoder."""
    import pandas as pd
    from connectoformer.paths import FLYWIRE_FILES, FLYWIRE_DATA_DIR
    from connectoformer.loaders import load_neuron_coordinates, load_connections
    from connectoformer.neuroblast import _build_neuroblast_assignments
    from connectoformer.conn_target import FlyWireConnectivityTarget

    # 1. Load neuron coordinates.
    print("Loading FlyWire neuron coordinates...")
    coord_df = load_neuron_coordinates()

    # 2. Load connections.
    print("Loading FlyWire connections...")
    conn_df = load_connections(use_threshold=True)

    # 3. Intersection.
    conn_rids = set(conn_df["pre_root_id"]) | set(conn_df["post_root_id"])
    coord_rids = set(coord_df.index)
    common_rids = coord_rids & conn_rids
    neuron_ids = sorted(common_rids)

    # Optional subsetting for local testing.
    n_neurons_cap = int(file_vals.get("N_NEURONS", 0))
    if n_neurons_cap > 0 and n_neurons_cap < len(neuron_ids):
        rng = np.random.RandomState(cfg.random_seed)
        neuron_ids = sorted(
            rng.choice(neuron_ids, size=n_neurons_cap, replace=False).tolist()
        )
        print(f"  Subsetted to {n_neurons_cap:,} neurons (seed={cfg.random_seed})")

    M = len(neuron_ids)
    print(f"  Neurons: {M:,}")

    # Filter connections.
    rid_set = set(neuron_ids)
    conn_filtered = conn_df[
        conn_df["pre_root_id"].isin(rid_set)
        & conn_df["post_root_id"].isin(rid_set)
    ]

    # 4. Soma positions.
    soma_np = coord_df.loc[neuron_ids, ["x", "y", "z"]].values.astype(np.float32)
    soma_positions = torch.from_numpy(soma_np)

    # Normalize soma positions to [0, 1].
    bbox_min = soma_np.min(axis=0)
    bbox_max = soma_np.max(axis=0)
    extent = np.maximum(bbox_max - bbox_min, 1e-6)
    soma_norm = torch.from_numpy((soma_np - bbox_min) / extent)

    # 5. Neuroblast assignments.
    print("Building neuroblast assignments...")
    classification_df = pd.read_csv(FLYWIRE_FILES["classification"])
    neurons_df = pd.read_csv(FLYWIRE_FILES["neurons"])
    neuroblast_ids, n_neuroblasts, group_names = _build_neuroblast_assignments(
        neuron_ids, classification_df, neurons_df,
    )

    # 6. NT probabilities.
    nt_cols = ["da_avg", "ser_avg", "gaba_avg", "glut_avg", "ach_avg", "oct_avg"]
    neurons_indexed = neurons_df.set_index("root_id")
    nt_array = np.zeros((M, 6), dtype=np.float32)
    available_nt_cols = [c for c in nt_cols if c in neurons_indexed.columns]
    if available_nt_cols:
        nt_df = neurons_indexed.reindex(neuron_ids)[available_nt_cols].fillna(0.0)
        for j, col in enumerate(nt_cols):
            if col in nt_df.columns:
                nt_array[:, j] = nt_df[col].values.astype(np.float32)
    nt_probs = torch.from_numpy(nt_array)

    # 6b. Flow type (from classification_df).
    flow_ids = None
    if cfg.include_flow:
        flow_map = {"intrinsic": 0, "afferent": 1, "efferent": 2}
        cls_indexed = classification_df.set_index("root_id")
        flow_array = np.full(M, cfg.n_flow_classes - 1, dtype=np.int64)  # default=unknown
        for i, rid in enumerate(neuron_ids):
            if rid in cls_indexed.index:
                flow_val = cls_indexed.at[rid, "flow"]
                if isinstance(flow_val, str):
                    flow_array[i] = flow_map.get(flow_val.strip().lower(),
                                                  cfg.n_flow_classes - 1)
        flow_ids = torch.from_numpy(flow_array)
        n_per_class = {v: int((flow_array == k).sum()) for v, k in flow_map.items()}
        n_per_class["unknown"] = int((flow_array == cfg.n_flow_classes - 1).sum())
        print(f"  Flow types: {n_per_class}")

    # 6c. Connectivity tags.
    connectivity_tags = None
    if cfg.include_connectivity_tags:
        from connectoformer.loaders import load_connectivity_tags
        tag_df = load_connectivity_tags(neuron_ids=set(neuron_ids))
        # Build (M, n_tags) float tensor with stable column ordering.
        tag_cols = sorted(tag_df.columns)[:cfg.n_connectivity_tags]
        tag_array = np.zeros((M, cfg.n_connectivity_tags), dtype=np.float32)
        rid_to_idx = {rid: i for i, rid in enumerate(neuron_ids)}
        for rid in tag_df.index:
            if rid in rid_to_idx:
                idx = rid_to_idx[rid]
                for j, col in enumerate(tag_cols):
                    tag_array[idx, j] = float(tag_df.at[rid, col])
        connectivity_tags = torch.from_numpy(tag_array)
        print(f"  Connectivity tags: {len(tag_cols)} columns, "
              f"mean tags/neuron={tag_array.sum(1).mean():.1f}")

    # 7. Build growth-ordered sequences from SWC files.
    swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
    cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)

    motif_labels = None
    motif_metadata = None
    if cfg.conn_split_mode == "morphology_motif_kfold":
        from connectoformer.baselines import extract_morpho_features
        from connectoformer.group_splits import (
            load_or_build_morphology_motif_labels,
        )

        raw_feature_cache = os.path.join(
            cache_dir, "morpho_summary_features.pt")
        if not os.path.exists(raw_feature_cache):
            extract_morpho_features(
                neuron_ids=neuron_ids,
                swc_dir=swc_dir,
                cache_path=raw_feature_cache,
                n_workers=4,
            )
        motif_cache = os.path.join(
            cache_dir,
            "morphology_motif_labels_"
            f"K{cfg.motif_n_clusters}_seed{cfg.group_split_seed}.pt",
        )
        motif_labels, motif_metadata = (
            load_or_build_morphology_motif_labels(
                neuron_ids=neuron_ids,
                raw_feature_cache=raw_feature_cache,
                motif_cache=motif_cache,
                n_clusters=cfg.motif_n_clusters,
                seed=cfg.group_split_seed,
            )
        )
        print(
            "  Morphology motif groups: "
            f"{cfg.motif_n_clusters} clusters, "
            f"valid={int((motif_labels >= 0).sum()):,}, "
            f"missing={int((motif_labels < 0).sum()):,}"
        )

    varlen_data = None  # set when variable_length_branches is used

    if cfg.use_branch_tokens and cfg.variable_length_branches:
        # Variable-length branch sequences: skip FPS, store per-neuron lists.
        hier_suffix = (f"_H{cfg.hierarchical_summary_tokens}"
                       if cfg.hierarchical_summary_tokens > 0 else "")
        varlen_cache_path = os.path.join(
            cache_dir,
            f"morpho_branch_sequences_varlen_max{cfg.max_branch_segments}"
            f"_F{cfg.branch_feat_dim}{hier_suffix}_{cfg.traversal_order}.pt",
        )
        # If the exact cache doesn't exist but a wider one does (e.g. F18
        # when we need F15), load it and truncate features. Avoids reparsing
        # 139K SWC files just to drop 3 dimensions.
        _truncated_from_wider = False
        if not os.path.exists(varlen_cache_path) and cfg.branch_feat_dim < 18:
            f18_path = os.path.join(
                cache_dir,
                f"morpho_branch_sequences_varlen_max{cfg.max_branch_segments}"
                f"_F18{hier_suffix}_{cfg.traversal_order}.pt",
            )
            if os.path.exists(f18_path):
                print(f"  F{cfg.branch_feat_dim} cache not found, loading F18 "
                      f"and truncating to {cfg.branch_feat_dim}D...")
                varlen_data = torch.load(f18_path, map_location="cpu",
                                         weights_only=False)
                if (len(varlen_data["node_features_list"]) == len(neuron_ids)
                        and varlen_data.get("max_segments") == cfg.max_branch_segments):
                    varlen_data["node_features_list"] = [
                        f[:, :cfg.branch_feat_dim]
                        for f in varlen_data["node_features_list"]
                    ]
                    varlen_data["branch_feat_dim"] = cfg.branch_feat_dim
                    _truncated_from_wider = True
                    print(f"  Truncated {len(neuron_ids):,} neurons to "
                          f"{cfg.branch_feat_dim}D")

        if not _truncated_from_wider:
            print(f"Building variable-length branch sequences "
                  f"(max={cfg.max_branch_segments}, F={cfg.branch_feat_dim}, "
                  f"H={cfg.hierarchical_summary_tokens}, "
                  f"order={cfg.traversal_order})...")
            varlen_data = build_branch_sequences_varlen(
                neuron_ids=neuron_ids,
                swc_dir=swc_dir,
                max_segments=cfg.max_branch_segments,
                branch_feat_dim=cfg.branch_feat_dim,
                cache_path=varlen_cache_path,
                n_workers=4,
                traversal_order=cfg.traversal_order,
                hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
            )
        # In varlen mode the true morphology payload lives in varlen_data,
        # not in the placeholder seq_data built below.
        if cfg.shuffle_morphology:
            _shuffle_morphology(varlen_data, M, cfg.random_seed)
        # Build a placeholder seq_data with dummy tensors for MorphologyDataset.
        # Actual data is in varlen_data, applied via setup_varlen() below.
        seq_data = {
            "node_features": torch.zeros(M, 0, cfg.branch_feat_dim),
            "node_mask": torch.zeros(M, 0, dtype=torch.bool),
            "cable_lengths": varlen_data["cable_lengths"],
        }
    elif cfg.use_branch_tokens:
        cache_path = os.path.join(
            cache_dir,
            f"morpho_branch_sequences_K{cfg.k_branches}_F{cfg.branch_feat_dim}"
            f"_{cfg.traversal_order}.pt",
        )
        print(f"Building branch-segment sequences (K={cfg.k_branches}, "
              f"F={cfg.branch_feat_dim}, order={cfg.traversal_order})...")
        seq_data = build_branch_sequences(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            k_branches=cfg.k_branches,
            branch_feat_dim=cfg.branch_feat_dim,
            cache_path=cache_path,
            n_workers=4,
            traversal_order=cfg.traversal_order,
        )
    else:
        cache_path = os.path.join(
            cache_dir,
            f"morpho_sequences_K{cfg.k_nodes}_F{cfg.node_feat_dim}.pt",
        )
        print(f"Building growth-ordered sequences (K={cfg.k_nodes}, "
              f"F={cfg.node_feat_dim})...")
        seq_data = build_growth_ordered_sequences(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            k_nodes=cfg.k_nodes,
            cache_path=cache_path,
            n_workers=4,
            node_feat_dim=cfg.node_feat_dim,
        )

    # 7b. Shuffle morphology (break skeleton-neuron assignment).
    if cfg.shuffle_morphology and varlen_data is None:
        _shuffle_morphology(seq_data, M, cfg.random_seed)

    # 8. Build dataset.
    dataset = MorphologyDataset(
        node_features=seq_data["node_features"],
        node_mask=seq_data["node_mask"],
        cable_lengths=seq_data["cable_lengths"],
        neuroblast_ids=neuroblast_ids,
        nt_probs=nt_probs,
        soma_positions=soma_norm,
        path_depths=seq_data.get("path_depths"),
        path_child_indices=seq_data.get("path_child_indices"),
        flow_ids=flow_ids,
        connectivity_tags=connectivity_tags,
        parent_token_idx=seq_data.get("parent_token_idx"),
    )

    # 9b. Configure variable-length branch sequences.
    # Don't sort by length when morphology is shuffled — the sort groups
    # neurons with similar sequence lengths, partially undoing the shuffle.
    if varlen_data is not None:
        dataset.setup_varlen(varlen_data, sort_by_length=not cfg.shuffle_morphology)
        # Reorder neuron ids and raw soma positions to match sorted dataset order.
        if dataset._varlen_sort_indices is not None:
            sort_idx = dataset._varlen_sort_indices
            neuron_ids = [neuron_ids[i] for i in sort_idx]
            soma_positions = soma_positions[sort_idx]
            if motif_labels is not None:
                motif_labels = motif_labels[
                    sort_idx.detach().cpu().numpy().astype(np.int64)
                ]

    # 10. Build connectivity target once, in final neuron order.
    print("Building connectivity target...")
    neuron_labels = None
    if cfg.conn_split_mode in ("spatial", "spatial_inverse",
                               "spatial_inverse_bridgeval"):
        rid_to_idx = {rid: i for i, rid in enumerate(neuron_ids)}
        cls_indexed = classification_df.set_index("root_id")
        neuron_labels = {}
        for rid in neuron_ids:
            idx = rid_to_idx[rid]
            if rid in cls_indexed.index:
                sc = cls_indexed.at[rid, "super_class"]
                neuron_labels[idx] = sc if isinstance(sc, str) else "unknown"
            else:
                neuron_labels[idx] = "unknown"

    group_labels = None
    eligible_group_ids = None
    if cfg.conn_split_mode == "lineage_kfold":
        group_labels = dataset.neuroblast_ids.detach().cpu().numpy()
        eligible_group_ids = [
            group_id
            for group_id, group_name in enumerate(group_names)
            if group_name.startswith("hemi:")
        ]
    elif cfg.conn_split_mode == "morphology_motif_kfold":
        if motif_labels is None:
            raise RuntimeError("Morphology motif labels were not prepared")
        group_labels = motif_labels
        eligible_group_ids = sorted(
            int(group_id)
            for group_id in np.unique(motif_labels)
            if group_id >= 0
        )

    conn_target_kwargs = dict(
        connections_df=conn_filtered,
        neuron_ids=neuron_ids,
        soma_positions=soma_positions,
        hard_negative_frac=cfg.hard_negative_frac,
        split_mode=cfg.conn_split_mode,
        neuron_labels=neuron_labels,
        directed=cfg.directed,
        val_frac=cfg.val_frac,
    )
    # Only pass random_seed + mode-specific params for the new
    # split modes; existing neuron_holdout / spatial / random behavior
    # is unchanged (those use the FlyWireConnectivityTarget default
    # seed=42).
    if cfg.conn_split_mode == "cv_4fold":
        conn_target_kwargs["seed"] = cfg.random_seed
        conn_target_kwargs["cv_fold"] = cfg.cv_fold
    elif cfg.conn_split_mode == "spatial_ball":
        conn_target_kwargs["seed"] = cfg.random_seed
        conn_target_kwargs["spatial_ball_n_seeds"] = cfg.spatial_ball_n_seeds
        conn_target_kwargs["spatial_ball_radius"] = cfg.spatial_ball_radius
    elif cfg.conn_split_mode in (
        "lineage_kfold",
        "morphology_motif_kfold",
    ):
        conn_target_kwargs.update({
            "seed": cfg.random_seed,
            "group_labels": group_labels,
            "eligible_group_ids": eligible_group_ids,
            "group_n_folds": cfg.group_split_n_folds,
            "group_fold": cfg.cv_fold,
            "group_seed": cfg.group_split_seed,
        })
    conn_target = FlyWireConnectivityTarget(**conn_target_kwargs)

    return {
        "dataset": dataset,
        "conn_target": conn_target,
        "n_neuroblasts": n_neuroblasts,
        "neuron_ids": neuron_ids,
        "soma_positions_raw": soma_positions,
        "group_split_metadata": {
            "mode": cfg.conn_split_mode,
            "eligible_group_ids": eligible_group_ids,
            "heldout_group_ids": getattr(
                conn_target, "_heldout_group_ids", None),
            "motif": motif_metadata,
        },
    }


def _load_synthetic_data(cfg: MorphoEncoderConfig, file_vals: dict) -> dict:
    """Load synthetic data for smoke testing."""
    from connectoformer.conn_target import SyntheticConnectivityTarget

    n_neurons = int(file_vals.get("N_NEURONS", 50))
    n_neuroblasts = int(file_vals.get("N_NEUROBLASTS", 5))

    if cfg.use_branch_tokens:
        syn = generate_synthetic_branch_sequences(
            n_neurons=n_neurons,
            n_neuroblasts=n_neuroblasts,
            k_branches=cfg.k_branches,
            branch_feat_dim=cfg.branch_feat_dim,
            seed=cfg.random_seed,
            traversal_order=cfg.traversal_order,
        )
    else:
        syn = generate_synthetic_sequences(
            n_neurons=n_neurons,
            n_neuroblasts=n_neuroblasts,
            k_nodes=cfg.k_nodes,
            seed=cfg.random_seed,
            node_feat_dim=cfg.node_feat_dim,
        )

    # Shuffle morphology (break skeleton-neuron assignment).
    if cfg.shuffle_morphology:
        _shuffle_morphology(syn, n_neurons, cfg.random_seed)

    path_depths = syn.get("path_depths") if cfg.use_branch_tokens else None
    path_child_indices = syn.get("path_child_indices") if cfg.use_branch_tokens else None
    flow_ids = syn.get("flow_ids") if cfg.include_flow else None
    connectivity_tags = syn.get("connectivity_tags") if cfg.include_connectivity_tags else None
    parent_token_idx = syn.get("parent_token_idx") if cfg.use_branch_tokens else None

    dataset = MorphologyDataset(
        node_features=syn["node_features"],
        node_mask=syn["node_mask"],
        cable_lengths=syn["cable_lengths"],
        neuroblast_ids=syn["neuroblast_ids"],
        nt_probs=syn["nt_probs"],
        soma_positions=syn["soma_positions"],
        path_depths=path_depths,
        path_child_indices=path_child_indices,
        flow_ids=flow_ids,
        connectivity_tags=connectivity_tags,
        parent_token_idx=parent_token_idx,
    )

    # Variable-length mode for synthetic: convert fixed tensors to lists.
    if cfg.variable_length_branches and cfg.use_branch_tokens:
        K = syn["node_features"].shape[1]
        rng = np.random.RandomState(cfg.random_seed + 7)
        n = n_neurons
        feat_dim = syn["node_features"].shape[2]
        varlen_data = {
            "node_features_list": [],
            "seq_lengths": torch.zeros(n, dtype=torch.long),
            "cable_lengths": syn["cable_lengths"],
            "path_depths_list": [],
            "path_child_indices_list": [],
            "parent_token_idx_list": [],
            "token_type_list": [],
            "summary_anchor_segment_idx_list": [],
            "summary_level_list": [],
        }
        for i in range(n):
            # Use actual valid length from mask.
            L = int(syn["node_mask"][i].sum().item())
            L = max(L, 1)
            varlen_data["node_features_list"].append(syn["node_features"][i, :L])
            varlen_data["seq_lengths"][i] = L
            if path_depths is not None:
                varlen_data["path_depths_list"].append(path_depths[i, :L])
            else:
                varlen_data["path_depths_list"].append(torch.zeros(L, dtype=torch.long))
            if path_child_indices is not None:
                varlen_data["path_child_indices_list"].append(path_child_indices[i, :L])
            else:
                varlen_data["path_child_indices_list"].append(torch.zeros(L, dtype=torch.long))
            if parent_token_idx is not None:
                varlen_data["parent_token_idx_list"].append(parent_token_idx[i, :L])
            else:
                varlen_data["parent_token_idx_list"].append(torch.full((L,), -1, dtype=torch.long))
            varlen_data["token_type_list"].append(torch.zeros(L, dtype=torch.long))
            varlen_data["summary_anchor_segment_idx_list"].append(torch.full((L,), -1, dtype=torch.long))
            varlen_data["summary_level_list"].append(torch.zeros(L, dtype=torch.long))
        dataset.setup_varlen(varlen_data, sort_by_length=True)

    # Connectivity target in final (possibly length-sorted) dataset order,
    # configured like the real target so every split mode / sampler works.
    target_kwargs = dict(
        hard_negative_frac=cfg.hard_negative_frac,
        directed=cfg.directed,
        val_frac=cfg.val_frac,
        seed=cfg.random_seed,
    )
    if cfg.conn_split_mode == "cv_4fold":
        target_kwargs["cv_fold"] = cfg.cv_fold
    elif cfg.conn_split_mode == "spatial_ball":
        target_kwargs["spatial_ball_n_seeds"] = cfg.spatial_ball_n_seeds
        target_kwargs["spatial_ball_radius"] = cfg.spatial_ball_radius
    elif cfg.conn_split_mode in ("lineage_kfold", "morphology_motif_kfold"):
        target_kwargs.update(
            group_n_folds=cfg.group_split_n_folds,
            group_fold=cfg.cv_fold,
            group_seed=cfg.group_split_seed,
        )
    conn_target = SyntheticConnectivityTarget(
        soma_positions=dataset.soma_positions,
        neuroblast_ids=dataset.neuroblast_ids,
        proximity_threshold=0.0,
        split_mode=cfg.conn_split_mode,
        **target_kwargs,
    )

    # Synthetic stand-ins for the real-data caches used by the paper recipe.
    dataset.morpho_features = _synthetic_morpho_features(
        dataset, conn_target._train_neuron_indices)
    if cfg.cross_attention_scorer:
        conn_target.synapse_node_cache = _synthetic_synapse_node_cache(
            dataset, conn_target, seed=cfg.random_seed)

    return {
        "dataset": dataset,
        "conn_target": conn_target,
        "n_neuroblasts": n_neuroblasts,
        "neuron_ids": list(conn_target.neuron_ids),
        "soma_positions_raw": dataset.soma_positions.clone(),
    }


def _neuron_tokens(dataset, i: int) -> torch.Tensor:
    """(L, F) token features of neuron ``i`` (varlen or padded dataset)."""
    if dataset.is_varlen:
        return dataset._varlen_node_features[i].float()
    return dataset.node_features[i][dataset.node_mask[i]].float()


def _synthetic_morpho_features(dataset, train_indices=None) -> torch.Tensor:
    """25-D per-neuron summary features for synthetic data.

    Stand-in for the hand-crafted SWC summary (``extract_morpho_features``):
    per-dimension token means (up to 18 dims) and token-position spread,
    plus log cable length and log token count, z-scored with train-neuron
    statistics like the real features.
    """
    n_dim = 25
    rows = []
    for i in range(len(dataset)):
        tok = _neuron_tokens(dataset, i)
        mean = tok.mean(dim=0)[:18]
        pos = tok[:, 15:18] if tok.shape[1] >= 18 else tok[:, :3]
        spread = pos.std(dim=0, unbiased=False) if len(pos) > 1 else pos.new_zeros(3)
        extra = torch.tensor([
            float(np.log1p(float(dataset.cable_lengths[i]))),
            float(np.log1p(tok.shape[0])),
        ])
        row = torch.cat([mean, spread, extra])
        rows.append(torch.nn.functional.pad(row, (0, max(0, n_dim - row.numel())))[:n_dim])
    feats = torch.stack(rows).float()
    ref = feats if train_indices is None or len(train_indices) == 0 else (
        feats[torch.as_tensor(np.asarray(train_indices), dtype=torch.long)])
    mu = ref.mean(dim=0)
    sd = ref.std(dim=0, unbiased=False).clamp(min=1e-6)
    return (feats - mu) / sd


def _synthetic_synapse_node_cache(dataset, conn_target, seed: int = 0,
                                  max_synapses: int = 8) -> dict:
    """Synapse-node label cache (``build_synapse_node_labels`` format).

    For every positive directed pair (pre, post), each synapse is placed on
    one of the pre-neuron tokens closest to the post soma, and on the
    post-neuron token closest to that synapse location. Token positions are
    soma position + segment position (feature dims 15-17), so the labels are
    a deterministic function of the synthetic geometry the model sees.
    """
    rng = np.random.default_rng(seed + 4_441)
    M = len(dataset)
    soma = dataset.soma_positions.detach().cpu().float()
    pos = []
    for i in range(M):
        tok = _neuron_tokens(dataset, i).cpu()
        rel = tok[:, 15:18] if tok.shape[1] >= 18 else tok[:, :3]
        pos.append(soma[i].unsqueeze(0) + rel)

    pairs = sorted(conn_target._pos_set_directed)
    keys, offsets, pre_nodes, post_nodes = [], [0], [], []
    for pre, post in pairs:
        p_pre, p_post = pos[pre], pos[post]
        n_syn = int(min(max_synapses, conn_target._pair_syn_count.get(
            (min(pre, post), max(pre, post)), 1)))
        near = torch.cdist(soma[post].unsqueeze(0), p_pre)[0].argsort()
        cand = near[: max(1, min(3, len(near)))].numpy()
        for _ in range(n_syn):
            a = int(rng.choice(cand))
            b = int(torch.cdist(p_pre[a].unsqueeze(0), p_post)[0].argmin())
            pre_nodes.append(a)
            post_nodes.append(b)
        keys.append(pre * M + post)
        offsets.append(len(pre_nodes))

    print(f"  Synthetic synapse-node labels: {len(keys):,} pairs, "
          f"{len(pre_nodes):,} synapse-node entries")
    return {
        "pair_keys": torch.as_tensor(keys, dtype=torch.int64),
        "pair_offsets": torch.as_tensor(offsets, dtype=torch.int64),
        "pre_node_idx": torch.as_tensor(pre_nodes, dtype=torch.int32),
        "post_node_idx": torch.as_tensor(post_nodes, dtype=torch.int32),
        "M_MAX": M,
        "K": "varlen" if dataset.is_varlen else int(dataset.node_features.shape[1]),
        "neuron_ids": torch.as_tensor(list(conn_target.neuron_ids), dtype=torch.int64),
    }
