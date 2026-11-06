"""Shared utilities for morphology encoder evaluation scripts."""

import os

import numpy as np
import torch

from connectoformer.config import MorphoEncoderConfig
from connectoformer.legacy import strip_dropped_keys
from connectoformer.data_loading import prepare_experiment, load_resolved_run_configs
from connectoformer.model import MorphologyTransformer, migrate_mha_state_dict


# ---------------------------------------------------------------------------
# Standardized checkpoint loading
# ---------------------------------------------------------------------------

def load_model_from_state_dict(cfg, state_dict, device):
    """Load a MorphologyTransformer from a state dict, handling compile keys.

    This is the single canonical way to reconstruct a model from a checkpoint
    state dict. Handles:
    - _orig_mod. prefix stripping (torch.compile)
    - MHA → SDPA key migration (legacy checkpoints)
    - Shape-mismatched parameter pruning (architecture changes)

    Args:
        cfg: MorphoEncoderConfig.
        state_dict: raw model_state_dict from checkpoint.
        device: target device.

    Returns:
        MorphologyTransformer in eval mode on device.
    """
    migrate_mha_state_dict(state_dict)

    model = MorphologyTransformer(cfg)

    # Canonicalize: strip _orig_mod. from compiled checkpoints, and drop
    # weights of research-only modules that are not part of this release.
    sd = {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}
    sd, _ = strip_dropped_keys(sd)

    # Prune shape-mismatched keys (architecture changes across versions).
    model_sd = model.state_dict()
    pruned = []
    for key in list(sd.keys()):
        if key in model_sd and sd[key].shape != model_sd[key].shape:
            pruned.append(key)
            del sd[key]
    if pruned:
        print(f"  Pruned {len(pruned)} shape-mismatched keys: {pruned[:5]}")

    # Load with strict=False to handle params that weren't in the checkpoint.
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        print(f"  WARNING: {len(unexpected)} unexpected keys in checkpoint: {unexpected[:5]}")
    if missing:
        n_new = len(missing)
        # Only warn about non-trivial missing keys (skip expected new modules).
        print(f"  {n_new} new parameters initialized from scratch")

    model.to(device)
    model.eval()
    return model


def _attach_arbor_lookup_if_needed(model, cfg, data, conn_target):
    """Attach global-index arbor lookup for eval-time arbor-fusion models."""
    if not (
        getattr(cfg, "concat_arbor_overlap", False)
        and getattr(model, "hybrid_cross", None) is not None
        and getattr(model.hybrid_cross, "concat_arbor_overlap", False)
    ):
        return

    soma_positions_raw = data.get("soma_positions_raw")
    if soma_positions_raw is None or not hasattr(conn_target, "neuron_ids"):
        print("  WARNING: concat_arbor_overlap=True but eval data lacks "
              "raw soma positions/neuron ids; arbor fusion will fall back "
              "to alpha blend.")
        return

    try:
        from connectoformer.paths import FLYWIRE_DATA_DIR
        from connectoformer.baselines import (
            load_or_build_arbor_overlap_csr,
            make_arbor_overlap_scorer,
        )

        swc_dir = (
            getattr(cfg, "swc_dir", "")
            or data.get("swc_dir", "")
            or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
        )
        cache_dir = getattr(cfg, "cache_dir", "") or str(FLYWIRE_DATA_DIR)
        R = int(getattr(
            cfg,
            "concat_arbor_overlap_resolution",
            getattr(cfg, "arbor_overlap_resolution", 128),
        ))
        cache_path = os.path.join(cache_dir, f"arbor_overlap_R{R}.pt")
        csr_matrix = load_or_build_arbor_overlap_csr(
            neuron_ids=list(conn_target.neuron_ids),
            swc_dir=swc_dir,
            soma_positions_raw=soma_positions_raw,
            grid_resolution=R,
            cache_path=cache_path,
            n_workers=4,
        )
        scorer = make_arbor_overlap_scorer(csr_matrix)

        def _arbor_lookup(src, tgt):
            return torch.as_tensor(scorer(src, tgt), dtype=torch.float32)

        model.hybrid_cross.set_arbor_lookup(_arbor_lookup)
        print(f"  Arbor-overlap fusion lookup attached for eval (R={R})")
    except Exception as e:
        print(f"  WARNING: could not attach arbor-overlap lookup for eval ({e}); "
              "arbor fusion will fall back to alpha blend.")


def load_config_from_checkpoint(ckpt_path, fallback_config_path=None):
    """Load MorphoEncoderConfig and file_vals from a checkpoint.

    Tries resolved run configs first (saved JSON), falls back to checkpoint
    config dict, then to the fallback config file.

    Args:
        ckpt_path: path to checkpoint .pt file.
        fallback_config_path: optional path to base_config.py for file_vals.

    Returns:
        (cfg, file_vals, ckpt) tuple.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    run_dir = os.path.dirname(os.path.abspath(ckpt_path))
    saved_model_cfg, file_vals = load_resolved_run_configs(
        run_dir, fallback_config_path)

    model_cfg = saved_model_cfg or ckpt.get("config", {})
    cfg = MorphoEncoderConfig.from_dict(model_cfg)

    # File vals fallback chain.
    if not file_vals:
        file_vals = dict(ckpt.get("file_config") or {})
    if not file_vals:
        file_vals = {k.upper(): v for k, v in ckpt.get("config", {}).items()}
        file_vals.setdefault("USE_REAL_DATA", True)

    return cfg, file_vals, ckpt


def load_from_checkpoint(ckpt_path: str, device: torch.device,
                         max_neurons: int = 0):
    """Load model, config, dataset, and connectivity target from checkpoint.

    This is the standard entry point for all eval scripts. Uses
    load_config_from_checkpoint + load_model_from_state_dict for
    consistent checkpoint handling.

    Args:
        ckpt_path: path to checkpoint .pt file.
        device: torch device.
        max_neurons: if > 0, only load this many neurons (fast local eval).

    Returns:
        dict with keys: model, cfg, dataset, neuron_ids, swc_dir,
        conn_target, test_neuron_indices, train_neuron_indices.
    """
    cfg, file_vals, ckpt = load_config_from_checkpoint(ckpt_path)
    model = load_model_from_state_dict(cfg, ckpt["model_state_dict"], device)

    # Load data.
    if max_neurons > 0:
        file_vals["N_NEURONS"] = max_neurons
    cfg.n_neuroblasts = 0
    data = prepare_experiment(
        cfg, file_vals,
        output_dir=os.path.dirname(os.path.abspath(ckpt_path)),
    )

    cfg.n_neuroblasts = data["n_neuroblasts"]
    dataset = data["dataset"]
    neuron_ids = data["neuron_ids"]
    conn_target = data["conn_target"]
    M = len(neuron_ids)
    _attach_arbor_lookup_if_needed(model, cfg, data, conn_target)

    # Train/test split indices.
    test_neuron_indices = np.array(
        [i for i in range(M) if i in set(conn_target._test_neuron_indices.tolist())],
        dtype=np.int64) if hasattr(conn_target, "_test_neuron_indices") else np.arange(M)
    train_neuron_indices = np.array(
        [i for i in range(M) if i not in set(test_neuron_indices.tolist())],
        dtype=np.int64)

    return {
        "model": model,
        "cfg": cfg,
        "dataset": dataset,
        "neuron_ids": neuron_ids,
        "swc_dir": data.get("swc_dir", ""),
        "conn_target": conn_target,
        "soma_positions_raw": data.get("soma_positions_raw"),
        "test_neuron_indices": test_neuron_indices,
        "train_neuron_indices": train_neuron_indices,
    }
