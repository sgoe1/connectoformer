"""Final baselines sweep — model × split × seed × fold matrix.

EARLIER PROTOCOL, NOT THE PAPER'S MAIN PROTOCOL. Baseline companion to
``final_models_sweep.py``: Region is ``spatial_inverse`` (no out-of-region
validation set) and the generic trainer is used. It belongs to the earlier
benchmark family described in paper Appendix L. Tables 1-2, including the
rule and MLP baselines, come from ``configs/camera_ready_table2_sweep.py``.

Same K-fold structure as ``final_models_sweep.py`` for direct paired
comparison against Connectoformer. Random split runs repeated K-fold
(5 rounds × 4 folds = 20 splits per baseline); ball and region run
multi-seed only.

Unfiltered matrix:
  - random_cv:       9 baselines × 5 seeds × 4 folds = 180 arms
  - spatial_ball:    9 baselines × 5 seeds           =  45 arms
  - spatial_inverse: 9 baselines × 5 seeds           =  45 arms
  Total                                              = 270 arms

Most baselines are fast (rule-based ~1 min, MLPs ~5-30 min) so the
expanded fold count adds little wall-clock vs the v1 (135-arm) version.

Notes on coverage vs the legacy ``baselines_sweep.py``:
  - Identity story uses two cell-type-aware MLPs:
      * ``mlp_morpho_global`` — morphology + identity labels. Paired
        control for ``connectoformer_identity`` in the ablation sweep.
      * ``mlp_global`` — identity labels only, no morphology. Floor.
  - ``mlp_hemi`` and shuffled-morphology nulls are not promoted (they are
    not part of this release); add them as extra arms in your own sweep
    file if needed.

Usage
-----
List the unfiltered arms:
    python configs/final_baselines_sweep.py

List a slice:
    MODELS=mlp_morpho SPLITS=random python configs/final_baselines_sweep.py

Submit the full matrix:
    SWEEP_CONFIG=configs/final_baselines_sweep.py sbatch \\
        --array=0-269%20 scripts/run_morpho_sweep.slurm

Just the rule-based arms (no GPU needed; 60 arms):
    MODELS=hemilineage,soma_proximity,arbor_overlap \\
    SWEEP_CONFIG=configs/final_baselines_sweep.py sbatch \\
        --array=0-59 scripts/run_morpho_sweep.slurm

Aggregation:
    python scripts/fetch_wandb_run.py --seeds --group final_baselines_v2
"""

import os

SWEEP_NAME = "final_baselines_v2"
BASE_CONFIG = "configs/base_config.py"

SEEDS = [42, 137, 256, 512, 1024]
N_FOLDS = 4

SPLITS = {
    "random": {
        "conn_split_mode": "cv_4fold",
        "cv": True,
    },
    "spatial_ball": {
        "conn_split_mode": "spatial_ball",
        "spatial_ball_n_seeds": 30,
        "spatial_ball_radius": 75_000.0,
        "cv": False,
    },
    "spatial_inverse": {
        "conn_split_mode": "spatial_inverse",
        "cv": False,
    },
}

# ---------------------------------------------------------------------------
# Shared settings for baseline runs.
# Throughput knobs (AMP, batch, conn_subset, n_pairs) inherited from
# base_config. MLP path doesn't actually use cross-attn streaming, so the
# base_config STREAM_CROSS_ATTN_TRAINING flag doesn't affect baselines.
# ---------------------------------------------------------------------------
_COMMON = {
    "directed": True,
    "variable_length_branches": True,
    "varlen_max_k": 2048,
    "synapse_node_weight": 0.0,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    # Rule-based arms ignore epochs (no training); MLP arms get 500 below.
    "epochs": 500,
}

# Matched arbor-prior knobs for the fairness baseline.
_ARBOR_LOG_BARRIER = {
    "concat_arbor_overlap": True,
    "concat_arbor_overlap_resolution": 128,
    "arbor_overlap_resolution": 128,
    "arbor_fusion_mode": "log_barrier",
    "arbor_penalty_beta": 1.0,
    "arbor_penalty_tau": 1e-4,
    "arbor_penalty_eps": 1e-8,
}

MODELS = {
    # Rule-based (deterministic; epochs ignored).
    "hemilineage":       {"baseline_mode": "hemilineage"},
    "soma_proximity":    {"baseline_mode": "soma_proximity"},
    "arbor_overlap":     {"baseline_mode": "arbor_overlap"},

    # MLP — primary (paper-canonical, no identity features).
    "mlp_morpho":              {"baseline_mode": "mlp_morpho"},
    "mlp_token_stats_no_cond": {"baseline_mode": "mlp_token_stats_no_cond"},
    "mlp_token_stats_morpho":  {"baseline_mode": "mlp_token_stats_morpho"},

    # MLP + matched arbor log-barrier prior (fairness baseline against
    # a Connectoformer + arbor_logbarrier arm).
    "mlp_morpho_with_arbor_logbarrier": {
        **_ARBOR_LOG_BARRIER,
        "baseline_mode": "mlp_morpho",
    },

    # Identity-aware MLP.
    "mlp_morpho_global": {
        "baseline_mode": "mlp_morpho_global",
        "epochs": 1000,
    },

    # Identity-only floor.
    "mlp_global": {
        "baseline_mode": "mlp_global",
    },
}


def _filter_named(env_name: str, full_map):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(full_map)
    requested = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in requested if s not in full_map]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. "
            f"Available: {list(full_map)}"
        )
    return [s for s in full_map if s in requested]


def _filter_int_set(env_name: str, full_set):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(full_set)
    requested = [int(s) for s in raw.split(",") if s.strip()]
    unknown = [s for s in requested if s not in full_set]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. Available: {full_set}"
        )
    return [s for s in full_set if s in requested]


_MODELS_FILTER = _filter_named("MODELS", MODELS)
_SPLITS_FILTER = _filter_named("SPLITS", SPLITS)
_SEEDS_FILTER = _filter_int_set("SEEDS", SEEDS)
_FOLDS_FILTER = _filter_int_set("FOLDS", list(range(N_FOLDS)))


SWEEP = []
for model_name in _MODELS_FILTER:
    for split_name in _SPLITS_FILTER:
        split_cfg = {k: v for k, v in SPLITS[split_name].items() if k != "cv"}
        is_cv = SPLITS[split_name].get("cv", False)
        folds = _FOLDS_FILTER if is_cv else [None]
        for seed in _SEEDS_FILTER:
            for fold in folds:
                overrides = {
                    **_COMMON,
                    **split_cfg,
                    **MODELS[model_name],
                    "random_seed": seed,
                }
                arm_name = f"{model_name}__{split_name}__seed{seed}"
                if fold is not None:
                    overrides["cv_fold"] = fold
                    arm_name += f"__fold{fold}"
                SWEEP.append({"name": arm_name, "overrides": overrides})


if __name__ == "__main__":
    print(f"SWEEP_NAME = {SWEEP_NAME}")
    print(
        f"Filters: MODELS={_MODELS_FILTER}  "
        f"SPLITS={_SPLITS_FILTER}  SEEDS={_SEEDS_FILTER}  "
        f"FOLDS={_FOLDS_FILTER if any(SPLITS[s].get('cv', False) for s in _SPLITS_FILTER) else '(n/a)'}"
    )
    print(f"Total arms: {len(SWEEP)}")
    if SWEEP:
        print(
            f"Submit: SWEEP_CONFIG=configs/final_baselines_sweep.py "
            f"sbatch --array=0-{len(SWEEP) - 1} scripts/run_morpho_sweep.slurm"
        )
        print()
        for i, arm in enumerate(SWEEP):
            print(f"  [{i:>3}] {arm['name']}")
