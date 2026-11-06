"""NeurIPS revision validation: architecture x learned-arbor factorial.

EARLIER PROTOCOL, NOT THE PAPER'S MAIN PROTOCOL. Pre-camera-ready revision
sweep: Region is ``spatial_inverse`` (no out-of-region validation set) and
the generic trainer is used. It is superseded by
``configs/camera_ready_table2_sweep.py``, which reruns the same recipe
comparison (including learned overlap) under the main protocol; it belongs
to the earlier benchmark family described in paper Appendix L.

This is a confirmatory sweep, not an exploratory arm registry. Every learned
recipe uses the same seeds, neuron partitions, training budget, and evaluation
settings. Random uses repeated 4-fold CV (5 seeds x 4 folds); Region uses the
fixed spatial-inverse split with 5 optimization seeds.

Primary comparisons
-------------------
1. Learned arbor input vs morphology only within each architecture.
2. Submitted parallel-head vs the 25-D summary-only MLP decomposition.
3. Cross-pair summary readout vs the submitted parallel-head architecture.

Important provenance note
-------------------------
The MLP cells in this launched matrix use ``mlp_morpho`` (the 25-D summary
only), not the paper's 79-D matched-input ``mlp_token_stats_morpho`` control.
The missing matched-input cells live in
``neurips_validation_matched_mlp_sweep.py`` under a separate W&B group. Do not
label the MLP arms in this file "information-matched."

Primary endpoints are hard-negative AUROC and in-type hard-negative AUROC.
Overall AUROC/AP and the remaining stratified metrics are secondary.

Unfiltered matrix
-----------------
- random: 6 recipes x 5 seeds x 4 folds = 120 arms
- region: 6 recipes x 5 seeds           =  30 arms
- total                                      150 arms

Filters use comma-separated ``MODELS``, ``SPLITS``, ``SEEDS``, and ``FOLDS``.
Set ``SMOKE=1`` to use a separate group and two-epoch real-data sanity budget.

Smoke preview:
    MODELS=mlp_morpho,parallel_head,cross_pair_summary \
    SPLITS=random SEEDS=42 FOLDS=0 \
    python configs/neurips_validation_sweep.py

Full submission:
    SWEEP_CONFIG=configs/neurips_validation_sweep.py \
    sbatch --array=0-149 scripts/run_morpho_sweep.slurm
"""

import os


SWEEP_NAME = "neurips_validation_v1"
BASE_CONFIG = "configs/base_config.py"
SMOKE = os.environ.get("SMOKE", "0").strip().lower() in {
    "1", "true", "yes",
}
if SMOKE:
    SWEEP_NAME = "neurips_validation_smoke_v2"

SEEDS = [42, 137, 256, 512, 1024]
N_FOLDS = 4

SPLITS = {
    "random": {
        "conn_split_mode": "cv_4fold",
        "cv": True,
    },
    "region": {
        "conn_split_mode": "spatial_inverse",
        "cv": False,
    },
}

_COMMON = {
    "directed": True,
    "variable_length_branches": True,
    "varlen_max_k": 2048,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    "epochs": 1000,
}

# Current headline architecture recipe from final_models_sweep.py. The base
# config has post-submission throughput and validation-selection changes, so
# this is not an exact reproduction of the submitted optimization protocol.
_HEADLINE = {
    "cross_attn_score_k": 256,
    "cross_attn_proximity_sampling": False,
    "hierarchical_summary_tokens": 16,
    "include_morpho_summary": True,
    "synapse_node_weight": 0.02,
    "synapse_node_train_max_pairs": 64,
    "synapse_node_loss_type": "soft_distribution",
    "synapse_node_soft_sigma": 0.0,
    "synapse_node_label_smoothing": 0.0,
    "synapse_ranking_weight": 0.1,
    "synapse_ranking_train_max_pairs": 256,
}

_LEARNED_ARBOR = {
    "concat_arbor_overlap": True,
    "concat_arbor_overlap_resolution": 128,
    "arbor_overlap_resolution": 128,
    "concat_arbor_overlap_hidden_dim": 16,
    "arbor_fusion_mode": "mlp",
    # Used only to scale log1p(overlap / tau) for learned fusion.
    "arbor_penalty_tau": 1e-4,
}

_MLP = {
    # 25-D hand-crafted summary only. This is a useful decomposition baseline
    # but is not the paper's matched 79-D token-stats + summary MLP.
    "baseline_mode": "mlp_morpho",
    "synapse_node_weight": 0.0,
    "synapse_ranking_weight": 0.0,
    "epochs": 500,
}

_PARALLEL_HEAD = {
    **_HEADLINE,
    "hybrid_cross_scorer": True,
    "cross_attn_pair_summary_readout": False,
}

_CROSS_PAIR = {
    **_HEADLINE,
    "hybrid_cross_scorer": False,
    "cross_attn_pair_summary_readout": True,
    "cross_attn_pair_summary_hidden_dim": 128,
    # Cross-only training must stream to avoid materializing the full hidden
    # graph. This changes memory scheduling, not the objective.
    "stream_cross_attn_training": True,
}

MODELS = {
    "mlp_morpho": _MLP,
    "mlp_morpho_learned_arbor": {**_MLP, **_LEARNED_ARBOR},
    "parallel_head": _PARALLEL_HEAD,
    "parallel_head_learned_arbor": {
        **_PARALLEL_HEAD,
        **_LEARNED_ARBOR,
    },
    "cross_pair_summary": _CROSS_PAIR,
    "cross_pair_summary_learned_arbor": {
        **_CROSS_PAIR,
        **_LEARNED_ARBOR,
    },
}


def _filter_named(env_name, full_map):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(full_map)
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [item for item in requested if item not in full_map]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. Available: {list(full_map)}"
        )
    return [item for item in full_map if item in requested]


def _filter_ints(env_name, values):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(values)
    requested = [int(item) for item in raw.split(",") if item.strip()]
    unknown = [item for item in requested if item not in values]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. Available: {list(values)}"
        )
    return [item for item in values if item in requested]


_MODELS = _filter_named("MODELS", MODELS)
_SPLITS = _filter_named("SPLITS", SPLITS)
_SEEDS = _filter_ints("SEEDS", SEEDS)
_FOLDS = _filter_ints("FOLDS", range(N_FOLDS))

SWEEP = []
for model_name in _MODELS:
    for split_name in _SPLITS:
        split_cfg = {
            key: value
            for key, value in SPLITS[split_name].items()
            if key != "cv"
        }
        folds = _FOLDS if SPLITS[split_name]["cv"] else [None]
        for seed in _SEEDS:
            for fold in folds:
                overrides = {
                    **_COMMON,
                    **split_cfg,
                    **MODELS[model_name],
                    "random_seed": seed,
                }
                if SMOKE:
                    overrides.update({
                        "epochs": 2,
                        "early_stop_patience": 0,
                        "eval_every": 1,
                        "fast_eval_every": 1,
                        "full_eval_every": 1,
                        "n_pos_pairs": 64,
                        "n_neg_pairs": 64,
                        "eval_n_pos": 64,
                        "eval_n_neg": 64,
                        "conn_subset_size": 256,
                        "synapse_node_train_max_pairs": 8,
                        "synapse_ranking_train_max_pairs": 16,
                    })
                name = f"{model_name}__{split_name}__seed{seed}"
                if fold is not None:
                    overrides["cv_fold"] = fold
                    name += f"__fold{fold}"
                SWEEP.append({"name": name, "overrides": overrides})


if __name__ == "__main__":
    print(f"SWEEP_NAME = {SWEEP_NAME}")
    print(
        f"MODELS={_MODELS} SPLITS={_SPLITS} "
        f"SEEDS={_SEEDS} FOLDS={_FOLDS}"
    )
    print(f"Total arms: {len(SWEEP)}")
    if SWEEP:
        print(
            "Submit: SWEEP_CONFIG=configs/neurips_validation_sweep.py "
            f"sbatch --array=0-{len(SWEEP) - 1} "
            "scripts/run_morpho_sweep.slurm"
        )
        for index, arm in enumerate(SWEEP):
            print(f"  [{index:>3}] {arm['name']}")
