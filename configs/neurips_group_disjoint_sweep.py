"""Confirmatory lineage- and morphology-motif-disjoint controls.

Every test family is absent from model fitting. Lineage folds hold out only
annotated hemilineages; neuropil fallbacks and ungrouped neurons remain
train-only. Motif folds hold out deterministic connectivity-blind clusters of
the raw 25-D morphology summaries.

The focused matrix pairs the submitted parallel-head architecture with the
79-D information-matched MLP, both with and without learned arbor overlap:

  4 model cells x 2 split definitions x 5 whole-group folds = 40 arms.

The optimization seed is fixed. Replication comes from disjoint test families,
not repeated random initializations over the same split.

Preview:
    python configs/neurips_group_disjoint_sweep.py

Submit:
    SWEEP_CONFIG=configs/neurips_group_disjoint_sweep.py \
        sbatch --time=24:00:00 --array=0-39 \
        scripts/run_morpho_sweep.slurm
"""

import os


SWEEP_NAME = "neurips_group_disjoint_v1"
BASE_CONFIG = "configs/base_config.py"
SMOKE = os.environ.get("SMOKE", "0").strip().lower() in {
    "1", "true", "yes",
}
if SMOKE:
    SWEEP_NAME = "neurips_group_disjoint_smoke_v1"

OPTIMIZATION_SEED = 42
GROUP_SPLIT_SEED = 20260726
N_FOLDS = 5
N_MOTIFS = 32

SPLITS = {
    "lineage": "lineage_kfold",
    "motif": "morphology_motif_kfold",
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
    "random_seed": OPTIMIZATION_SEED,
    "group_split_n_folds": N_FOLDS,
    "group_split_seed": GROUP_SPLIT_SEED,
    "motif_n_clusters": N_MOTIFS,
}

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
    "hybrid_cross_scorer": True,
    "cross_attn_pair_summary_readout": False,
}

_MATCHED_MLP = {
    "baseline_mode": "mlp_token_stats_morpho",
    "hierarchical_summary_tokens": 16,
    "synapse_node_weight": 0.0,
    "synapse_ranking_weight": 0.0,
}

_LEARNED_ARBOR = {
    "concat_arbor_overlap": True,
    "concat_arbor_overlap_resolution": 128,
    "arbor_overlap_resolution": 128,
    "concat_arbor_overlap_hidden_dim": 16,
    "arbor_fusion_mode": "mlp",
    "arbor_penalty_tau": 1e-4,
}

MODELS = {
    "matched_mlp": _MATCHED_MLP,
    "matched_mlp_learned_arbor": {
        **_MATCHED_MLP,
        **_LEARNED_ARBOR,
    },
    "parallel_head": _HEADLINE,
    "parallel_head_learned_arbor": {
        **_HEADLINE,
        **_LEARNED_ARBOR,
    },
}


def _filter_named(env_name, values):
    values = list(values)
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return values
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [item for item in requested if item not in values]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. Available: {values}")
    return [item for item in values if item in requested]


def _filter_folds():
    values = list(range(N_FOLDS))
    raw = os.environ.get("FOLDS", "").strip()
    if not raw:
        return values
    requested = [int(item) for item in raw.split(",") if item.strip()]
    unknown = [item for item in requested if item not in values]
    if unknown:
        raise ValueError(
            f"FOLDS: unknown entries {unknown}. Available: {values}")
    return [item for item in values if item in requested]


_MODELS = _filter_named("MODELS", MODELS)
_SPLITS = _filter_named("SPLITS", SPLITS)
_FOLDS = _filter_folds()

SWEEP = []
for model_name in _MODELS:
    for split_name in _SPLITS:
        for fold in _FOLDS:
            overrides = {
                **_COMMON,
                **MODELS[model_name],
                "conn_split_mode": SPLITS[split_name],
                "cv_fold": fold,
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
            name = f"{model_name}__{split_name}__fold{fold}"
            SWEEP.append({"name": name, "overrides": overrides})


if __name__ == "__main__":
    print(f"SWEEP_NAME = {SWEEP_NAME}")
    print(f"MODELS={_MODELS} SPLITS={_SPLITS} FOLDS={_FOLDS}")
    print(f"Total arms: {len(SWEEP)}")
    if SWEEP:
        print(
            "Submit: "
            "SWEEP_CONFIG=configs/neurips_group_disjoint_sweep.py "
            f"sbatch --time=24:00:00 --array=0-{len(SWEEP) - 1} "
            "scripts/run_morpho_sweep.slurm"
        )
        for index, arm in enumerate(SWEEP):
            print(f"  [{index:>3}] {arm['name']}")
