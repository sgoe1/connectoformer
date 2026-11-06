"""Matched-input MLP correction for ``neurips_validation_v1``.

EARLIER PROTOCOL, NOT THE PAPER'S MAIN PROTOCOL. Companion to
``neurips_validation_sweep.py`` (Region ``spatial_inverse``, generic
trainer). Superseded by ``configs/camera_ready_table2_sweep.py``, whose
``mlp79*`` recipes are the matched 79-D MLP under the main protocol; it
belongs to the earlier benchmark family described in paper Appendix L.

The launched ``neurips_validation_v1`` matrix includes ``mlp_morpho``, which
receives only the 25-D hand-crafted morphology summary. The paper's
information-matched control is ``mlp_token_stats_morpho``: mean/max/std pooling
of the same 18-D segment tokens (54-D) concatenated with the same 25-D summary
(79-D total).

This focused sweep supplies only the two missing matched-input MLP cells. It
uses the same split, seed/fold, optimization, and evaluation settings as
``neurips_validation_v1`` so its arms can be paired with the four Transformer
cells from that group. The original group is intentionally not renamed or
mutated because jobs and checkpoints already exist under those arm identities.

Unfiltered matrix:
  - random: 2 recipes x 5 seeds x 4 folds = 40 arms
  - region: 2 recipes x 5 seeds           = 10 arms
  - total                                      50 arms

Preview:
    python configs/neurips_validation_matched_mlp_sweep.py

Submit:
    SWEEP_CONFIG=configs/neurips_validation_matched_mlp_sweep.py \
        sbatch --array=0-49 scripts/run_morpho_sweep.slurm
"""

import os


SWEEP_NAME = "neurips_validation_matched_mlp_v1"
BASE_CONFIG = "configs/base_config.py"
SMOKE = os.environ.get("SMOKE", "0").strip().lower() in {
    "1", "true", "yes",
}
if SMOKE:
    SWEEP_NAME = "neurips_validation_matched_mlp_smoke_v1"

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

# Keep these settings identical to the already-launched validation matrix.
_COMMON = {
    "directed": True,
    "variable_length_branches": True,
    "varlen_max_k": 2048,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    # Match the Transformer safety cap; shared early stopping should select
    # convergence before this cap for either architecture.
    "epochs": 1000,
}

_MATCHED_MLP = {
    "baseline_mode": "mlp_token_stats_morpho",
    # Pool the same H=16 token sequence used by both Transformer cells.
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
    "mlp_token_stats_morpho": _MATCHED_MLP,
    "mlp_token_stats_morpho_learned_arbor": {
        **_MATCHED_MLP,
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
    values = list(values)
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return values
    requested = [int(item) for item in raw.split(",") if item.strip()]
    unknown = [item for item in requested if item not in values]
    if unknown:
        raise ValueError(
            f"{env_name}: unknown entries {unknown}. Available: {values}"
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
            "Submit: "
            "SWEEP_CONFIG=configs/neurips_validation_matched_mlp_sweep.py "
            f"sbatch --array=0-{len(SWEEP) - 1} "
            "scripts/run_morpho_sweep.slurm"
        )
        for index, arm in enumerate(SWEEP):
            print(f"  [{index:>3}] {arm['name']}")
