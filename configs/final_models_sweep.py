"""Final Connectoformer headline sweep — model × split × seed × fold matrix.

EARLIER PROTOCOL, NOT THE PAPER'S MAIN PROTOCOL. This sweep predates the
camera-ready study. Its Region split is ``spatial_inverse`` (no
out-of-region validation set), and it uses the generic trainer, not the
frozen panels and shared population of the main protocol. It belongs to the
earlier benchmark family described in paper Appendix L. Tables 1-2 come
from ``configs/camera_ready_table2_sweep.py`` (run with
``scripts/run_camera_ready_study.py``). The retrained ablations
(``configs/ablation_sweep.py``) compare against this sweep's Random arms.

Repeated K-fold CV on the random split (5 rounds × 4 folds = 20 splits per
model) for proper variance estimation; multi-seed only on splits where
K-fold doesn't naturally apply. Replaces both the previous 5-seed-only
``final_models_v1`` and the standalone ``final_cv_sweep.py``.

Split-mode breakdown
--------------------
- **random**: ``conn_split_mode="cv_4fold"``. Every neuron lands in exactly
  one test fold across the 4 folds; 5 seeds (random_seed) draw 5 distinct
  neuron permutations. Total: 20 distinct (train, test) partitions per
  (model, split) pair — the gold-standard variance estimator.
- **spatial_ball**: stochastic ball-mask partition. K-fold doesn't apply
  cleanly (each seed already produces a different partition). We run 5
  seeds = 5 partitions to keep matched parity with the random row's
  *seed* dimension. (If you want 20 partitions, just expand SEEDS.)
- **spatial_inverse**: anatomy-defined fixed partition. K-fold doesn't
  apply. 5 seeds capture model-init / train-order variance only.

Unfiltered matrix:
  - random_cv:       2 models × 5 seeds × 4 folds = 40 arms
  - spatial_ball:    2 models × 5 seeds            = 10 arms
  - spatial_inverse: 2 models × 5 seeds            = 10 arms
  Total                                            = 60 arms

Use ``MODELS=``, ``SPLITS=``, ``SEEDS=``, ``FOLDS=`` env vars to slice.

Usage
-----
List the unfiltered arms:
    python configs/final_models_sweep.py

List a slice (only Connectoformer-best on the random CV split):
    MODELS=connectoformer_best SPLITS=random python configs/final_models_sweep.py

Submit the full matrix:
    SWEEP_CONFIG=configs/final_models_sweep.py sbatch \\
        --array=0-59%5 scripts/run_morpho_sweep.slurm

Submit just one round of random CV folds (4 arms = 1 model × 1 seed × 4 folds):
    MODELS=connectoformer_best SPLITS=random SEEDS=42 \\
    SWEEP_CONFIG=configs/final_models_sweep.py sbatch \\
        --array=0-3 scripts/run_morpho_sweep.slurm

Resume a preempted job (per-arm state keyed by SWEEP_NAME + arm name):
    RESUME=1 SWEEP_CONFIG=configs/final_models_sweep.py sbatch ...

Aggregation:
    python scripts/fetch_wandb_run.py --seeds --group final_models_v2
"""

import os

SWEEP_NAME = "final_models_v2"
BASE_CONFIG = "configs/base_config.py"

# ---------------------------------------------------------------------------
# Seeds & folds.
# ---------------------------------------------------------------------------
SEEDS = [42, 137, 256, 512, 1024]   # 5 rounds for repeated K-fold
N_FOLDS = 4                          # CV partition count

# ---------------------------------------------------------------------------
# Splits — each entry is a config overlay merged on top of _COMMON.
# "cv": True/False marks whether this split runs K-fold (fold axis active)
# or just multi-seed (fold axis collapsed to None).
# ---------------------------------------------------------------------------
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
# Shared training settings.
# Throughput knobs (AMP, batch, conn_subset, n_pairs) + early-stop patience
# are inherited from base_config.py.
# ---------------------------------------------------------------------------
_COMMON = {
    "directed": True,
    "variable_length_branches": True,
    "varlen_max_k": 2048,
    "synapse_ranking_train_max_pairs": 256,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    # `epochs` inherited from base_config (1000, but early_stop_patience
    # should trigger well before that).
}

# ---------------------------------------------------------------------------
# Connectoformer recipes.
# ---------------------------------------------------------------------------
# v28 finding (arm 12, "synsoft_sharp_rank01"): heavy margin ranking
# (w=0.1) + light synsoft_sharp BCE (w=0.02). Both losses operate at
# the per-node marginal layer, aligned with the logmeanexp pooling
# that produces connectivity, so syn-loc gradient helps connectivity
# rather than fighting it.
_BEST_MODEL = {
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

_TOKENS_ONLY_MODEL = {
    **_BEST_MODEL,
    "include_morpho_summary": False,
}

MODELS = {
    "connectoformer_best": _BEST_MODEL,
    "connectoformer_tokens_only": _TOKENS_ONLY_MODEL,
}


# ---------------------------------------------------------------------------
# Env-var filters: MODELS=, SPLITS=, SEEDS=, FOLDS= (comma-separated; empty = all).
# ---------------------------------------------------------------------------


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
            f"Submit: SWEEP_CONFIG=configs/final_models_sweep.py "
            f"sbatch --array=0-{len(SWEEP) - 1} scripts/run_morpho_sweep.slurm"
        )
        print()
        for i, arm in enumerate(SWEEP):
            print(f"  [{i:>3}] {arm['name']}")
