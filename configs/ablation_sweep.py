"""Ablation sweep — one-knob deltas from the headline recipe (K-fold CV).

Builds on top of the headline ``_BEST_MODEL`` recipe (matching the locked
Connectoformer + summary configuration in ``final_models_sweep``),
toggling one knob at a time so each ablation arm is a clean delta from
the published headline. The headline arm itself is NOT re-run here ---
numbers come from the existing ``final_models_v2`` results --- so each
ablation's comparison point is already in the paper's Tables 2-3.

Runs repeated 4-fold CV on the random split for proper variance
estimation: 10 ablations × 5 seeds × 4 folds = 200 arms.

  Architecture / training ablations
    - causal_mask     -- bidirectional -> causal attention
    - no_dense_subset -- disable dense-subset training
    - no_hard_neg     -- disable 50% soma-KNN hard negatives

  Loss-configuration sweep
    The headline uses BCE + margin-ranking. We test the three other
    cells of the {ranking, synapse-derived} 2x2 (the BCE+ranking cell
    is the headline arm, so it's not duplicated here).
    - bce_only             -- ranking off, syn-derived off
    - bce_synderived       -- ranking off, syn-derived on
    - bce_rank_synderived  -- ranking on,  syn-derived on

  Decomposition closure (Eq. 1 L_tree term)
    - no_tree_pe -- disable the tree-path positional encoding
                    (depth + child-rank embeddings); zeroes out the
                    L_tree term while keeping branch tokens otherwise
                    intact. Without this arm the four-term decomposition
                    has only 3 of 4 terms isolated.

  Identity ceiling (upper bound for the morphology-only framing)
    - connectoformer_identity -- headline + cell-type-derived labels
                    (hemilineage, NT probs, flow). Quantifies what the
                    "we deliberately withhold identity" choice costs;
                    paired with the identity-aware MLP baselines
                    (mlp_morpho_global, mlp_global) in
                    final_baselines_sweep to bound the identity story.

  Tokenization (defends the §2.2 branch-segment choice)
    - node_tokens   -- per-node FPS tokens (no branch structure, no
                    tree-PE, no hierarchical summary). The "what if you
                    treat the skeleton as an unstructured point cloud?"
                    ablation. Combined-stack delta vs headline.
    - dfs_order     -- BFS → DFS traversal. Tests whether the ordering
                    choice matters once tree-PE encodes structure.

After all 200 jobs complete:
    python scripts/fetch_wandb_run.py --seeds --group ablations_v2

Usage:
    SWEEP_CONFIG=configs/ablation_sweep.py sbatch --array=0-199%10 scripts/run_morpho_sweep.slurm
    # Just the no_tree_pe arm (20 arms = 5 seeds × 4 folds):
    MODELS=no_tree_pe SWEEP_CONFIG=configs/ablation_sweep.py sbatch \\
        --array=0-19 scripts/run_morpho_sweep.slurm
    # Just one fold of one seed across all ablations (smoke / sanity, 10 arms):
    SEEDS=42 FOLDS=0 SWEEP_CONFIG=configs/ablation_sweep.py sbatch \\
        --array=0-9 scripts/run_morpho_sweep.slurm
"""

import os

SWEEP_NAME = "ablations_v2"
BASE_CONFIG = "configs/base_config.py"

SEEDS = [42, 137, 256, 512, 1024]
N_FOLDS = 4

# Headline recipe locked exactly as in final_models_sweep._BEST_MODEL.
# Throughput knobs (AMP, batch, conn_subset, n_pairs) + patience inherited
# from base_config.py.
_HEADLINE = {
    "synapse_node_weight": 0.02,
    "synapse_ranking_train_max_pairs": 256,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    "conn_split_mode": "cv_4fold",   # repeated 4-fold CV (vs legacy neuron_holdout)
    "cross_attn_score_k": 256,
    "cross_attn_proximity_sampling": False,
    "hierarchical_summary_tokens": 16,
    "include_morpho_summary": True,
    "synapse_node_train_max_pairs": 64,
    "synapse_node_loss_type": "soft_distribution",
    "synapse_node_soft_sigma": 0.0,
    "synapse_node_label_smoothing": 0.0,
    "synapse_ranking_weight": 0.1,
}

MODELS = [
    # ---- Architecture / training ablations -------------------------------
    # Ablation 1: bidirectional -> causal attention.
    ("causal_mask", {**_HEADLINE, "use_causal_mask": True}),

    # Ablation 2: disable dense-subset training (use uniform pair sampling).
    ("no_dense_subset", {**_HEADLINE, "dense_subset_training": False}),

    # Ablation 3: disable soma-KNN hard-negative training.
    ("no_hard_neg", {**_HEADLINE, "hard_negative_frac": 0.0}),

    # ---- Loss configuration sweep ---------------------------------------
    # Ablation 4: loss configuration, 3 of the 4 cells (the BCE+ranking cell
    # is the headline, run in final_v3). All other knobs match the headline recipe.
    ("loss_bce_only", {
        **_HEADLINE,
        "synapse_ranking_weight": 0.0,
        "synapse_node_weight": 0.0,
    }),
    ("loss_bce_synderived", {
        **_HEADLINE,
        "synapse_ranking_weight": 0.0,
        "synapse_node_weight": 0.0,
        "synapse_derived_connectivity": True,
    }),
    ("loss_bce_rank_synderived", {
        **_HEADLINE,
        "synapse_ranking_weight": 0.1,
        "synapse_node_weight": 0.02,
        "synapse_derived_connectivity": True,
    }),

    # ---- Decomposition closure: L_tree term ablation -------------------
    # Eq.~1 in the paper decomposes the connectivity score into four
    # terms (S_global, S_local, S_distance, S_tree); the published
    # Tables 2-3 isolate the first three but leave S_tree implicit.
    # This arm zeroes out the tree-path positional encoding (depth +
    # child-rank embeddings) and re-trains; the 5-seed delta vs the
    # headline is the empirical magnitude of the L_tree term.
    ("no_tree_pe", {**_HEADLINE, "use_tree_pe": False}),

    # ---- Identity ceiling -------------------------------------------------
    # Headline recipe + cell-type-derived labels withheld from the
    # published model (hemilineage, neurotransmitter probabilities,
    # flow type). The 5-seed AUROC delta vs the headline is the
    # empirical magnitude of "how much do molecular labels add over
    # morphology alone" --- the upper bound for the morphology-only
    # framing in the paper. Soma position and cable length are not
    # included (they're geometric, not molecular identity).
    ("connectoformer_identity", {
        **_HEADLINE,
        "include_neuroblast_id": True,
        "include_nt_probs": True,
        "include_flow": True,
    }),

    # ---- Tokenization ablations ------------------------------------------
    # Defends the branch-segment tokenization choice in §2.2. The
    # headline uses K=128 branch-segment tokens (maximal non-branching
    # paths) in BFS order with tree-path PE; these arms probe whether
    # the choice is load-bearing or incidental.
    #
    # node_tokens: per-node FPS-sampled skeleton tokens (the natural
    # point-cloud alternative). Forces off the branch-only knobs
    # (hierarchical summaries, segment positions, tree-PE) since they
    # require `use_branch_tokens=True`. The delta vs headline measures
    # the combined value of the structural-tokenization stack —
    # interpreted as "how much do you lose if you treat the skeleton as
    # an unstructured point cloud?"
    ("node_tokens", {
        **_HEADLINE,
        "use_branch_tokens": False,
        "k_nodes": 128,                       # match the K we use for branches
        "include_segment_positions": False,   # only valid for branch tokens
        "hierarchical_summary_tokens": 0,     # validation forbids when no branch tokens
        "use_tree_pe": False,                 # tree-PE depends on branch tree structure
    }),

    # dfs_order: BFS → DFS traversal order, keeping branch tokens + all
    # other knobs identical. Tree-PE makes ordering largely invariant
    # in theory; this arm verifies that empirically.
    ("dfs_order", {
        **_HEADLINE,
        "traversal_order": "dfs",
    }),
]

MODELS_DICT = {name: overrides for name, overrides in MODELS}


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


_MODELS_FILTER = _filter_named("MODELS", MODELS_DICT)
_SEEDS_FILTER = _filter_int_set("SEEDS", SEEDS)
_FOLDS_FILTER = _filter_int_set("FOLDS", list(range(N_FOLDS)))


# Generate model × seed × fold sweep arms (random split CV only).
SWEEP = []
for model_name in _MODELS_FILTER:
    model_overrides = MODELS_DICT[model_name]
    for seed in _SEEDS_FILTER:
        for fold in _FOLDS_FILTER:
            SWEEP.append({
                "name": f"{model_name}__seed{seed}__fold{fold}",
                "overrides": {
                    **model_overrides,
                    "random_seed": seed,
                    "cv_fold": fold,
                },
            })


if __name__ == "__main__":
    print(f"SWEEP_NAME = {SWEEP_NAME}")
    print(
        f"Filters: MODELS={_MODELS_FILTER}  "
        f"SEEDS={_SEEDS_FILTER}  FOLDS={_FOLDS_FILTER}"
    )
    print(f"Total arms: {len(SWEEP)}")
    if SWEEP:
        print(
            f"Submit: SWEEP_CONFIG=configs/ablation_sweep.py "
            f"sbatch --array=0-{len(SWEEP) - 1} scripts/run_morpho_sweep.slurm"
        )
        print()
        for i, arm in enumerate(SWEEP):
            print(f"  [{i:>3}] {arm['name']}")
