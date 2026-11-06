"""Final reproducibility sweep on the SPATIAL-BALL split.

EARLIER SINGLE-PARTITION BENCHMARK (paper Appendix L, Ball rows; W&B group
``final_ball_v1``), NOT THE PAPER'S MAIN PROTOCOL. The Appendix L runs were
trained with the pre-release research code, which selected Transformer
checkpoints on test AUROC and kept final-epoch MLP weights; this release
selects on validation AUROC whenever ``val_frac > 0`` (the base default), so
reruns follow the corrected rule rather than reproducing Appendix L exactly.
The Ball results in Table 2 come from ``configs/camera_ready_table2_sweep.py``.

Mirrors the spatial-split arms of ``configs/final_models_sweep.py`` but with
``conn_split_mode="spatial_ball"`` --- a stochastic spatial-mask split:
random somas are picked as ball centers, all somas within ``radius``
of any center are TRAIN, the rest TEST. Different ``random_seed``
values produce different ball arrangements, so the 5-seed regime
captures both partition variance (where the balls landed) and model
variance (init / training stochasticity) jointly.

Why this complements the random and region splits:
  - Random (``neuron_holdout``): uniform partition, no spatial structure.
                                 Trivial spatial generalization signal.
  - Region (``spatial``):        anatomy-defined fixed partition (optic
                                 vs central). Single fold, strong OOD test.
  - Ball (``spatial_ball``, NEW): N spatial neighborhoods held out. Soft
                                  stochastic complement to the region
                                  split; partition variance is captured
                                  by reseeding the ball positions.

Diagnostic on real FlyWire soma positions ($M{=}238{,}909$):

  n_seeds=30, radius=75 um  ->  train fraction 71-81% across 5 seeds
                                pairwise Jaccard 0.57-0.73
                                (i.e., ~80/20 split, meaningful seed-to-
                                seed diversity)

These are the chosen defaults for this sweep.

All headline models on the spatial-ball split, 5 seeds each:
  - Hemilineage           (rule)
  - Soma proximity        (rule)
  - Arbor overlap         (rule)
  - MLP (token stats 54D)
  - MLP (summary 25D)
  - MLP (combined 79D)
  - Connectoformer (tokens only)
  - Connectoformer + summary  (the headline)
  - Connectoformer + summary + arbor log barrier

9 models x 5 seeds = 45 arms.

Usage:
    # All 45 arms:
    SWEEP_CONFIG=configs/final_ball_sweep.py sbatch --array=0-44%5 \\
        scripts/run_morpho_sweep.slurm

    # Just the Connectoformer arms (slow, 30-39):
    SWEEP_CONFIG=configs/final_ball_sweep.py sbatch --array=30-39%5 \\
        scripts/run_morpho_sweep.slurm

    # Just arbor-logbarrier Connectoformer (slow, arms 40-44):
    SWEEP_CONFIG=configs/final_ball_sweep.py sbatch --array=40-44%5 \\
        scripts/run_morpho_sweep.slurm
"""

SWEEP_NAME = "final_ball_v1"
BASE_CONFIG = "configs/base_config.py"

# Same seed set as configs/final_models_sweep.py for direct paired
# comparison.
SEEDS = [42, 137, 256, 512, 1024]

# Spatial-ball split parameters chosen via diagnostic on real FlyWire
# soma positions: n_seeds=30, radius=75 um -> ~76% train (matches the
# ~80/20 paradigm), pairwise Jaccard ~0.65 between seeds (meaningful
# diversity).
_BALL_N_SEEDS = 30
_BALL_RADIUS_NM = 75_000.0   # 75 um in nanometers (FlyWire coord units)

# Common settings: spatial-ball split + the standard varlen / streaming
# knobs.
_COMMON_BALL = {
    "conn_split_mode": "spatial_ball",
    "spatial_ball_n_seeds": _BALL_N_SEEDS,
    "spatial_ball_radius": _BALL_RADIUS_NM,
    "directed": True,
    "variable_length_branches": True,
    "varlen_max_k": 2048,
    "synapse_node_weight": 0.0,
    "stream_cross_attn_training": True,
    "synapse_ranking_train_max_pairs": 256,
    "eval_every": 25,
    "fast_eval_every": 25,
    "full_eval_every": 50,
    "eval_n_pos": 2048,
    "eval_n_neg": 2048,
    "epochs": 1000,
}

# ---------------------------------------------------------------------------
# Connectoformer recipe -- same as final_sweep.py:_BEST_MODEL.
# ---------------------------------------------------------------------------
_CONNECTOFORMER_BEST = {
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

_CONNECTOFORMER_TOKENS_ONLY = {
    **_CONNECTOFORMER_BEST,
    "include_morpho_summary": False,
}

_CONNECTOFORMER_BEST_ARBOR_LOGBARRIER = {
    **_CONNECTOFORMER_BEST,
    "concat_arbor_overlap": True,
    "concat_arbor_overlap_resolution": 128,
    "concat_arbor_overlap_hidden_dim": 16,
    "arbor_fusion_mode": "log_barrier",
    "arbor_penalty_beta": 1.0,
    "arbor_penalty_tau": 1e-4,
    "arbor_penalty_eps": 1e-8,
}

# Models in arm-order (cheapest first, expensive last). Same set as the
# spatial-split arms of configs/final_models_sweep.py for paired comparison.
MODELS = [
    # --- Rule-based baselines (deterministic; ~1 min each) ---
    ("hemilineage",        {"baseline_mode": "hemilineage"}),
    ("soma_proximity",     {"baseline_mode": "soma_proximity"}),
    ("arbor_overlap",      {"baseline_mode": "arbor_overlap"}),
    # --- Learned MLP baselines (~30 min each) ---
    ("mlp_token_stats_no_cond", {"baseline_mode": "mlp_token_stats_no_cond",
                                  "epochs": 500}),
    ("mlp_morpho",         {"baseline_mode": "mlp_morpho", "epochs": 500}),
    ("mlp_token_stats_morpho", {"baseline_mode": "mlp_token_stats_morpho",
                                 "epochs": 500}),
    # --- Connectoformer (~24h each) ---
    ("connectoformer_best",        _CONNECTOFORMER_BEST),
    ("connectoformer_tokens_only", _CONNECTOFORMER_TOKENS_ONLY),
    ("connectoformer_best_with_arbor_logbarrier",
     _CONNECTOFORMER_BEST_ARBOR_LOGBARRIER),
]

# ---------------------------------------------------------------------------
# Generate sweep arms: model x seed.
# ---------------------------------------------------------------------------
SWEEP = []
for model_name, model_overrides in MODELS:
    for seed in SEEDS:
        SWEEP.append({
            "name": f"ball_{model_name}_seed{seed}",
            "overrides": {
                **_COMMON_BALL,
                **model_overrides,
                "random_seed": seed,
            },
        })
