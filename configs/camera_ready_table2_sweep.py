"""Camera-ready three-split study: paper Tables 1-2 and the learned-overlap,
complete-results and paired-effects tables in Appendices C-D.

This is the main evaluation protocol of the paper. The older single-partition
sweeps (``final_models_sweep.py``, ``final_baselines_sweep.py``,
``final_ball_sweep.py``, ``neurips_validation*_sweep.py``) are kept only for
the earlier benchmark reported in Appendix L.

Design (300 training arms; three rule baselines are scored on the same
30 evaluation panels without training):

- 10 recipes (``RECIPES``): 54-D token-statistics MLP, 25-D summary MLP,
  79-D combined MLP, tokens-only Connectoformer, summary-conditioned
  Connectoformer; the 25-D MLP, 79-D MLP and conditioned Connectoformer with
  the fixed arbor prior; the 79-D MLP and conditioned Connectoformer with
  learned overlap.
- Random: ``cv_4fold``, 5 partition seeds x 4 folds = 20 runs per recipe.
- Region: ``spatial_inverse_bridgeval`` (train central+other superclasses,
  test optic lobe, select on held-out visual projection/centrifugal bridge
  neurons), 5 optimization seeds on one fixed partition.
- Ball: ``spatial_ball`` with 30 centers and a 75 um radius, 5 seeds that
  vary both partition and optimization.

Every arm uses val_frac 0.10, selects ``best.pt`` on validation AUROC every
25 epochs and stops after 10 evaluations without improvement (1000-epoch
safety cap). Test labels are never used for selection or early stopping.
``NUMERICAL_POLICY`` is applied by ``scripts/run_camera_ready_study.py``:
explicit BF16 CUDA autocast for Transformers with FP32 parameters/optimizer
state and no gradient scaling, FP32 MLPs, deterministic algorithms, and a
guard against non-finite gradients before every optimizer update.

Arm indices are fixed: never renumber or filter this list. Run arms with
``scripts/run_camera_ready_study.py`` (Slurm: ``run_camera_ready_study.slurm``),
not ``train_morpho_encoder.py``: the study runner adds the frozen evaluation
panels, the shared <=2048-token population, the MLP training loop and the
numerical policy that the paper's numbers depend on.

Usage:
    python configs/camera_ready_table2_sweep.py          # print all arms
"""

import json

SWEEP_NAME = "camera_ready_table2_v3_20261007"
BASE_CONFIG = "configs/base_config.py"
NUMERICAL_POLICY = {"transformer_autocast": "bfloat16", "gradient_scaling": False,
                    "parameters_optimizer": "float32", "mlp": "float32",
                    "deterministic_algorithms": True, "cublas_workspace_config": ":4096:8"}
SEEDS = (42, 137, 256, 512, 1024)
COMMON = {
    "directed": True, "variable_length_branches": True,
    "varlen_max_k": 2048, "hierarchical_summary_tokens": 16,
    "include_neuroblast_id": False, "include_nt_probs": False,
    "include_soma_position": False, "include_connectivity_tags": False,
    "include_flow": False, "include_cable_length": False,
    "epochs": 1000, "lr": 3e-4, "val_frac": 0.10,
    "early_stop_patience": 10, "eval_every": 25,
    "fast_eval_every": 25, "full_eval_every": 50,
    "eval_n_pos": 2048, "eval_n_neg": 2048,
    "n_pos_pairs": 16384, "n_neg_pairs": 16384,
    "conn_subset_size": 10240, "hard_negative_frac": 0.5,
    "cross_attn_score_k": 256, "cross_attn_proximity_sampling": False,
    "hybrid_cross_scorer": True, "cross_attn_pair_summary_readout": False,
    "include_morpho_summary": True, "synapse_node_weight": 0.02,
    "synapse_node_loss_type": "soft_distribution",
    "synapse_node_train_max_pairs": 64, "synapse_node_soft_sigma": 0.0,
    "synapse_node_label_smoothing": 0.0, "synapse_ranking_weight": 0.1,
    "synapse_ranking_train_max_pairs": 256,
    "concat_arbor_overlap": False, "concat_arbor_overlap_resolution": 128,
    "arbor_overlap_resolution": 128, "concat_arbor_overlap_hidden_dim": 16,
    "arbor_penalty_beta": 1.0, "arbor_penalty_tau": 1e-4,
    "arbor_penalty_eps": 1e-8, "arbor_fusion_mode": "mlp",
}
MLP = {"synapse_node_weight": 0.0, "synapse_ranking_weight": 0.0}
RECIPES = {
    "mlp54": {**MLP, "baseline_mode": "mlp_token_stats_no_cond"},
    "mlp25": {**MLP, "baseline_mode": "mlp_morpho"},
    "mlp79": {**MLP, "baseline_mode": "mlp_token_stats_morpho"},
    "tokens": {"include_morpho_summary": False},
    "conditioned": {},
    "mlp25_fixed": {**MLP, "baseline_mode": "mlp_morpho",
                    "concat_arbor_overlap": True, "arbor_fusion_mode": "log_barrier"},
    "mlp79_fixed": {**MLP, "baseline_mode": "mlp_token_stats_morpho",
                    "concat_arbor_overlap": True, "arbor_fusion_mode": "log_barrier"},
    "conditioned_fixed": {"concat_arbor_overlap": True, "arbor_fusion_mode": "log_barrier"},
    "mlp79_learned": {**MLP, "baseline_mode": "mlp_token_stats_morpho",
                      "concat_arbor_overlap": True},
    "conditioned_learned": {"concat_arbor_overlap": True},
}
SPLITS = {
    "random": {"conn_split_mode": "cv_4fold"},
    "region": {"conn_split_mode": "spatial_inverse_bridgeval"},
    "ball": {"conn_split_mode": "spatial_ball", "spatial_ball_n_seeds": 30,
             "spatial_ball_radius": 75000.0},
}
SWEEP = []
for recipe, recipe_config in RECIPES.items():
    for split, split_config in SPLITS.items():
        for seed in SEEDS:
            for fold in (range(4) if split == "random" else [None]):
                panel = f"{split}__seed{seed}" + (f"__fold{fold}" if fold is not None else "")
                overrides = {**COMMON, **recipe_config, **split_config, "random_seed": seed}
                if fold is not None:
                    overrides["cv_fold"] = fold
                SWEEP.append({"index": len(SWEEP), "name": f"{recipe}__{panel}",
                              "recipe": recipe, "split": split, "seed": seed,
                              "fold": fold, "panel": panel, "overrides": overrides})

if __name__ == "__main__":
    print(json.dumps({"study": SWEEP_NAME, "training_arms": len(SWEEP),
                      "rule_panels": 30, "arms": SWEEP}, indent=2))
