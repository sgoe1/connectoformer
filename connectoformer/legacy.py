"""Loading checkpoints produced by the pre-release research code.

The research code that trained the paper's checkpoints also contained
experimental features that are not part of Connectoformer (generative
decoders, alternative scorers, auxiliary heads, ...). Those features were
removed from this release, but saved checkpoints still carry their config
fields and, for modules that were always constructed, a few unused weights.

This module lets such checkpoints load cleanly, and refuses any checkpoint
that actually enabled a removed feature (it could not be reproduced by this
code).
"""

from typing import Any, Dict, Iterable, Tuple

# Sentinel: the field configured a removed feature but cannot enable it alone
# (e.g. a hidden size), so any value is acceptable.
ANY = object()

# Removed config field -> value that means "feature disabled".
REMOVED_CONFIG_FIELDS: Dict[str, Any] = {
    # Generative / reconstruction research code.
    # Whole-neuron VAE bottleneck and pretraining init from a VAE/AR checkpoint.
    "use_vae": False, "vae_latent_dim": ANY, "vae_weight": ANY,
    "vae_beta_warmup": ANY, "vae_free_bits": ANY, "vae_inject_z": ANY,
    "vae_detach_z": ANY, "vae_freeze": ANY, "pretrain_checkpoint": "",
    # Per-bifurcation CVAE.
    "use_bifurc_vae": False, "bifurc_vae_z_dim": ANY, "bifurc_vae_hidden_dim": ANY,
    "bifurc_vae_kl_weight": ANY, "bifurc_vae_recon_weight": ANY,
    "bifurc_vae_free_bits": ANY, "bifurc_vae_checkpoint": ANY,
    "bifurc_vae_freeze": ANY, "bifurc_vae_inject_z": ANY,
    "bifurc_vae_prior_inject": ANY, "bifurc_vae_batch_size": ANY,
    # VQ-VAE discrete branch tokens.
    "use_vq_tokens": False, "vq_codebook_path": ANY, "vq_n_codes": ANY,
    "vq_label_smoothing": ANY, "vq_temperature": ANY, "vq_top_k": ANY,
    # Walk (root-to-leaf path) tokenization.
    "use_walk_tokens": False, "n_walks": ANY, "max_walk_len": ANY,
    "max_walk_seq_len": ANY, "walk_pe_max_walks": ANY, "walk_pe_max_steps": ANY,
    # Next-token / point-cloud reconstruction losses and decoders.
    "recon_weight": 0.0, "chamfer_weight": 0.0, "chamfer_bwd_ratio": ANY,
    "use_sinkhorn": False, "sinkhorn_epsilon": ANY, "sinkhorn_iters": ANY,
    "recon_decoder_hidden": ANY, "full_swc_chamfer_weight": 0.0,
    "max_swc_nodes": ANY,
    # predict_delta_pos only sized the (removed) next-token head.
    "predict_delta_pos": ANY,
    # Tree-structured decoder and morphology priors on reconstructions.
    "tree_decoder": False, "tree_decoder_depth": ANY, "tree_decoder_hidden": ANY,
    "tree_decoder_branch_temp": ANY, "tree_decoder_gw_survival": ANY,
    "tree_decoder_relative_pos": ANY, "tree_decoder_min_alive_frac": ANY,
    "repulsion_weight": 0.0, "repulsion_sigma": ANY, "coverage_weight": 0.0,
    "min_wiring_weight": 0.0, "ar_self_avoidance": False,
    # Tree-structured autoregressive generation.
    "tree_ar": False, "tree_ar_term_weight": ANY, "tree_ar_gw_base_logit": ANY,
    "tree_ar_gw_decay_init": ANY, "tree_ar_temperature": ANY,
    "tree_ar_budget_features": False, "tree_ar_hard_constraints": ANY,
    "tree_ar_min_segments": ANY, "tree_ar_deterministic_termination": ANY,
    "tree_ar_feature_loss_dims": ANY,
    # Prefix-summary distillation for causal AR encoders.
    "ar_summary_weight": 0.0, "ar_summary_min_frac": ANY, "ar_summary_max_frac": ANY,
    # Scheduled sampling for AR training.
    "use_scheduled_sampling": False, "ss_start_epoch": ANY, "ss_end_epoch": ANY,
    "ss_replace_prob": ANY, "ss_every_n_epochs": ANY, "ss_contiguous": ANY,

    # Alternative scorers and auxiliary heads.
    # Node-level scorer and the old pooled+node hybrid scorer (HybridScorer,
    # not the paper's HybridCrossScorer).
    "node_level_scorer": False, "hybrid_scorer": False, "node_scorer_dim": ANY,
    "node_scorer_k": ANY, "node_scorer_chunk_size": ANY, "node_scorer_agg": ANY,
    "node_scorer_temp_init": ANY,
    # Pair contact / arbor-overlap prediction head.
    "contact_weight": 0.0, "contact_onset": ANY, "contact_n_pairs": ANY,
    "contact_overlap_threshold": ANY, "contact_overlap_candidate_multiplier": ANY,
    "contact_head_hidden_dim": ANY,
    # Gradient-cache training (cached hidden states, scorer-only updates).
    "gradient_cache_training": False, "gradient_cache_refresh_every": ANY,
    "gradient_cache_score_k": ANY,
    # Structured neighborhood ranking loss on similarity-matrix entries.
    "structured_ranking_weight": 0.0, "structured_ranking_sigma": ANY,
    "structured_ranking_nbr_threshold": ANY, "structured_ranking_margin_intra": ANY,
    "structured_ranking_margin_inter": ANY, "structured_ranking_inter_weight": ANY,
    "structured_ranking_max_pairs": ANY,
    # Global latent bottleneck and morpho-summary prediction heads.
    "global_latent_tokens": 0, "global_latent_layers": ANY,
    "global_latent_n_heads": ANY, "global_latent_ffn_dim": ANY,
    "global_latent_summary_weight": 0.0, "global_latent_summary_neurons": ANY,
    "morpho_summary_prediction_weight": 0.0,
    # Token-type embedding and tree-distance attention bias.
    "use_token_type_embedding": False, "tree_attention_bias": False,
    # Cross-attention extras: spatial distance bias, dual localization heads,
    # asymmetric score_k.
    "cross_attn_spatial_bias": False, "cross_attn_dual_sim_loc": False,
    "cross_attn_pre_score_k": 0, "cross_attn_post_score_k": 0,
    # Loss balancing.
    "uncertainty_weighting": False, "use_pcgrad": False,
    # Per-node synapse-density input channels, syn-count positive weighting,
    # and the Chamfer synapse-location decoder.
    "include_synapse_density": False, "synapse_weight_positive": False,
    "synapse_chamfer_weight": 0.0, "synapse_chamfer_k": ANY,
    "synapse_decoder_hidden": ANY,
    # Post-training synapse fine-tuning stage.
    "synapse_finetune_epochs": 0, "synapse_finetune_lr": ANY,

    # Remaining dead research features.
    # Yoo et al. subtype-level CAM gene-expression conditioning.
    "include_yoo_cam": False, "n_yoo_cam_features": ANY,
    "yoo_cam_feature_path": ANY, "shuffle_yoo_cam": False,
    # Training-time augmentations (sibling swap, SO(3) rotation, jitter).
    "augment_sibling_swap": False, "sibling_swap_prob": ANY,
    "augment_rotation": False, "augment_jitter": False, "jitter_std": ANY,
    # DFS sequence-position embedding added to the tree-path PE.
    "tree_pe_seq_pos": False,
    # Alternative cross-attention aggregations (only log-mean-exp remains).
    "cross_attn_agg": "logmeanexp", "node_scorer_topk": ANY,
    # Random (non-endpoint-bucketed) streamed pair grouping.
    "cross_attn_stream_grouping": "endpoint",
    # Symmetric (max / gap) ranking-loss variants.
    "synapse_ranking_symmetric": "off", "synapse_ranking_gap_weight": ANY,
    # Synapse-node loss variants: log-count pair weighting, full-token pass,
    # and detaching the encoder from the ranking loss.
    "synapse_node_count_weight": False, "synapse_node_full_tokens": False,
    "synapse_ranking_detach_proj": False,
    # Never read by any code (the synapse temperature is initialized at 1.0).
    "cross_attn_syn_temp_init": ANY,
}

# State-dict key prefixes of modules that were constructed by the research
# code but never used by any Connectoformer configuration.
DROPPED_STATE_PREFIXES: Tuple[str, ...] = (
    # Generative / reconstruction: next-token head (always built, unused by
    # bidirectional connectivity models).
    "next_node_head",
    # Alternative scorers / auxiliary heads: trunk summary projection (fed only
    # the contact head), the always-built causal-mask buffer (used only by the
    # tree-attention-bias path), and the spatial-bias coefficient of the
    # cross-attention scorer (registered under both owners when hybrid).
    "summary_proj",
    "causal_mask",
    "cross_scorer.log_spatial_alpha",
    "hybrid_cross.cross_scorer.log_spatial_alpha",
)


def _is_disabled(value: Any, disabled: Any) -> bool:
    if disabled is ANY or value == disabled:
        return True
    # Treat falsy encodings of "off" as equivalent (False / 0 / 0.0 / "" / None / ()).
    return not value and not disabled


def check_removed_fields(values: Dict[str, Any]) -> None:
    """Raise if ``values`` enables a feature that was removed from this release.

    Fields that are unknown to both the current config and the registry are
    ignored: they belong to features retired before the paper's experiments.
    """
    enabled = {
        name: value for name, value in values.items()
        if name in REMOVED_CONFIG_FIELDS
        and not _is_disabled(value, REMOVED_CONFIG_FIELDS[name])
    }
    if enabled:
        raise ValueError(
            "Checkpoint/config enables research features that are not part of "
            f"this release: {enabled}"
        )


def strip_dropped_keys(state_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
    """Remove weights of modules that no longer exist. Returns (state_dict, dropped)."""
    dropped = [k for k in state_dict if _matches(k, DROPPED_STATE_PREFIXES)]
    return {k: v for k, v in state_dict.items() if k not in set(dropped)}, dropped


def _matches(key: str, prefixes: Iterable[str]) -> bool:
    key = key.replace("_orig_mod.", "")
    return any(key == p or key.startswith(p + ".") for p in prefixes)
