"""Configuration dataclass for Morphology Encoder."""

from dataclasses import dataclass


@dataclass
class MorphoEncoderConfig:
    """All hyperparameters for the Morphology Encoder."""

    # --- Skeleton representation ---
    k_nodes: int = 128                # FPS-subsampled nodes per neuron
    node_feat_dim: int = 15           # 15D: rel_pos(3), geodesic, depth, bifurc, curvature,
                                      #       radius, branch_index, subtree_size,
                                      #       parent_edge_len, branch_angle, child_angle_ratio,
                                      #       torsion, sibling_count

    # --- Branch-segment tokenization ---
    use_branch_tokens: bool = False   # segment-level tokens instead of node-level
    k_branches: int = 128             # max segments per neuron (FPS-subsampled)
    branch_feat_dim: int = 15         # per-segment feature dim
    # Feature layout:
    #   0-2:   direction (local frame)
    #   3-14:  length, tortuosity, Strahler, angles, etc.
    #   15-17: segment midpoint position (soma-centered, extent-normalized)
    #          — only when include_segment_positions=True
    include_segment_positions: bool = False  # append 3D positions at dims 15-17
    tree_pe_max_depth: int = 32       # max tree depth for TreePathPositionalEncoding
    tree_pe_max_children: int = 8     # max child index for TreePathPositionalEncoding
    use_tree_pe: bool = True          # gate the tree-path positional encoding entirely
                                      # (False = encoder runs without depth/child-rank embeddings,
                                      # used to ablate the L_tree term in the four-term decomposition)

    # --- Global conditioning ---
    n_neuroblasts: int = 234          # hemilineage + neuropil + ungrouped groups
    hemi_embed_dim: int = 16          # learned hemilineage embedding dimension
    n_nt_features: int = 6            # neurotransmitter probability channels
    n_soma_features: int = 3          # normalized soma position
    n_cable_features: int = 1         # log cable length
    include_neuroblast_id: bool = False  # include neuroblast embedding in conditioning
    include_nt_probs: bool = False       # include NT probability vector in conditioning
    include_soma_position: bool = False  # include soma position in conditioning
    include_cable_length: bool = False   # include log cable length in conditioning
    include_flow: bool = False            # include flow type embedding in conditioning
    include_connectivity_tags: bool = False  # include binary connectivity tags in conditioning
    include_morpho_summary: bool = False     # include 25D hand-crafted SWC features in conditioning
    n_flow_classes: int = 4               # intrinsic=0, afferent=1, efferent=2, unknown=3
    flow_embed_dim: int = 8               # learned flow type embedding dimension
    n_connectivity_tags: int = 8          # binary tag features (raw, no embedding)
    conditioning_dim: int = 0         # auto-computed in __post_init__

    @classmethod
    def from_dict(cls, values: dict) -> "MorphoEncoderConfig":
        """Build a config from a saved dict (e.g. a checkpoint's ``config``).

        Unknown keys are ignored; keys of removed research features are
        accepted only when they leave that feature disabled.
        """
        from .legacy import check_removed_fields
        valid = cls.__dataclass_fields__
        check_removed_fields({k: v for k, v in values.items() if k not in valid})
        return cls(**{k: v for k, v in values.items() if k in valid})

    def __post_init__(self):
        """Auto-compute conditioning_dim from enabled components."""
        self.conditioning_dim = (
            (self.hemi_embed_dim if self.include_neuroblast_id else 0)
            + (self.n_nt_features if self.include_nt_probs else 0)
            + (self.n_soma_features if self.include_soma_position else 0)
            + (self.n_cable_features if self.include_cable_length else 0)
            + (self.flow_embed_dim if self.include_flow else 0)
            + (self.n_connectivity_tags if self.include_connectivity_tags else 0)
            + (25 if self.include_morpho_summary else 0)
        )

        # Traversal ordering validation.
        if self.traversal_order not in ("dfs", "bfs"):
            raise ValueError(
                f"traversal_order must be 'dfs' or 'bfs', got '{self.traversal_order}'")

        # Validation-split + early-stop wiring.
        if not (0.0 <= self.val_frac < 1.0):
            raise ValueError(
                f"val_frac must be in [0.0, 1.0), got {self.val_frac!r}")
        if self.early_stop_patience < 0:
            raise ValueError(
                f"early_stop_patience must be >= 0, got {self.early_stop_patience!r}")
        if self.early_stop_patience > 0 and self.val_frac <= 0.0:
            raise ValueError(
                "early_stop_patience > 0 requires val_frac > 0 (need a held-out "
                "split to detect non-improvement without test selection bias)")
        if self.early_stop_metric not in ("val_auroc",):
            raise ValueError(
                f"early_stop_metric must be 'val_auroc', got {self.early_stop_metric!r}")

        # Auto-expand branch_feat_dim when segment positions are enabled.
        if self.include_segment_positions and self.branch_feat_dim == 15:
            self.branch_feat_dim = 18


        if self.hierarchical_summary_tokens < 0:
            raise ValueError("hierarchical_summary_tokens must be >= 0")
        if self.hierarchical_summary_tokens > 0:
            if not self.use_branch_tokens:
                raise ValueError(
                    "hierarchical_summary_tokens > 0 requires use_branch_tokens=True")
            if not self.variable_length_branches:
                raise ValueError(
                    "hierarchical_summary_tokens > 0 currently requires "
                    "variable_length_branches=True")

        # Unified synapse supervision validation.
        if self.synapse_node_weight > 0 and not self.cross_attention_scorer:
            raise ValueError(
                "synapse_node_weight > 0 requires cross_attention_scorer=True")
        if self.synapse_node_loss_type not in ("bce", "soft_distribution"):
            raise ValueError(
                "synapse_node_loss_type must be 'bce' or 'soft_distribution'")
        if self.synapse_node_soft_sigma < 0:
            raise ValueError("synapse_node_soft_sigma must be >= 0")
        if self.synapse_node_pre_soft_sigma < 0 and self.synapse_node_pre_soft_sigma != -1:
            raise ValueError("synapse_node_pre_soft_sigma must be -1 or >= 0")
        if self.synapse_node_post_soft_sigma < 0 and self.synapse_node_post_soft_sigma != -1:
            raise ValueError("synapse_node_post_soft_sigma must be -1 or >= 0")
        if self.synapse_node_pre_loss_weight <= 0:
            raise ValueError("synapse_node_pre_loss_weight must be > 0")
        if self.synapse_node_post_loss_weight <= 0:
            raise ValueError("synapse_node_post_loss_weight must be > 0")
        if not 0.0 <= self.synapse_node_label_smoothing < 1.0:
            raise ValueError(
                "synapse_node_label_smoothing must be in [0, 1)")
        if self.synapse_marginal_topk <= 0:
            raise ValueError("synapse_marginal_topk must be > 0")
        if self.synapse_node_min_syn < 0:
            raise ValueError("synapse_node_min_syn must be >= 0")
        if self.synapse_node_eval_phys_radius < 0:
            raise ValueError("synapse_node_eval_phys_radius must be >= 0")
        if self.synapse_ranking_pre_weight <= 0:
            raise ValueError("synapse_ranking_pre_weight must be > 0")
        if self.synapse_ranking_post_weight <= 0:
            raise ValueError("synapse_ranking_post_weight must be > 0")

        # Cross-attention scorer memory-budget validation.
        if self.cross_attn_score_k < 0:
            raise ValueError("cross_attn_score_k must be >= 0")
        if self.cross_attn_reduce_chunk_k <= 0:
            raise ValueError("cross_attn_reduce_chunk_k must be > 0")
        if self.cross_attn_pair_summary_readout and not self.cross_attention_scorer:
            raise ValueError(
                "cross_attn_pair_summary_readout requires cross_attention_scorer=True")
        if self.cross_attn_pair_summary_hidden_dim <= 0:
            raise ValueError("cross_attn_pair_summary_hidden_dim must be > 0")
        if self.cross_attn_pair_summary_readout and self.synapse_derived_connectivity:
            raise ValueError(
                "cross_attn_pair_summary_readout and synapse_derived_connectivity "
                "are alternative cross-derived connectivity readouts; enable one")
        if self.cross_attn_group_max_neurons < 0:
            raise ValueError("cross_attn_group_max_neurons must be >= 0")
        if self.cross_attn_group_max_pairs < 0:
            raise ValueError("cross_attn_group_max_pairs must be >= 0")
        if self.cross_attn_proximity_mode not in ("centroid", "pairwise"):
            raise ValueError(
                "cross_attn_proximity_mode must be 'centroid' or 'pairwise'")

    # --- Transformer ---
    d_model: int = 64                 # model dimension
    n_heads: int = 4                  # attention heads
    n_layers: int = 4                 # transformer blocks
    ffn_dim: int = 128                # feedforward hidden dim (2x d_model)
    dropout: float = 0.1             # dropout rate

    # --- Connectivity scorer ---
    embedding_dim: int = 64           # final neuron embedding dimension
    scorer_hidden_dim: int = 64       # NeuronProjector hidden dim
    learned_summary_slots: int = 0    # 0 = disabled; otherwise learned pooling slots for connectivity

    # --- Cross-attention scorer ---
    cross_attention_scorer: bool = False   # per-pair cross-attention scoring
    cross_attn_n_layers: int = 1           # cross-attention blocks
    cross_attn_n_heads: int = 4            # attention heads in cross-attention
    cross_attn_ffn_dim: int = 256          # FFN hidden dim in cross-attention
    cross_attn_emb_dim: int = 16           # per-node embedding dim for scoring
    cross_attn_temp_init: float = 1.0      # initial temperature for scoring
    cross_attn_chunk_size: int = 512       # pairs per forward chunk
    synapse_derived_connectivity: bool = False  # derive connectivity score from synapse marginals (aligns the two tasks)
    cross_attn_pair_summary_readout: bool = False  # append cross-attended summary tokens for conn logits
    cross_attn_pair_summary_hidden_dim: int = 128  # MLP width for pair-summary readout
    cross_attn_score_k: int = 0            # if >0, subsample to at most K tokens per neuron for cross scoring
    cross_attn_reduce_chunk_k: int = 128   # tile size for streamed similarity reductions
    cross_attn_group_max_neurons: int = 256  # max unique neurons per streamed training group
    cross_attn_group_max_pairs: int = 256    # max pair count per streamed training group (0 = unlimited)
    cross_attn_proximity_sampling: bool = False  # proximity-aware token selection (needs segment positions)
    cross_attn_proximity_mode: str = "centroid"  # "centroid" or tiled pairwise min-distance selection
    stream_cross_attn_training: bool = False  # stream wide cross/hybrid conn training over pair groups
    dense_subset_training: bool = False    # sample neuron subset first, then mine many within-subset pairs
    dense_subset_anchor_frac: float = 0.0  # if >0, anchor dense subsets on this fraction of globally sampled pairs
    dense_subset_uniform_fill_frac: float = 0.0  # reserve this fraction of subset slots for uniform coverage fill
    hybrid_cross_scorer: bool = False      # pooled + cross-attention mixing
    # Late-fusion arbor-overlap injection: replace the simple
    # alpha * pooled + (1-alpha) * cross blend in HybridCrossScorer
    # with a small MLP that takes (pooled, cross, arbor_overlap) -> logit.
    # Arbor is fixed (precomputed CSR), no gradient through it. The MLP
    # is trained end-to-end so the model learns when to lean on arbor.
    concat_arbor_overlap: bool = False
    concat_arbor_overlap_resolution: int = 128  # voxel grid R^3 for CSR
    concat_arbor_overlap_hidden_dim: int = 16   # fusion MLP hidden width
    # How HybridCrossScorer uses arbor overlap when concat_arbor_overlap=True:
    #   "mlp": learned late fusion MLP([pooled, cross, arbor]) -> logit
    #   "softplus_penalty": morph_score - beta * softplus((tau - arbor) / temp)
    #   "log_barrier": morph_score + beta * min(0, log(arbor / tau))
    # These penalty modes treat arbor as a one-sided feasibility prior:
    # low/no overlap is penalized, but high overlap does not boost a pair.
    arbor_fusion_mode: str = "mlp"
    arbor_penalty_beta: float = 1.0
    arbor_penalty_tau: float = 1e-4
    arbor_penalty_temp: float = 1e-4
    arbor_penalty_eps: float = 1e-8

    # --- Attention mode ---
    use_causal_mask: bool = True      # False = bidirectional (BERT-like)

    # --- Training ---
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 0            # linear warmup epochs (0 = no warmup)
    epochs: int = 500
    batch_size: int = 256             # neurons per encoding batch
    varlen_chunk_token_budget: int = 0  # 0 = use batch_size * 512 heuristic
    conn_subset_size: int = 8192      # neurons re-encoded with gradient for connectivity
    n_pos_pairs: int = 8192           # positive pairs per connectivity batch
    n_neg_pairs: int = 8192           # negative pairs per connectivity batch
    conn_weight: float = 1.0          # connectivity loss weight
    conn_onset: int = 0               # epoch at which conn_weight activates (0 = from start)
    conn_split_mode: str = "neuron_holdout"
    cv_fold: int = 0                  # which fold (0-3) when conn_split_mode == "cv_4fold"
    spatial_ball_n_seeds: int = 20    # number of ball centers (random somas) when split_mode == "spatial_ball"
    spatial_ball_radius: float = 100_000.0  # ball radius in nm; somas within radius of any seed = train
    group_split_n_folds: int = 5      # whole-group folds for lineage/morphology-motif holdout
    group_split_seed: int = 20260726  # fixed independently of optimization seed
    motif_n_clusters: int = 32        # morphology-only families for motif-disjoint holdout
    hard_negative_frac: float = 0.5   # fraction of negatives from KNN
    # --- Validation split (carved from train) ---
    # val_frac > 0 enables a held-out val partition for unbiased best-checkpoint
    # selection and early stopping. val neurons are drawn uniformly from the
    # train pool *after* the train/test split is decided, so val is always
    # disjoint from both. Setting val_frac=0.0 preserves the legacy behavior
    # of selecting `best.pt` by test_auroc (selection bias on test).
    val_frac: float = 0.0
    # If > 0, training breaks after this many *eval cycles* (i.e. ~patience *
    # eval_every epochs) without improvement on the early-stop metric.
    # Requires val_frac > 0. Default 0 = disabled.
    early_stop_patience: int = 0
    # Metric used for best-ckpt selection and early-stopping when val_frac > 0.
    # Currently only "val_auroc" is supported; field reserved for future
    # alternates (e.g. "val_hard_neg_auroc").
    early_stop_metric: str = "val_auroc"
    probe_epochs: int = 0             # if >0, freeze encoder after training and train only scorer

    # --- Synapse ranking loss ---
    synapse_ranking_margin: float = 1.0  # margin for ranking loss
    synapse_ranking_weight: float = 0.1  # weight of ranking loss (added to conn_loss)
    synapse_ranking_train_max_pairs: int = 256  # cap positive pairs used by ranking loss per step (0 = all)

    # --- Evaluation ---
    eval_every: int = 10
    fast_eval_every: int = 0        # 0 = fallback to eval_every
    full_eval_every: int = 0        # 0 = fallback to eval_every
    log_every: int = 5
    eval_n_pos: int = 2048
    eval_n_neg: int = 2048
    arbor_overlap_resolution: int = 128  # voxel grid resolution for overlap baseline/eval

    # --- Logging ---
    wandb_project: str = ""
    wandb_run_name: str = ""
    wandb_entity: str = ""
    wandb_group: str = ""

    # --- Reproducibility ---
    random_seed: int = 42

    # --- Data ---
    swc_dir: str = ""                 # path to SWC dir (empty = auto-detect)
    cache_dir: str = ""               # cache dir for processed sequences (empty = flywire_data/)

    # --- Per-node synapse location prediction ---
    synapse_node_weight: float = 0.0          # 0 = disabled; per-node BCE loss weight
    synapse_node_train_max_pairs: int = 64    # max labeled synapse pairs per training step (0 = all)
    synapse_node_loss_type: str = "bce"       # "bce" or "soft_distribution"
    synapse_node_soft_sigma: float = 0.0      # Gaussian smoothing width in normalized coords (0 = none)
    synapse_node_pre_soft_sigma: float = -1.0   # side override; <0 uses synapse_node_soft_sigma
    synapse_node_post_soft_sigma: float = -1.0  # side override; <0 uses synapse_node_soft_sigma
    synapse_node_pre_loss_weight: float = 1.0   # side weight inside syn-node auxiliary loss
    synapse_node_post_loss_weight: float = 1.0  # >1 supplements consistently weaker post-side signal
    synapse_node_label_smoothing: float = 0.0  # uniform smoothing for distributional localization targets
    synapse_marginal_topk: int = 5            # top-K targets per source node when computing
                                              # synapse marginals (was hardcoded =5).
                                              # Higher values reduce signal pruning at dense pairs.
    synapse_node_min_syn: int = 5             # minimum (label_sum) per pair to receive syn-node
                                              # supervision during main training.
    synapse_node_eval_phys_radius: float = 0.05  # normalized-coordinate radius for soft physical R@10

    # --- Ranking side weights: loss = (w_pre * L_pre + w_post * L_post) / (w_pre + w_post) ---
    synapse_ranking_pre_weight: float = 1.0  # side weight in ranking aggregation
    synapse_ranking_post_weight: float = 1.0 # >1 emphasizes post-side ranking violations

    # --- Ablation ---
    strip_node_spatial: bool = False  # zero out rel_pos (cols 0-2) AND abs pos (cols 15-17)
    strip_node_abs_position: bool = False  # zero out only abs pos (cols 15-17), keep
                                           # local directions and scalar morphometrics

    # --- Connectivity task ---
    directed: bool = False            # directed (pre→post) instead of undirected pairs
    k_visible: int = 0                # if >0, truncate skeleton to first k_visible nodes at eval
                                      # (0 = use all k_nodes, for morphology completion experiment)

    # --- Baselines ---
    shuffle_morphology: bool = False  # shuffle skeleton-neuron assignment
    baseline_mode: str = ""           # "" | "hemilineage" | "soma_proximity" | "arbor_overlap"
                                      # | "mlp_hemi" | "mlp_soma" | "mlp_global"
                                      # | "mlp_morpho" | "mlp_morpho_global"
                                      # | "mlp_morpho_nospatial"
                                      # | "mlp_token_stats" | "mlp_token_stats_no_cond"
                                      # | "mlp_token_stats_soma" | "mlp_token_stats_morpho"

    # --- Device ---
    use_amp: bool = True              # bfloat16 autocast on CUDA (~1.5-2x H100 speedup;
                                      # trainer auto-disables for non-CUDA devices)
    use_compile: bool = True          # torch.compile encoder on CUDA
    gradient_checkpointing: bool = False  # checkpoint transformer blocks to reduce memory

    # --- Variable-length branches ---
    variable_length_branches: bool = True   # use all segments (up to max), no FPS truncation
    max_branch_segments: int = 32768        # cap for variable-length mode (cache filename)
    varlen_max_k: int = 0                   # exclude neurons above this K from training (0 = no limit)
    hierarchical_summary_tokens: int = 0    # if >0, append up to this many subtree-summary tokens in varlen branch mode

    # --- Traversal ordering ---
    traversal_order: str = "dfs"         # "dfs" or "bfs" — token ordering for branch sequences
