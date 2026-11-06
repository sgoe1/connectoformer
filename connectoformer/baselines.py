"""Baselines for contextualizing Morphology Encoder AUROC.

Rule-based (no training):
    - evaluate_hemilineage_baseline: same-NB → positive.
    - evaluate_soma_proximity_baseline: closer somas → higher score.
    - evaluate_arbor_overlap_baseline: co-occupancy of voxelized arbors.

Learned MLP (same ConnectivityScorer as morpho encoder):
    - BaselineMLP: MLP encoder on per-neuron features, replaces Transformer.
    - train_mlp_baseline: full train loop, returns train/test AUROC.

Hand-crafted morphology features:
    - extract_morpho_features: 25D per-neuron SWC statistics.
    - Modes "mlp_morpho" and "mlp_morpho_global" in build_baseline_features().

Usage:
    In sweep config, set baseline_mode to one of:
        "hemilineage", "soma_proximity", "arbor_overlap"  — rule-based
        "mlp_hemi", "mlp_soma", "mlp_global"              — learned
        "mlp_morpho", "mlp_morpho_global"                  — learned + morpho
        "mlp_morpho_nospatial"                             — learned + morpho (no spatial)
        "mlp_token_stats", "mlp_token_stats_no_cond",
            "mlp_token_stats_soma"                          — pooled tokens (54D)
        "mlp_token_stats_morpho"                            — pooled tokens (54D) + morpho (25D)
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from connectoformer.model import (
    ConnectivityScorer,
    LearnedArborFusion,
    _compute_eval_metrics,
    apply_arbor_penalty,
)
from connectoformer.pair_sampling import (
    cap_sampled_pairs_to_neuron_budget,
    filter_pairs_by_excluded_neurons,
)


# ---------------------------------------------------------------------------
# Rule-based baselines (no training)
# ---------------------------------------------------------------------------


def _splits_to_evaluate(conn_target, include_val_strat: bool = False) -> list:
    """Return splits to evaluate AUROC on, gated on val availability.

    Rule-based and MLP baselines should report val_auroc when the
    conn_target carries val_pairs (i.e. cfg.val_frac > 0). When val is
    empty, returns ("train", "test") for back-compat with pre-val runs.
    ``include_val_strat`` controls whether val is also included in the
    stratified-eval loop; default False since stratified on small val
    sets is noisy and not paper-load-bearing.
    """
    has_val = bool(getattr(conn_target, "val_pairs", None))
    if not has_val:
        return ["train", "test"]
    return ["train", "val", "test"] if include_val_strat else ["train", "val", "test"]


def _eval_seed_for_split(random_seed: int, split: str) -> int:
    """Stable per-split seed for deterministic evaluation pairs."""
    return int(random_seed) + (10_001 if split == "train" else 20_001)


def _sample_eval_pairs(
    conn_target,
    split: str,
    n_pos: int,
    n_neg: int,
    device: torch.device,
    random_seed: int,
):
    """Sample a deterministic evaluation batch without mutating train RNG."""
    seed = _eval_seed_for_split(random_seed, split)
    if hasattr(conn_target, "sample_batch_seeded"):
        return conn_target.sample_batch_seeded(
            seed, n_pos=n_pos, n_neg=n_neg, device=device, split=split,
        )[:4]
    return conn_target.sample_batch(
        n_pos=n_pos, n_neg=n_neg, device=device, split=split,
    )[:4]


def _token_stats_fixed(node_feats: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Mean/max/std token pooling for fixed-length tensors."""
    mask_f = node_mask.float().unsqueeze(-1)
    n_valid = mask_f.sum(dim=1).clamp(min=1)
    feat_mean = (node_feats * mask_f).sum(dim=1) / n_valid
    masked_feats = node_feats.clone()
    masked_feats[~node_mask] = float("-inf")
    feat_max = masked_feats.max(dim=1).values.clamp(min=-1e6)
    diff_sq = ((node_feats - feat_mean.unsqueeze(1)) ** 2) * mask_f
    feat_std = (diff_sq.sum(dim=1) / n_valid).sqrt()
    return torch.cat([feat_mean, feat_max, feat_std], dim=-1)


def _token_stats_varlen(
    node_features_list,
    strip_absolute_positions: bool = False,
) -> torch.Tensor:
    """Mean/max/std token pooling for variable-length token lists."""
    rows = []
    for feats in node_features_list:
        cur = feats
        if strip_absolute_positions and cur.shape[-1] >= 18:
            cur = cur[:, :15] if cur.shape[-1] == 18 else torch.cat(
                [cur[:, :15], cur[:, 18:]], dim=-1,
            )
        if cur.shape[0] == 0:
            rows.append(torch.zeros(cur.shape[-1] * 3, dtype=cur.dtype))
            continue
        feat_mean = cur.mean(dim=0)
        feat_max = cur.max(dim=0).values
        feat_std = cur.std(dim=0, unbiased=False)
        rows.append(torch.cat([feat_mean, feat_max, feat_std], dim=-1))
    return torch.stack(rows, dim=0)

def evaluate_hemilineage_baseline(
    conn_target,
    neuroblast_ids: torch.Tensor,
    n_pos: int = 8192,
    n_neg: int = 8192,
    device: torch.device = torch.device("cpu"),
    soma_positions: np.ndarray = None,
    weak_pairs=None,
    arbor_overlap_scorer_fn=None,
    random_seed: int = 42,
) -> dict:
    """Score pairs by whether they share the same neuroblast (hemilineage).

    score(i, j) = 1 if neuroblast_ids[i] == neuroblast_ids[j] else 0.
    """
    nb = neuroblast_ids.numpy()

    def _scorer_fn(src, tgt):
        return (nb[src.cpu().numpy()] == nb[tgt.cpu().numpy()]).astype(np.float32)

    results = {}
    for split in _splits_to_evaluate(conn_target):
        pos_src, pos_tgt, neg_src, neg_tgt = _sample_eval_pairs(
            conn_target, split, n_pos, n_neg, device, random_seed,
        )
        pos_scores = _scorer_fn(pos_src, pos_tgt)
        neg_scores = _scorer_fn(neg_src, neg_tgt)
        labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
        scores = np.concatenate([pos_scores, neg_scores])
        results[f"{split}_auroc"] = float(roc_auc_score(labels, scores))

    # Stratified eval on test split.
    if soma_positions is not None:
        from .stratified_eval import evaluate_all_stratified
        nb_np = nb
        strat = evaluate_all_stratified(
            _scorer_fn, conn_target, soma_positions, nb_np,
            device, n_pos, n_neg, weak_pairs, split="test",
            arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
            eval_seed=_eval_seed_for_split(random_seed, "test"),
        )
        for k, v in strat.items():
            results[f"test_{k}"] = v

    return results


def evaluate_soma_proximity_baseline(
    conn_target,
    soma_positions: torch.Tensor,
    n_pos: int = 8192,
    n_neg: int = 8192,
    device: torch.device = torch.device("cpu"),
    neuroblast_ids: np.ndarray = None,
    weak_pairs=None,
    arbor_overlap_scorer_fn=None,
    random_seed: int = 42,
) -> dict:
    """Score pairs by negative Euclidean distance between soma positions.

    score(i, j) = -||pos_i - pos_j||_2  (closer = higher score).
    """
    pos = soma_positions.numpy() if isinstance(soma_positions, torch.Tensor) else soma_positions
    soma_np = pos

    def _scorer_fn(src, tgt):
        s, t = src.cpu().numpy(), tgt.cpu().numpy()
        return -np.linalg.norm(pos[s] - pos[t], axis=1).astype(np.float32)

    results = {}
    for split in _splits_to_evaluate(conn_target):
        pos_src, pos_tgt, neg_src, neg_tgt = _sample_eval_pairs(
            conn_target, split, n_pos, n_neg, device, random_seed,
        )
        pos_scores = _scorer_fn(pos_src, pos_tgt)
        neg_scores = _scorer_fn(neg_src, neg_tgt)
        labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
        scores = np.concatenate([pos_scores, neg_scores])
        results[f"{split}_auroc"] = float(roc_auc_score(labels, scores))

    # Stratified eval on test split.
    if neuroblast_ids is not None:
        from .stratified_eval import evaluate_all_stratified
        nb_np = neuroblast_ids if isinstance(neuroblast_ids, np.ndarray) else neuroblast_ids.numpy()
        strat = evaluate_all_stratified(
            _scorer_fn, conn_target, soma_np, nb_np,
            device, n_pos, n_neg, weak_pairs, split="test",
            arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
            eval_seed=_eval_seed_for_split(random_seed, "test"),
        )
        for k, v in strat.items():
            results[f"test_{k}"] = v

    return results


# ---------------------------------------------------------------------------
# Learned MLP baseline
# ---------------------------------------------------------------------------

class BaselineMLP(nn.Module):
    """MLP encoder + ConnectivityScorer for learned baselines.

    Replaces the Transformer encoder with a simple MLP on per-neuron
    features. Uses the same ConnectivityScorer (bilinear src/tgt scorer)
    as the morpho encoder for a fair comparison.
    """

    def __init__(
        self,
        continuous_dim: int,
        n_neuroblasts: int = 0,
        hemi_embed_dim: int = 16,
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        scorer_hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
        learned_arbor_fusion: bool = False,
        arbor_fusion_hidden_dim: int = 16,
        arbor_feature_scale: float = 1e-4,
    ):
        super().__init__()

        # Optional neuroblast ID embedding (learned end-to-end).
        self.nb_embed = None
        if n_neuroblasts > 0:
            self.nb_embed = nn.Embedding(n_neuroblasts, hemi_embed_dim)
            nn.init.xavier_uniform_(self.nb_embed.weight, gain=0.1)

        input_dim = continuous_dim + (hemi_embed_dim if n_neuroblasts > 0 else 0)

        # Encoder MLP.
        layers = []
        layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
        layers.append(nn.Linear(hidden_dim, embedding_dim))
        self.encoder = nn.Sequential(*layers)

        # Same scorer architecture as morpho encoder.
        self.conn_scorer = ConnectivityScorer(embedding_dim, scorer_hidden_dim, dropout)
        self.arbor_fusion = (
            LearnedArborFusion(
                n_morph_scores=1,
                hidden_dim=arbor_fusion_hidden_dim,
                arbor_scale=arbor_feature_scale,
            )
            if learned_arbor_fusion else None
        )

    def encode(
        self,
        features: Optional[torch.Tensor],
        nb_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Encode per-neuron features to embeddings.

        Args:
            features: (M, continuous_dim) or None if no continuous features.
            nb_ids: (M,) long tensor or None if no NB conditioning.

        Returns:
            embeddings: (M, embedding_dim)
        """
        parts = []
        if features is not None:
            parts.append(features)
        if self.nb_embed is not None and nb_ids is not None:
            parts.append(self.nb_embed(nb_ids))
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        return self.encoder(x)

    def score_pairs(
        self,
        embeddings: torch.Tensor,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
        arbor_overlap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score pairs, optionally applying learned arbor late fusion."""
        src_emb, tgt_emb = self.conn_scorer(embeddings)
        scores = self.conn_scorer.score(
            src_emb[src_idx], tgt_emb[tgt_idx])
        if self.arbor_fusion is not None and arbor_overlap is not None:
            scores = self.arbor_fusion(scores, scores, arbor_overlap)
        return scores

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_baseline_features(
    dataset,
    mode: str,
    device: torch.device,
) -> tuple:
    """Build feature tensors for a given MLP baseline mode.

    Args:
        dataset: MorphologyDataset with neuroblast_ids, soma_positions, etc.
        mode: "mlp_hemi", "mlp_soma", or "mlp_global".
        device: target device.

    Returns:
        (features_or_None, nb_ids_or_None, continuous_dim, n_neuroblasts)
    """
    if mode == "mlp_hemi":
        # NB ID embedding only — no continuous features.
        nb_ids = dataset.neuroblast_ids.to(device)
        n_nb = int(nb_ids.max().item()) + 1
        return None, nb_ids, 0, n_nb

    elif mode == "mlp_soma":
        # Soma position only — no NB embedding.
        features = dataset.soma_positions.float().to(device)
        return features, None, features.shape[1], 0

    elif mode == "mlp_global":
        # All global features: soma(3) + NT probs(6) + log cable(1) + NB embedding.
        # Note: connectivity_tags excluded — derived from connectivity graph (leakage).
        parts = [dataset.soma_positions.float()]
        parts.append(dataset.nt_probs.float())
        cable = dataset.cable_lengths.float().unsqueeze(-1)
        parts.append(torch.log1p(cable))  # log-scale cable length
        features = torch.cat(parts, dim=-1).to(device)
        nb_ids = dataset.neuroblast_ids.to(device)
        n_nb = int(nb_ids.max().item()) + 1
        return features, nb_ids, features.shape[1], n_nb

    elif mode == "mlp_morpho":
        # Hand-crafted morphology features only — no NB embedding.
        if dataset.morpho_features is None:
            raise ValueError("mlp_morpho requires morpho_features on dataset")
        features = dataset.morpho_features.float().to(device)
        return features, None, features.shape[1], 0

    elif mode == "mlp_morpho_global":
        # Morpho + global (soma + NT + cable + NB embedding).
        # Note: connectivity_tags excluded — derived from connectivity graph (leakage).
        if dataset.morpho_features is None:
            raise ValueError("mlp_morpho_global requires morpho_features on dataset")
        parts = [
            dataset.morpho_features.float(),
            dataset.soma_positions.float(),
            dataset.nt_probs.float(),
            torch.log1p(dataset.cable_lengths.float().unsqueeze(-1)),
        ]
        features = torch.cat(parts, dim=-1).to(device)
        nb_ids = dataset.neuroblast_ids.to(device)
        n_nb = int(nb_ids.max().item()) + 1
        return features, nb_ids, features.shape[1], n_nb

    elif mode == "mlp_token_stats":
        # Pool the same 18D per-token features the Transformer sees into
        # fixed-size per-neuron stats: mean + max + std over valid tokens
        # for each feature dim → 18*3 = 54D. Fair "same info, no attention"
        # baseline. Includes NB embedding for parity with Transformer conditioning.
        if dataset.is_varlen:
            features = _token_stats_varlen(dataset._varlen_node_features)
        else:
            features = _token_stats_fixed(dataset.node_features, dataset.node_mask)
        features = features.float().to(device)
        nb_ids = dataset.neuroblast_ids.to(device)
        n_nb = int(nb_ids.max().item()) + 1
        return features, nb_ids, features.shape[1], n_nb

    elif mode == "mlp_token_stats_no_cond":
        # Same as mlp_token_stats but WITHOUT NB embedding.
        # Fair comparison with Transformer no_cond: same 18D input, no identity.
        if dataset.is_varlen:
            features = _token_stats_varlen(dataset._varlen_node_features)
        else:
            features = _token_stats_fixed(dataset.node_features, dataset.node_mask)
        features = features.float().to(device)
        return features, None, features.shape[1], 0

    elif mode == "mlp_token_stats_soma":
        # Pool 15D token features (no absolute positions) + soma position.
        # Fair comparison for the "relative directions + soma" Transformer:
        # the MLP sees the same info but can't do path integration.
        # 15D * 3 (mean/max/std) + 3 (soma) = 48D input.
        if dataset.is_varlen:
            features = _token_stats_varlen(
                dataset._varlen_node_features,
                strip_absolute_positions=True,
            )
        else:
            node_feats = dataset.node_features
            if node_feats.shape[-1] >= 18:
                node_feats = (
                    torch.cat([node_feats[:, :, :15], node_feats[:, :, 18:]], dim=-1)
                    if node_feats.shape[-1] > 18 else node_feats[:, :, :15]
                )
            features = _token_stats_fixed(node_feats, dataset.node_mask)

        # Append soma position (3D).
        soma = dataset.soma_positions.float().to(device)  # (M, 3)
        features = torch.cat([features.float(), soma.cpu()], dim=-1).float().to(device)
        return features, None, features.shape[1], 0

    elif mode == "mlp_morpho_nospatial":
        # Morpho features with spatial columns stripped.
        # Removes: cable_length(0), max_euclidean(3), bbox(6-8), centroid_offset(9-11).
        # Keeps: branch_count(1), terminal_count(2), max_geodesic(4), max_depth(5),
        #        compactness(12), max_strahler(13), segment_lengths(14-15),
        #        bifurcation_angles(16-17), tortuosity(18), Sholl crossings(19+).
        if dataset.morpho_features is None:
            raise ValueError("mlp_morpho_nospatial requires morpho_features on dataset")
        all_feats = dataset.morpho_features.float()
        D = all_feats.shape[1]
        spatial_cols = {0, 3, 6, 7, 8, 9, 10, 11}
        keep_cols = [i for i in range(D) if i not in spatial_cols]
        features = all_feats[:, keep_cols].to(device)
        return features, None, features.shape[1], 0

    elif mode == "mlp_token_stats_morpho":
        # Pooled token stats (54D = mean/max/std of 18D per-token features)
        # + 25D hand-crafted morphology summary. No identity features.
        # Tests whether the Connectoformer + summary headline lift comes from
        # sequence modeling, or simply from concatenating both feature sets
        # at the MLP level.
        if dataset.morpho_features is None:
            raise ValueError(
                "mlp_token_stats_morpho requires morpho_features on dataset")
        if dataset.is_varlen:
            tok_stats = _token_stats_varlen(dataset._varlen_node_features)
        else:
            tok_stats = _token_stats_fixed(dataset.node_features, dataset.node_mask)
        features = torch.cat(
            [tok_stats.float(), dataset.morpho_features.float()], dim=-1)
        features = features.to(device)
        return features, None, features.shape[1], 0

    else:
        raise ValueError(f"Unknown MLP baseline mode: {mode!r}")


def train_mlp_baseline(
    dataset,
    conn_target,
    mode: str,
    device: torch.device,
    n_pos: int = 4096,
    n_neg: int = 4096,
    eval_n_pos: int = 8192,
    eval_n_neg: int = 8192,
    hidden_dim: int = 128,
    embedding_dim: int = 128,
    scorer_hidden_dim: int = 128,
    n_layers: int = 3,
    lr: float = 1e-3,
    epochs: int = 300,
    eval_every: int = 20,
    log_every: int = 10,
    soma_positions: np.ndarray = None,
    neuroblast_ids: np.ndarray = None,
    weak_pairs=None,
    arbor_overlap_scorer_fn=None,
    random_seed: int = 42,
    neuron_subset_size: int = 0,
    varlen_max_k: int = 0,
    checkpoint_path: str = None,
    cfg=None,
) -> dict:
    """Train an MLP baseline and return final metrics.

    Uses the same ConnectivityScorer and BCE loss as the morpho encoder.

    Args:
        dataset: MorphologyDataset.
        conn_target: connectivity target with sample_batch().
        mode: "mlp_hemi", "mlp_soma", or "mlp_global".
        device: compute device.
        soma_positions: (M, 3) numpy for stratified eval (optional).
        neuroblast_ids: (M,) numpy for stratified eval (optional).
        weak_pairs: list of (i,j) weak connection pairs (optional).
        Other args: training hyperparameters.

    Returns:
        {"train_auroc", "train_ap", "test_auroc", "test_ap", "test_loss",
         "best_test_auroc", "best_test_ap",
         "n_params", "epochs_trained", plus stratified metrics}
    """
    features, nb_ids, continuous_dim, n_neuroblasts = build_baseline_features(
        dataset, mode, device,
    )

    _arbor_mode = (
        getattr(cfg, "arbor_fusion_mode", "mlp")
        if cfg is not None else "mlp"
    )
    arbor_input_active = bool(
        cfg is not None
        and getattr(cfg, "concat_arbor_overlap", False)
        and arbor_overlap_scorer_fn is not None
    )
    learned_arbor_active = arbor_input_active and _arbor_mode == "mlp"

    model = BaselineMLP(
        continuous_dim=continuous_dim,
        n_neuroblasts=n_neuroblasts,
        hidden_dim=hidden_dim,
        embedding_dim=embedding_dim,
        scorer_hidden_dim=scorer_hidden_dim,
        n_layers=n_layers,
        learned_arbor_fusion=learned_arbor_active,
        arbor_fusion_hidden_dim=(
            getattr(cfg, "concat_arbor_overlap_hidden_dim", 16)
            if cfg is not None else 16
        ),
        arbor_feature_scale=(
            getattr(cfg, "arbor_penalty_tau", 1e-4)
            if cfg is not None else 1e-4
        ),
    ).to(device)

    n_params = model.param_count()
    print(f"  BaselineMLP ({mode}): {n_params:,} params")

    if arbor_input_active:
        _arbor_kwargs = dict(
            mode=_arbor_mode,
            beta=getattr(cfg, "arbor_penalty_beta", 1.0),
            tau=getattr(cfg, "arbor_penalty_tau", 1e-4),
            temp=getattr(cfg, "arbor_penalty_temp", 1e-4),
            eps=getattr(cfg, "arbor_penalty_eps", 1e-8),
        )
        print(
            f"  Arbor input active: mode={_arbor_kwargs['mode']} "
            f"hidden_dim={getattr(cfg, 'concat_arbor_overlap_hidden_dim', 16)} "
            f"scale={_arbor_kwargs['tau']}"
        )

        def _arbor_for_pairs(src_idx, tgt_idx):
            src_np = (src_idx.cpu().numpy()
                       if isinstance(src_idx, torch.Tensor) else src_idx)
            tgt_np = (tgt_idx.cpu().numpy()
                       if isinstance(tgt_idx, torch.Tensor) else tgt_idx)
            arbor_np = arbor_overlap_scorer_fn(src_np, tgt_np)
            return torch.as_tensor(arbor_np, dtype=torch.float32,
                                    device=device)

        def _score_with_arbor(embeddings, src_idx, tgt_idx):
            arbor = _arbor_for_pairs(src_idx, tgt_idx)
            scores = model.score_pairs(
                embeddings, src_idx, tgt_idx,
                arbor_overlap=arbor if learned_arbor_active else None,
            )
            if not learned_arbor_active:
                scores = apply_arbor_penalty(
                    scores, arbor, **_arbor_kwargs)
            return scores

        def _arbor_loss(embeddings, pos_src, pos_tgt, neg_src, neg_tgt):
            pos_scores = _score_with_arbor(
                embeddings, pos_src, pos_tgt)
            neg_scores = _score_with_arbor(
                embeddings, neg_src, neg_tgt)
            scores = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([
                torch.ones_like(pos_scores),
                torch.zeros_like(neg_scores),
            ])
            return F.binary_cross_entropy_with_logits(scores, labels)

        def _arbor_evaluate(embeddings, pos_src, pos_tgt,
                            neg_src, neg_tgt):
            pos_scores = _score_with_arbor(
                embeddings, pos_src, pos_tgt)
            neg_scores = _score_with_arbor(
                embeddings, neg_src, neg_tgt)
            return _compute_eval_metrics(pos_scores, neg_scores)
    else:
        _score_with_arbor = None
        _arbor_loss = None
        _arbor_evaluate = None

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Val-aware best-checkpoint selection — mirrors MorphoEncoderTrainer.
    # When the conn_target carries a val partition (cfg.val_frac > 0),
    # best.pt selection runs against val_auroc instead of test_auroc to
    # eliminate test-set selection bias. Otherwise legacy behavior:
    # select best by test_auroc and run for the full `epochs`.
    use_val_selection = (
        cfg is not None
        and getattr(cfg, "val_frac", 0.0) > 0
        and bool(getattr(conn_target, "val_pairs", None))
    )
    early_stop_patience = (
        getattr(cfg, "early_stop_patience", 0) if cfg is not None else 0
    )
    if early_stop_patience > 0 and not use_val_selection:
        print(f"  WARN: early_stop_patience={early_stop_patience} but no val_pairs "
              "available; early stopping disabled for this MLP baseline.")
    best_metric_key = "val_auroc" if use_val_selection else "test_auroc"
    best_metric = 0.0
    epochs_since_improve = 0
    epoch_at_best = 0
    best_model_state = None
    # Cached metrics at the val-best (or test-best) epoch — these are
    # what we report at the end, NOT the last-epoch values.
    best_train_auroc = 0.0
    best_train_ap = 0.0
    best_test_auroc = 0.0      # name kept for back-compat with downstream code
    best_test_ap = 0.0
    best_test_loss = 0.0
    best_val_auroc = 0.0
    best_val_ap = 0.0
    actual_epochs_run = epochs

    for epoch in range(1, epochs + 1):
        model.train()

        # Sample training pairs.
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch(
            n_pos=n_pos, n_neg=n_neg, device=device, split="train",
        )[:4]
        if varlen_max_k > 0 and getattr(dataset, "seq_lengths", None) is not None:
            seq_lengths = dataset.seq_lengths
            if isinstance(seq_lengths, torch.Tensor):
                seq_lengths = seq_lengths.cpu()
            excluded = set(
                (seq_lengths > varlen_max_k).nonzero(as_tuple=True)[0].tolist()
            )
            pos_src, pos_tgt, neg_src, neg_tgt, _ = filter_pairs_by_excluded_neurons(
                pos_src, pos_tgt, neg_src, neg_tgt, excluded,
            )
        if neuron_subset_size > 0:
            pos_src, pos_tgt, neg_src, neg_tgt, _, _ = cap_sampled_pairs_to_neuron_budget(
                pos_src, pos_tgt, neg_src, neg_tgt, neuron_subset_size,
            )
        if len(pos_src) == 0 or len(neg_src) == 0:
            continue

        embeddings = model.encode(features, nb_ids)
        if _arbor_loss is not None:
            loss = _arbor_loss(
                embeddings, pos_src, pos_tgt, neg_src, neg_tgt)
        else:
            loss = model.conn_scorer.loss(
                embeddings, pos_src, pos_tgt, neg_src, neg_tgt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % log_every == 0:
            print(f"  [{epoch:4d}/{epochs}] loss={loss.item():.4f}")
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({"epoch": epoch, "train/loss": loss.item()})
            except Exception:
                pass

        # Evaluate.
        if epoch % eval_every == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                emb = model.encode(features, nb_ids)

                train_eval_pairs = _sample_eval_pairs(
                    conn_target, "train", eval_n_pos, eval_n_neg, device, random_seed,
                )
                _eval_fn = (_arbor_evaluate
                             if _arbor_evaluate is not None
                             else model.conn_scorer.evaluate)
                train_metrics = _eval_fn(emb, *train_eval_pairs)
                test_eval_pairs = _sample_eval_pairs(
                    conn_target, "test", eval_n_pos, eval_n_neg, device, random_seed,
                )
                test_metrics = _eval_fn(emb, *test_eval_pairs)
                val_metrics = None
                if use_val_selection:
                    val_eval_pairs = _sample_eval_pairs(
                        conn_target, "val", eval_n_pos, eval_n_neg, device, random_seed,
                    )
                    val_metrics = _eval_fn(emb, *val_eval_pairs)

            # Selection: val_auroc when available, else test_auroc (legacy).
            selection_metric = (
                val_metrics["auroc"] if val_metrics is not None
                else test_metrics["auroc"]
            )
            if selection_metric > best_metric:
                best_metric = selection_metric
                epochs_since_improve = 0
                epoch_at_best = epoch
                # Snapshot model state for restoration before final strat eval.
                best_model_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
                # Cache *at-best* metrics for honest reporting.
                best_train_auroc = train_metrics["auroc"]
                best_train_ap = train_metrics.get("ap", 0.0)
                best_test_auroc = test_metrics["auroc"]
                best_test_ap = test_metrics.get("ap", 0.0)
                best_test_loss = test_metrics.get("loss", 0.0)
                if val_metrics is not None:
                    best_val_auroc = val_metrics["auroc"]
                    best_val_ap = val_metrics.get("ap", 0.0)
            else:
                epochs_since_improve += 1

            if epoch % eval_every == 0:
                val_str = (f"  val AUROC={val_metrics['auroc']:.4f}"
                            if val_metrics is not None else "")
                print(f"    EVAL: train AUROC={train_metrics['auroc']:.4f} AP={train_metrics.get('ap', 0):.4f}  "
                      f"test AUROC={test_metrics['auroc']:.4f} AP={test_metrics.get('ap', 0):.4f}"
                      f"{val_str}  best_{best_metric_key}={best_metric:.4f} pat={epochs_since_improve}")
                try:
                    import wandb
                    if wandb.run is not None:
                        log_blob = {
                            "epoch": epoch,
                            "eval/train_auroc": train_metrics["auroc"],
                            "eval/train_ap": train_metrics.get("ap", 0.0),
                            "eval/test_auroc": test_metrics["auroc"],
                            "eval/test_ap": test_metrics.get("ap", 0.0),
                            "eval/test_conn_loss": test_metrics.get("loss", 0.0),
                            "eval/best_test_auroc": best_test_auroc,
                            "eval/best_metric": best_metric,
                            "eval/epochs_since_improve": epochs_since_improve,
                        }
                        if val_metrics is not None:
                            log_blob["eval/val_auroc"] = val_metrics["auroc"]
                            log_blob["eval/val_ap"] = val_metrics.get("ap", 0.0)
                            log_blob["eval/val_conn_loss"] = val_metrics.get("loss", 0.0)
                        wandb.log(log_blob)
                except Exception:
                    pass

            # Early stopping (requires val_frac > 0 — gated by use_val_selection).
            if (use_val_selection and early_stop_patience > 0
                    and epochs_since_improve >= early_stop_patience):
                print(f"\n  Early stopping at epoch {epoch}: {epochs_since_improve} "
                      f"eval cycles without {best_metric_key} improvement "
                      f"(patience={early_stop_patience}). "
                      f"Best {best_metric_key}={best_metric:.4f} at epoch {epoch_at_best}.\n")
                actual_epochs_run = epoch
                break

    # Restore the best-by-val (or best-by-test legacy) model state so
    # the checkpoint we save AND the stratified eval below both reflect
    # the chosen epoch, not the last epoch.
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    results = {
        # At-best snapshots — the headline numbers.
        "train_auroc": best_train_auroc,
        "train_ap": best_train_ap,
        "test_auroc": best_test_auroc,
        "test_ap": best_test_ap,
        "test_loss": best_test_loss,
        # `best_test_auroc` is now the test_auroc AT the val-best epoch,
        # not max(test_auroc) over all evals. Selection source is
        # disambiguated by `best_metric_source`.
        "best_test_auroc": best_test_auroc,
        "best_test_ap": best_test_ap,
        "best_val_auroc": best_val_auroc,
        "best_val_ap": best_val_ap,
        "best_metric": best_metric,
        "best_metric_source": best_metric_key,
        "epoch_at_best": epoch_at_best,
        "n_params": n_params,
        "epochs_trained": actual_epochs_run,
    }

    # Persist trained weights so downstream eval scripts (e.g.
    # render_method_comparison) can score arbitrary pairs. Saves the
    # at-best state thanks to the load_state_dict above.
    if checkpoint_path is not None:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        ckpt_blob = {
            "model_state_dict": model.state_dict(),
            "config": (vars(cfg) if cfg is not None else
                       {"baseline_mode": mode, "embedding_dim": embedding_dim,
                        "scorer_hidden_dim": scorer_hidden_dim,
                        "hidden_dim": hidden_dim,
                        "n_layers": n_layers}),
            "epoch": epoch_at_best,
            "best_test_auroc": best_test_auroc,
            "best_metric": best_metric,
            "best_metric_source": best_metric_key,
        }
        torch.save(ckpt_blob, checkpoint_path)
        print(f"  Saved MLP checkpoint (epoch {epoch_at_best}, "
              f"{best_metric_key}={best_metric:.4f}) to {checkpoint_path}")

    # Stratified evaluation (if metadata provided).
    if soma_positions is not None and neuroblast_ids is not None:
        from .stratified_eval import evaluate_all_stratified

        model.eval()
        with torch.no_grad():
            emb = model.encode(features, nb_ids)
            src_emb, tgt_emb = model.conn_scorer(emb)

        def _scorer_fn(s, t):
            src_idx = torch.as_tensor(s, dtype=torch.long, device=device)
            tgt_idx = torch.as_tensor(t, dtype=torch.long, device=device)
            if _score_with_arbor is not None:
                return _score_with_arbor(
                    emb, src_idx, tgt_idx).detach().cpu().numpy()
            return model.conn_scorer.score(
                src_emb[src_idx], tgt_emb[tgt_idx]).detach().cpu().numpy()

        for _split in ("train", "test"):
            strat = evaluate_all_stratified(
                _scorer_fn, conn_target, soma_positions, neuroblast_ids,
                device, eval_n_pos, eval_n_neg, weak_pairs, split=_split,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                eval_seed=_eval_seed_for_split(random_seed, _split),
            )
            for k, v in strat.items():
                results[f"{_split}_{k}"] = v

    return results


# ---------------------------------------------------------------------------
# Hand-crafted morphology features (25D per neuron)
# ---------------------------------------------------------------------------

def _extract_single_neuron_morpho(args):
    """Worker function for parallel morpho feature extraction.

    Args:
        args: (root_id, swc_dir, n_sholl_radii, k_visible) tuple.
              k_visible=0 means use full tree.

    Returns:
        (root_id, features_25D_numpy, valid_bool)
    """
    from pathlib import Path
    from connectoformer.data import (
        parse_swc_tree, _compute_tree_features, _decompose_segments,
        _compute_strahler_order,
    )

    root_id, swc_dir, n_sholl_radii, k_visible = args
    N_FEAT = 19 + n_sholl_radii  # 19 scalar features + Sholl crossings

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    if not swc_path.exists():
        return (root_id, np.zeros(N_FEAT, dtype=np.float64), False)

    tree = parse_swc_tree(swc_path)
    positions = tree["positions"]
    N = len(positions)
    if N < 2:
        return (root_id, np.zeros(N_FEAT, dtype=np.float64), False)

    tree_feats = _compute_tree_features(tree)

    # Partial-tree truncation: keep only the k_visible closest nodes
    # in geodesic order (growth-ordered prefix).
    if k_visible > 0 and k_visible < N:
        geodesic_full = tree_feats["geodesic_dist"]
        keep_idx = np.argsort(geodesic_full)[:k_visible]
        keep_set = set(keep_idx.tolist())

        # Rebuild a sub-tree with only the kept nodes.
        # Re-index: old_idx -> new_idx.
        old_to_new = {old: new for new, old in enumerate(sorted(keep_set))}
        keep_sorted = sorted(keep_set)
        positions = positions[keep_sorted]
        N = len(positions)

        # Rebuild parent_idx and children for the sub-tree.
        old_parent = tree_feats["parent_idx"]
        new_parent = np.full(N, -1, dtype=np.int64)
        new_children = {i: [] for i in range(N)}
        for new_i, old_i in enumerate(keep_sorted):
            # Walk up until we find a kept ancestor.
            p = old_parent[old_i]
            while p >= 0 and p not in keep_set:
                p = old_parent[p]
            if p >= 0 and p in keep_set:
                new_parent[new_i] = old_to_new[p]
                new_children[old_to_new[p]].append(new_i)

        # Find new root.
        new_root = old_to_new.get(tree_feats["root_idx"], 0)

        # Recompute geodesic, depth, is_bif on the sub-tree.
        from collections import deque
        geodesic = np.zeros(N, dtype=np.float64)
        depth_arr = np.zeros(N, dtype=np.int64)
        visited = np.zeros(N, dtype=bool)
        queue = deque([new_root])
        visited[new_root] = True
        while queue:
            node = queue.popleft()
            for child in new_children[node]:
                if not visited[child]:
                    visited[child] = True
                    geodesic[child] = geodesic[node] + np.linalg.norm(
                        positions[child] - positions[node])
                    depth_arr[child] = depth_arr[node] + 1
                    queue.append(child)

        is_bif = np.array([len(new_children[i]) >= 2 for i in range(N)])

        # Override tree_feats for downstream.
        parent_idx = new_parent
        children = new_children
        root_idx = new_root
        depth = depth_arr
    else:
        parent_idx = tree_feats["parent_idx"]
        children = tree_feats["children"]
        root_idx = tree_feats["root_idx"]
        geodesic = tree_feats["geodesic_dist"]
        depth = tree_feats["depth"]
        is_bif = tree_feats["is_bifurcation"]

    soma = positions[root_idx]

    # Edge lengths.
    edge_lengths = np.zeros(N, dtype=np.float64)
    for i in range(N):
        pi = parent_idx[i]
        if pi >= 0:
            edge_lengths[i] = np.linalg.norm(positions[i] - positions[pi])

    feats = np.zeros(N_FEAT, dtype=np.float64)

    # 0: Cable length.
    cable_length = edge_lengths.sum()
    feats[0] = cable_length

    # 1: Branch count.
    feats[1] = float(is_bif.sum())

    # 2: Terminal count.
    n_terminals = sum(1 for i in range(N) if len(children[i]) == 0)
    feats[2] = float(n_terminals)

    # 3: Max Euclidean distance from soma.
    eucl_dists = np.linalg.norm(positions - soma, axis=1)
    max_eucl = eucl_dists.max()
    feats[3] = max_eucl

    # 4: Max geodesic distance.
    feats[4] = geodesic.max()

    # 5: Max topological depth.
    feats[5] = float(depth.max())

    # 6-8: Bounding box dimensions.
    bbox_dims = positions.max(axis=0) - positions.min(axis=0)
    feats[6:9] = bbox_dims

    # 9-11: Centroid offset from soma.
    centroid = positions.mean(axis=0)
    feats[9:12] = centroid - soma

    # 12: Compactness (cable / bbox_vol^(1/3)).
    bbox_vol = max(bbox_dims.prod(), 1e-30)
    feats[12] = cable_length / (bbox_vol ** (1.0 / 3.0))

    # 13: Max Strahler order.
    try:
        segments = _decompose_segments(tree, tree_feats)
        if segments:
            strahler = _compute_strahler_order(segments)
            feats[13] = float(strahler.max())
        else:
            feats[13] = 1.0
    except Exception:
        feats[13] = 1.0

    # 14-15: Mean/std branch segment length.
    # A "segment" here is the path between consecutive bifurcation/terminal nodes.
    seg_lengths = []
    for i in range(N):
        if is_bif[i] or len(children[i]) == 0:
            # Walk back to parent bifurcation/root.
            seg_len = 0.0
            node = i
            while parent_idx[node] >= 0:
                seg_len += edge_lengths[node]
                node = parent_idx[node]
                if is_bif[node] or node == root_idx:
                    break
            if seg_len > 0:
                seg_lengths.append(seg_len)
    if seg_lengths:
        feats[14] = np.mean(seg_lengths)
        feats[15] = np.std(seg_lengths) if len(seg_lengths) > 1 else 0.0
    else:
        feats[14] = cable_length
        feats[15] = 0.0

    # 16-17: Mean/std bifurcation angle.
    bif_angles = []
    for i in range(N):
        if len(children[i]) >= 2:
            child_dirs = []
            for ci in children[i]:
                d = positions[ci] - positions[i]
                dn = np.linalg.norm(d)
                if dn > 1e-10:
                    child_dirs.append(d / dn)
            if len(child_dirs) >= 2:
                # Mean pairwise angle.
                for a in range(len(child_dirs)):
                    for b in range(a + 1, len(child_dirs)):
                        cos_ab = np.clip(np.dot(child_dirs[a], child_dirs[b]), -1, 1)
                        bif_angles.append(np.arccos(cos_ab))
    if bif_angles:
        feats[16] = np.mean(bif_angles)
        feats[17] = np.std(bif_angles) if len(bif_angles) > 1 else 0.0

    # 18: Mean tortuosity (per branch segment: path_len/euclidean - 1).
    tortuosities = []
    for i in range(N):
        if is_bif[i] or len(children[i]) == 0:
            # Trace back to parent bifurcation.
            path_len = 0.0
            node = i
            start_node = i
            while parent_idx[node] >= 0:
                path_len += edge_lengths[node]
                node = parent_idx[node]
                if is_bif[node] or node == root_idx:
                    break
            eucl = np.linalg.norm(positions[start_node] - positions[node])
            if eucl > 1e-10:
                tortuosities.append(path_len / eucl - 1.0)
    if tortuosities:
        feats[18] = np.mean(tortuosities)

    # 19-24 (or 19 to 19+n_sholl_radii-1): Sholl crossings.
    if max_eucl > 1e-10:
        radii = [(k + 1) / (n_sholl_radii + 1) * max_eucl for k in range(n_sholl_radii)]
        for ri, r in enumerate(radii):
            crossings = 0
            for i in range(N):
                pi = parent_idx[i]
                if pi < 0:
                    continue
                d_child = eucl_dists[i]
                d_parent = eucl_dists[pi]
                # Edge crosses sphere if one is inside and the other is outside.
                if (d_parent < r <= d_child) or (d_child < r <= d_parent):
                    crossings += 1
            feats[19 + ri] = float(crossings)

    return (root_id, feats, True)


def extract_morpho_features(
    neuron_ids: list,
    swc_dir: str,
    cache_path: str = None,
    n_workers: int = 4,
    n_sholl_radii: int = 6,
    k_visible: int = 0,
    normalization_indices: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Extract 25D hand-crafted morphology features for all neurons.

    Features are log1p-transformed and z-score normalized.  For inductive
    evaluations, pass train-neuron indices so held-out neurons do not affect
    the normalization statistics.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        cache_path: if set, cache/load as .pt file.
        n_workers: parallel workers.
        n_sholl_radii: number of Sholl analysis radii.
        k_visible: if >0, truncate trees to first k_visible growth-ordered
            nodes before feature extraction (morphology completion experiment).
        normalization_indices: optional neuron indices to fit mean/std on.

    Returns:
        (M, 19+n_sholl_radii) float32 tensor of normalized features.
    """
    import os
    import time as _time
    from concurrent.futures import ProcessPoolExecutor

    n_feat = 19 + n_sholl_radii
    M = len(neuron_ids)

    def _normalize_from_raw(raw_features: np.ndarray,
                            valid_mask: np.ndarray) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        norm_mask = valid_mask.copy()
        if normalization_indices is not None:
            idx = np.asarray(normalization_indices, dtype=np.int64)
            idx = idx[(idx >= 0) & (idx < M)]
            split_mask = np.zeros(M, dtype=bool)
            split_mask[idx] = True
            norm_mask = norm_mask & split_mask
            if norm_mask.sum() <= 1:
                print("  WARNING: morpho feature train-normalization mask is empty; "
                      "falling back to all valid neurons")
                norm_mask = valid_mask.copy()

        if norm_mask.sum() > 1:
            mean_arr = raw_features[norm_mask].mean(axis=0)
            std_arr = raw_features[norm_mask].std(axis=0)
            std_arr = np.maximum(std_arr, 1e-8)
        else:
            mean_arr = np.zeros(n_feat)
            std_arr = np.ones(n_feat)

        normalized = (raw_features - mean_arr) / std_arr
        normalized[~valid_mask] = 0.0
        return (
            torch.from_numpy(normalized.astype(np.float32)),
            mean_arr,
            std_arr,
        )

    # Check cache (only use cache for full trees, not truncated).
    if cache_path and k_visible == 0 and os.path.exists(cache_path):
        print(f"  Loading cached morpho features from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        cached_raw = cached.get("raw_features")
        cached_valid = cached.get("valid")
        if (cached_raw is not None and cached_valid is not None
                and cached_raw.shape[0] == M and cached_raw.shape[1] == n_feat):
            raw_np = cached_raw.cpu().numpy().astype(np.float64)
            valid_np = cached_valid.cpu().numpy().astype(bool)
            features_tensor, _, _ = _normalize_from_raw(raw_np, valid_np)
            return features_tensor
        cached_features = cached.get("features")
        if (normalization_indices is None
                and cached_features is not None
                and cached_features.shape[0] == M
                and cached_features.shape[1] == n_feat):
            return cached_features
        if cached_features is not None:
            print("  Cached morpho features lack raw values needed for "
                  "split-clean normalization; rebuilding...")
        else:
            print(f"  Cache shape mismatch, rebuilding...")

    trunc_str = f" (k_visible={k_visible})" if k_visible > 0 else ""
    print(f"  Extracting {n_feat}D morpho features{trunc_str} for {M:,} neurons...")
    args_list = [(rid, swc_dir, n_sholl_radii, k_visible) for rid in neuron_ids]

    all_features = np.zeros((M, n_feat), dtype=np.float64)
    valid = np.zeros(M, dtype=bool)

    _t0 = _time.time()
    _log_interval = max(M // 20, 100)

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(_extract_single_neuron_morpho, args_list, chunksize=256)
            for i, (rid, feats, v) in enumerate(results):
                all_features[i] = feats
                valid[i] = v
                if (i + 1) % _log_interval == 0 or i == M - 1:
                    _elapsed = _time.time() - _t0
                    _rate = (i + 1) / _elapsed if _elapsed > 0 else 0
                    _eta = (M - i - 1) / _rate if _rate > 0 else 0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"valid={valid[:i+1].sum():,} "
                          f"[{_elapsed:.0f}s elapsed, ~{_eta:.0f}s remaining]",
                          flush=True)
    else:
        for i, args in enumerate(args_list):
            rid, feats, v = _extract_single_neuron_morpho(args)
            all_features[i] = feats
            valid[i] = v
            if (i + 1) % _log_interval == 0 or i == M - 1:
                _elapsed = _time.time() - _t0
                print(f"    {i+1:,}/{M:,} valid={valid[:i+1].sum():,} [{_elapsed:.0f}s]",
                      flush=True)

    n_valid = valid.sum()
    print(f"  Morpho features: {n_valid:,} valid, {M - n_valid:,} missing SWC")

    # Log1p transform (handle negative values via sign preservation).
    sign = np.sign(all_features)
    all_features = np.log1p(np.abs(all_features)) * sign
    raw_log_features = all_features.copy()

    features_tensor, mean, std = _normalize_from_raw(raw_log_features, valid)

    if cache_path and k_visible == 0:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        norm_idx_tensor = None
        if normalization_indices is not None:
            norm_idx_tensor = torch.as_tensor(
                np.asarray(normalization_indices, dtype=np.int64))
        torch.save({
            "features": features_tensor,
            "raw_features": torch.from_numpy(raw_log_features.astype(np.float32)),
            "valid": torch.from_numpy(valid),
            "mean": torch.from_numpy(mean.astype(np.float32)),
            "std": torch.from_numpy(std.astype(np.float32)),
            "normalization_indices": norm_idx_tensor,
        }, cache_path)
        print(f"  Cached to {cache_path}")

    return features_tensor


# ---------------------------------------------------------------------------
# Arbor overlap helpers
# ---------------------------------------------------------------------------

def load_or_build_arbor_overlap_csr(
    neuron_ids: list,
    swc_dir: str,
    soma_positions_raw: torch.Tensor,
    grid_resolution: int = 32,
    cache_path: str = None,
    n_workers: int = 4,
):
    """Load or build the sparse arbor-overlap matrix aligned to ``neuron_ids``."""
    import os
    import time as _time
    from concurrent.futures import ProcessPoolExecutor
    from scipy import sparse as sp

    M = len(neuron_ids)
    R = grid_resolution
    V = R ** 3
    neuron_ids_arr = np.asarray(neuron_ids, dtype=np.int64)

    soma_np = (
        soma_positions_raw.numpy()
        if isinstance(soma_positions_raw, torch.Tensor)
        else soma_positions_raw
    )
    pad = 0.1 * (soma_np.max(axis=0) - soma_np.min(axis=0))
    bbox_min = soma_np.min(axis=0) - pad
    bbox_max = soma_np.max(axis=0) + pad
    voxel_size = (bbox_max - bbox_min) / R

    csr_matrix = None
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached arbor voxelization from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("M") == M and cached.get("R") == R:
            csr_matrix = sp.csr_matrix(
                (
                    cached["data"].numpy(),
                    cached["indices"].numpy(),
                    cached["indptr"].numpy(),
                ),
                shape=(M, V),
            )
            cached_rids = cached.get("neuron_ids")
            if cached_rids is None:
                print("  Arbor-overlap cache missing neuron_ids, rebuilding...")
                csr_matrix = None
            else:
                cached_rids = (
                    cached_rids.cpu().numpy().astype(np.int64, copy=False)
                    if isinstance(cached_rids, torch.Tensor)
                    else np.asarray(cached_rids, dtype=np.int64)
                )
                if np.array_equal(cached_rids, neuron_ids_arr):
                    pass
                elif len(cached_rids) == len(neuron_ids_arr):
                    try:
                        rid_to_row = {
                            int(rid): i for i, rid in enumerate(cached_rids.tolist())
                        }
                        row_idx = np.asarray(
                            [rid_to_row[int(rid)] for rid in neuron_ids_arr.tolist()],
                            dtype=np.int64,
                        )
                        csr_matrix = csr_matrix[row_idx]
                        print("  Remapped arbor-overlap cache to current neuron order")
                    except KeyError:
                        print("  Arbor-overlap cache neuron IDs mismatch, rebuilding...")
                        csr_matrix = None
                else:
                    print("  Arbor-overlap cache shape mismatch, rebuilding...")
                    csr_matrix = None
        else:
            print("  Arbor-overlap cache metadata mismatch, rebuilding...")

    if csr_matrix is None:
        print(f"  Voxelizing {M:,} neurons at R={R} (V={V:,})...")
        args_list = [(rid, swc_dir, bbox_min, voxel_size, R) for rid in neuron_ids]

        rows, cols = [], []
        n_valid = 0
        _t0 = _time.time()
        _log_interval = max(M // 20, 100)

        if n_workers > 0 and M > 100:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                results = executor.map(_voxelize_single_neuron, args_list, chunksize=256)
                for i, (rid, flat_idx, valid) in enumerate(results):
                    if valid and len(flat_idx) > 0:
                        rows.append(np.full(len(flat_idx), i, dtype=np.int64))
                        cols.append(flat_idx)
                        n_valid += 1
                    if (i + 1) % _log_interval == 0 or i == M - 1:
                        _elapsed = _time.time() - _t0
                        print(f"    {i+1:,}/{M:,} valid={n_valid:,} [{_elapsed:.0f}s]",
                              flush=True)
        else:
            for i, args in enumerate(args_list):
                rid, flat_idx, valid = _voxelize_single_neuron(args)
                if valid and len(flat_idx) > 0:
                    rows.append(np.full(len(flat_idx), i, dtype=np.int64))
                    cols.append(flat_idx)
                    n_valid += 1
                if (i + 1) % _log_interval == 0 or i == M - 1:
                    _elapsed = _time.time() - _t0
                    print(f"    {i+1:,}/{M:,} valid={n_valid:,} [{_elapsed:.0f}s]",
                          flush=True)

        print(f"  Voxelized: {n_valid:,} valid, {M - n_valid:,} missing")

        if rows:
            all_rows = np.concatenate(rows)
            all_cols = np.concatenate(cols)
            data = np.ones(len(all_rows), dtype=np.float32)
            csr_matrix = sp.csr_matrix((data, (all_rows, all_cols)), shape=(M, V))
        else:
            csr_matrix = sp.csr_matrix((M, V), dtype=np.float32)

        row_norms = sp.linalg.norm(csr_matrix, axis=1)
        row_norms = np.maximum(row_norms, 1e-8)
        csr_matrix = sp.diags(1.0 / row_norms) @ csr_matrix

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save({
                "data": torch.from_numpy(csr_matrix.data.astype(np.float32)),
                "indices": torch.from_numpy(csr_matrix.indices.astype(np.int64)),
                "indptr": torch.from_numpy(csr_matrix.indptr.astype(np.int64)),
                "neuron_ids": torch.from_numpy(neuron_ids_arr),
                "M": M,
                "R": R,
                "cache_version": 2,
            }, cache_path)
            print(f"  Cached to {cache_path}")

    return csr_matrix


def make_arbor_overlap_scorer(csr_matrix):
    """Return a scorer_fn(src, tgt) -> overlap scores from a sparse CSR matrix."""

    def _scorer_fn(src, tgt):
        src_np = src.cpu().numpy() if isinstance(src, torch.Tensor) else np.asarray(src)
        tgt_np = tgt.cpu().numpy() if isinstance(tgt, torch.Tensor) else np.asarray(tgt)
        return np.array(
            csr_matrix[src_np].multiply(csr_matrix[tgt_np]).sum(axis=1)
        ).ravel()

    return _scorer_fn


# ---------------------------------------------------------------------------
# Arbor overlap baseline (Peters' rule proxy)
# ---------------------------------------------------------------------------

def _voxelize_single_neuron(args):
    """Worker function for arbor voxelization.

    Args:
        args: (root_id, swc_dir, bbox_min, voxel_size, R)

    Returns:
        (root_id, unique_flat_indices_numpy, valid_bool)
    """
    from pathlib import Path
    from connectoformer.data import parse_swc_tree

    root_id, swc_dir, bbox_min, voxel_size, R = args

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    if not swc_path.exists():
        return (root_id, np.array([], dtype=np.int64), False)

    tree = parse_swc_tree(swc_path)
    positions = tree["positions"]
    if len(positions) == 0:
        return (root_id, np.array([], dtype=np.int64), False)

    # Convert to grid coordinates.
    grid_coords = ((positions - bbox_min) / voxel_size).astype(np.int64)
    grid_coords = np.clip(grid_coords, 0, R - 1)

    # Flatten to 1D indices.
    flat = grid_coords[:, 0] * R * R + grid_coords[:, 1] * R + grid_coords[:, 2]
    flat = np.unique(flat)

    return (root_id, flat, True)


def evaluate_arbor_overlap_baseline(
    conn_target,
    neuron_ids: list,
    swc_dir: str,
    soma_positions_raw: torch.Tensor,
    grid_resolution: int = 32,
    cache_path: str = None,
    n_workers: int = 4,
    n_pos: int = 8192,
    n_neg: int = 8192,
    device: torch.device = torch.device("cpu"),
    neuroblast_ids: np.ndarray = None,
    weak_pairs=None,
    arbor_overlap_scorer_fn=None,
    random_seed: int = 42,
) -> dict:
    """Score pairs by arbor co-occupancy in a shared voxel grid.

    This is a proxy for Peters' rule: neurons connect if their
    processes overlap in space. SWC files lack axon/dendrite labels,
    so this uses full-arbor co-occupancy.

    Args:
        conn_target: connectivity target with sample_batch().
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        soma_positions_raw: (M, 3) un-normalized physical positions.
        grid_resolution: voxel grid side length R (R^3 total voxels).
        cache_path: if set, cache/load CSR data as .pt file.
        n_workers: parallel workers.
        n_pos: positive pairs to sample per split.
        n_neg: negative pairs to sample per split.
        device: device for conn_target.sample_batch().
        neuroblast_ids: (M,) numpy for stratified eval (optional).
        weak_pairs: list of (i,j) weak connection pairs (optional).

    Returns:
        {"train_auroc": float, "test_auroc": float, plus stratified metrics}
    """
    if arbor_overlap_scorer_fn is None:
        csr_matrix = load_or_build_arbor_overlap_csr(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            soma_positions_raw=soma_positions_raw,
            grid_resolution=grid_resolution,
            cache_path=cache_path,
            n_workers=n_workers,
        )
        arbor_overlap_scorer_fn = make_arbor_overlap_scorer(csr_matrix)

    # Score pairs.
    results = {}
    for split in _splits_to_evaluate(conn_target):
        pos_src, pos_tgt, neg_src, neg_tgt = _sample_eval_pairs(
            conn_target, split, n_pos, n_neg, device, random_seed,
        )

        pos_scores = arbor_overlap_scorer_fn(pos_src, pos_tgt)
        neg_scores = arbor_overlap_scorer_fn(neg_src, neg_tgt)

        labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
        scores = np.concatenate([pos_scores, neg_scores])

        results[f"{split}_auroc"] = float(roc_auc_score(labels, scores))

    # Stratified evaluation (if metadata provided).
    soma_np = (soma_positions_raw.numpy()
               if isinstance(soma_positions_raw, torch.Tensor)
               else soma_positions_raw)
    if neuroblast_ids is not None:
        from .stratified_eval import evaluate_all_stratified

        for split in ("train", "test"):
            strat = evaluate_all_stratified(
                arbor_overlap_scorer_fn, conn_target, soma_np, neuroblast_ids,
                device, n_pos, n_neg, weak_pairs, split=split,
                arbor_overlap_scorer_fn=arbor_overlap_scorer_fn,
                eval_seed=_eval_seed_for_split(random_seed, split),
            )
            for k, v in strat.items():
                results[f"{split}_{k}"] = v

    return results
