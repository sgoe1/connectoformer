"""Connectoformer model.

    branch-segment tokens (BFS order) → NodeEmbedding + tree positional
    encoding (+ optional global-summary conditioning) → bidirectional
    Transformer encoder (one neuron at a time) → token states
    → HybridCrossScorer: learned-slot pooled scorer (whole-neuron
      compatibility) mixed with CrossAttentionScorer (partner-conditioned
      branch-to-branch compatibility), optionally fused with arbor overlap.

The main class is MorphologyTransformer; set use_causal_mask=True only for
the causal-attention ablation.
"""

import math
from contextlib import contextmanager
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from sklearn.metrics import roc_auc_score, average_precision_score

from .config import MorphoEncoderConfig


def migrate_mha_state_dict(state_dict: dict) -> dict:
    """Migrate nn.MultiheadAttention weights to manual qkv_proj/out_proj.

    Old nn.MHA stored:
        blocks.{i}.attn.in_proj_weight  (3*d, d)
        blocks.{i}.attn.in_proj_bias    (3*d,)
        blocks.{i}.attn.out_proj.weight (d, d)
        blocks.{i}.attn.out_proj.bias   (d,)

    New SDPA layout:
        blocks.{i}.qkv_proj.weight      (3*d, d)
        blocks.{i}.qkv_proj.bias        (3*d,)
        blocks.{i}.out_proj.weight      (d, d)
        blocks.{i}.out_proj.bias        (d,)

    Modifies state_dict in-place and returns it.
    """
    keys_to_migrate = [k for k in state_dict if ".attn.in_proj_weight" in k]
    for old_key in keys_to_migrate:
        prefix = old_key.rsplit(".attn.in_proj_weight", 1)[0]
        state_dict[f"{prefix}.qkv_proj.weight"] = state_dict.pop(
            f"{prefix}.attn.in_proj_weight")
        state_dict[f"{prefix}.qkv_proj.bias"] = state_dict.pop(
            f"{prefix}.attn.in_proj_bias")
        state_dict[f"{prefix}.out_proj.weight"] = state_dict.pop(
            f"{prefix}.attn.out_proj.weight")
        state_dict[f"{prefix}.out_proj.bias"] = state_dict.pop(
            f"{prefix}.attn.out_proj.bias")
    return state_dict


def _compute_eval_metrics(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> dict:
    """Shared AUROC/AP/loss computation for all scorers.

    Args:
        pos_scores: (N_pos,) tensor of positive pair scores (logits).
        neg_scores: (N_neg,) tensor of negative pair scores (logits).

    Returns:
        dict with 'auroc', 'ap', 'loss'.
    """
    scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
    labels = np.concatenate([
        np.ones(len(pos_scores)),
        np.zeros(len(neg_scores)),
    ])

    try:
        auroc = roc_auc_score(labels, scores)
    except ValueError:
        auroc = 0.5

    try:
        ap = average_precision_score(labels, scores)
    except ValueError:
        ap = 0.0

    loss_val = F.binary_cross_entropy_with_logits(
        torch.from_numpy(scores).float(),
        torch.from_numpy(labels).float(),
    ).item()

    return {"auroc": auroc, "ap": ap, "loss": loss_val}


def _synapse_node_loss_components(
    pre_scores: torch.Tensor,
    post_scores: torch.Tensor,
    pre_labels: torch.Tensor,
    post_labels: torch.Tensor,
    pre_mask: torch.Tensor,
    post_mask: torch.Tensor,
    pre_side_weight: float = 1.0,
    post_side_weight: float = 1.0,
) -> tuple:
    """Return masked BCE numerator and denominator for syn-node supervision."""
    pre_loss = F.binary_cross_entropy_with_logits(
        pre_scores, pre_labels, reduction="none")
    post_loss = F.binary_cross_entropy_with_logits(
        post_scores, post_labels, reduction="none")

    pre_valid = pre_mask.float() * float(pre_side_weight)
    post_valid = post_mask.float() * float(post_side_weight)
    numer = ((pre_loss * pre_valid).sum()
             + (post_loss * post_valid).sum())
    denom = pre_valid.sum() + post_valid.sum()
    return numer, denom


def _synapse_distribution_loss_components(
    pre_scores: torch.Tensor,
    post_scores: torch.Tensor,
    pre_targets: torch.Tensor,
    post_targets: torch.Tensor,
    pre_mask: torch.Tensor,
    post_mask: torch.Tensor,
    pre_has_target: torch.Tensor,
    post_has_target: torch.Tensor,
    pre_side_weight: float = 1.0,
    post_side_weight: float = 1.0,
) -> tuple:
    """Return masked CE numerator and denominator for distributional supervision."""
    neg_inf = torch.finfo(pre_scores.dtype).min

    pre_logits = pre_scores.masked_fill(~pre_mask, neg_inf)
    post_logits = post_scores.masked_fill(~post_mask, neg_inf)
    pre_log_probs = F.log_softmax(pre_logits, dim=1)
    post_log_probs = F.log_softmax(post_logits, dim=1)

    pre_loss = -(pre_targets * pre_log_probs).sum(dim=1)
    post_loss = -(post_targets * post_log_probs).sum(dim=1)

    pre_valid = pre_has_target.float() * float(pre_side_weight)
    post_valid = post_has_target.float() * float(post_side_weight)
    numer = (pre_loss * pre_valid).sum() + (post_loss * post_valid).sum()
    denom = pre_valid.sum() + post_valid.sum()
    return numer, denom


def _synapse_ranking_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Ranking loss: synaptic nodes should score higher than non-synaptic nodes.

    For each pair, computes mean margin violation between positive (synaptic)
    and negative (non-synaptic) nodes. Purely push-up at synapse sites
    relative to background — cannot conflict with connectivity loss.

    Args:
        scores: (P, K) marginal scores per node.
        labels: (P, K) binary — 1.0 at synapse nodes.
        mask: (P, K) bool — valid (non-padded) nodes.
        margin: desired score gap between synapse and non-synapse nodes.

    Returns:
        Scalar ranking loss averaged over pairs with both synaptic and
        non-synaptic nodes (0 if there are none).
    """
    P = scores.shape[0]
    losses = []
    for p in range(P):
        valid = mask[p]
        if not valid.any():
            continue
        s = scores[p][valid]
        lab = labels[p][valid]
        pos_mask = lab > 0.5
        neg_mask = ~pos_mask
        if not pos_mask.any() or not neg_mask.any():
            continue
        pos_mean = s[pos_mask].mean()
        neg_mean = s[neg_mask].mean()
        # Hinge: loss is 0 when pos_mean > neg_mean + margin
        losses.append(F.relu(margin - (pos_mean - neg_mean)))

    if not losses:
        return scores.new_tensor(0.0)
    return torch.stack(losses).mean()


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for sequences."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: (B, L, D)

        Returns:
            (B, L, D) with positional encoding added.
        """
        return x + self.pe[:, :x.shape[1]]


class TreePathPositionalEncoding(nn.Module):
    """Tree-structure positional encoding for branch-segment tokens.

    Each segment's position in the tree is encoded via its depth and
    child-index (which child of the parent). These are summed into a
    learned positional embedding.
    """

    def __init__(self, d_model: int, max_depth: int = 32, max_children: int = 8):
        super().__init__()
        self.depth_embed = nn.Embedding(max_depth, d_model)
        self.child_embed = nn.Embedding(max_children, d_model)

    def forward(self, x: torch.Tensor, path_depths: torch.Tensor,
                path_child_indices: torch.Tensor) -> torch.Tensor:
        """Add tree-path positional encoding to input.

        Args:
            x: (B, L, D)
            path_depths: (B, L) long — tree depth of each token, clamped [0, max_depth-1].
            path_child_indices: (B, L) long — child rank, clamped [0, max_children-1].

        Returns:
            (B, L, D) with tree-path encoding added.
        """
        path_depths = path_depths.clamp(max=self.depth_embed.num_embeddings - 1)
        path_child_indices = path_child_indices.clamp(max=self.child_embed.num_embeddings - 1)
        return x + self.depth_embed(path_depths) + self.child_embed(path_child_indices)


class NodeEmbedding(nn.Module):
    """Project per-node features to model dimension."""

    def __init__(self, node_feat_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(node_feat_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, K, node_feat_dim)

        Returns:
            (B, K, d_model)
        """
        return self.proj(x)


class ConditioningProjector(nn.Module):
    """Project global conditioning features to model dimension.

    Conditioning is added to every token position (broadcast).
    """

    def __init__(self, conditioning_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(conditioning_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, conditioning_dim)

        Returns:
            (B, d_model)
        """
        return self.proj(x)


class LearnedSummaryPooling(nn.Module):
    """Pool token hidden states into a small set of learned summary slots."""

    def __init__(self, d_model: int, n_slots: int):
        super().__init__()
        self.n_slots = n_slots
        self.scale = d_model ** -0.5
        self.slot_queries = nn.Parameter(torch.randn(n_slots, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        node_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return learned summary slots.

        Args:
            hidden_states: (B, K, D)
            node_mask: (B, K) bool or None

        Returns:
            (B, S, D) learned summaries.
        """
        attn_logits = torch.einsum(
            "sd,bkd->bsk", self.slot_queries, hidden_states) * self.scale
        if node_mask is not None:
            attn_logits = attn_logits.masked_fill(
                ~node_mask.unsqueeze(1), float("-inf"))
        attn = F.softmax(attn_logits, dim=-1)
        summaries = torch.einsum("bsk,bkd->bsd", attn, hidden_states)
        return self.out_norm(summaries)


class CausalTransformerBlock(nn.Module):
    """Single causal transformer block with pre-norm.

    Uses F.scaled_dot_product_attention (SDPA) instead of nn.MultiheadAttention.
    SDPA dispatches to Flash Attention on CUDA, computing attention in O(L)
    memory instead of materializing the full (B, H, L, L) attention matrix.
    """

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        # Manual Q/K/V projections (replaces nn.MultiheadAttention).
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = dropout
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            attn_mask: float mask (-inf=blocked). Accepted shapes:
                (L, L), (B, L, L), or (B, H, L, L).
            key_padding_mask: (B, L) True for padded positions.
            is_causal: If True, use SDPA's built-in causal masking (Flash Attention
                       O(L) memory). Cannot be combined with attn_mask.

        Returns:
            (B, L, D)
        """
        B, L, D = x.shape

        # Pre-norm + Q/K/V projection.
        h = self.norm1(x)
        qkv = self.qkv_proj(h).reshape(B, L, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, head_dim)
        q, k, v = qkv.unbind(0)            # each (B, H, L, head_dim)

        # Build SDPA mask.
        use_causal = is_causal
        sdpa_mask = None

        if attn_mask is not None:
            # Explicit mask (causal+padding, etc.).
            if attn_mask.dim() == 2:
                sdpa_mask = attn_mask.unsqueeze(0).unsqueeze(0)   # (1, 1, L, L)
            elif attn_mask.dim() == 3:
                sdpa_mask = attn_mask.unsqueeze(1)                # (B, 1, L, L)
            else:
                sdpa_mask = attn_mask                             # (B, H, L, L)
            use_causal = False

        # Merge key_padding_mask into sdpa_mask.
        if key_padding_mask is not None:
            # key_padding_mask: (B, L) bool, True=padded → -inf
            pad_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            pad_fill = torch.zeros_like(pad_mask, dtype=q.dtype).masked_fill_(
                pad_mask, float('-inf'))
            if sdpa_mask is not None:
                sdpa_mask = sdpa_mask + pad_fill
            else:
                sdpa_mask = pad_fill
            use_causal = False

        # SDPA: dispatches to Flash Attention when possible.
        dropout_p = self.attn_dropout if self.training else 0.0
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=use_causal,
        )  # (B, H, L, head_dim)

        h = h.transpose(1, 2).reshape(B, L, D)  # (B, L, D)
        h = self.out_proj(h)

        x = x + h
        # Pre-norm FFN.
        h = self.norm2(x)
        x = x + self.ffn(h)
        return x


class ConnectivityScorer(nn.Module):
    """Learned connectivity scorer: embedding → src/tgt → bilinear score.

    Standalone version (not reusing NeuronProjector which expects
    internal_state + identity + footprint concatenation).
    """

    def __init__(self, embedding_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * embedding_dim),
        )
        # Xavier init (not zero — contrastive loss deadlock).
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        nn.init.zeros_(self.net[-1].bias)

        self.scorer = nn.Bilinear(embedding_dim, embedding_dim, 1)

    def forward(self, embeddings: torch.Tensor):
        """Project embeddings to src/tgt pairs.

        Args:
            embeddings: (M, embedding_dim)

        Returns:
            src_emb: (M, E), tgt_emb: (M, E)
        """
        out = self.net(embeddings)
        E = self.embedding_dim
        return out[:, :E], out[:, E:]

    def score(self, src_emb: torch.Tensor, tgt_emb: torch.Tensor) -> torch.Tensor:
        """Bilinear connectivity scores.

        Args:
            src_emb: (P, E)
            tgt_emb: (P, E)

        Returns:
            scores: (P,) logits.
        """
        return self.scorer(src_emb, tgt_emb).squeeze(1)

    def loss(
        self,
        embeddings: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        """BCE contrastive loss with optional per-positive weighting.

        Args:
            embeddings: (M, embedding_dim)
            pos_src, pos_tgt: (P,) connected pair indices.
            neg_src, neg_tgt: (N,) unconnected pair indices.
            pos_weights: (P,) optional weights for positive pairs
                (e.g. log1p(syn_count), normalized to mean=1).

        Returns:
            Scalar BCE loss.
        """
        src_emb, tgt_emb = self.forward(embeddings)
        pos_scores = self.score(src_emb[pos_src], tgt_emb[pos_tgt])
        neg_scores = self.score(src_emb[neg_src], tgt_emb[neg_tgt])

        if pos_weights is not None:
            # Weighted BCE: per-sample weights for positive pairs,
            # weight=1.0 for negatives.
            scores = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([
                torch.ones_like(pos_scores),
                torch.zeros_like(neg_scores),
            ])
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none",
            )
            return (per_sample * weights).mean()
        else:
            scores = torch.cat([pos_scores, neg_scores])
            labels = torch.cat([
                torch.ones_like(pos_scores),
                torch.zeros_like(neg_scores),
            ])
            return F.binary_cross_entropy_with_logits(scores, labels)

    def evaluate(
        self,
        embeddings: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
    ) -> dict:
        """Compute AUROC, AP, and loss."""
        with torch.no_grad():
            src_emb, tgt_emb = self.forward(embeddings)
            pos_scores = self.score(src_emb[pos_src], tgt_emb[pos_tgt])
            neg_scores = self.score(src_emb[neg_src], tgt_emb[neg_tgt])
        return _compute_eval_metrics(pos_scores, neg_scores)


class SummarySlotConnectivityScorer(nn.Module):
    """Connectivity scorer over a small set of learned summary slots."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
        temperature_init: float = 1.0,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * embedding_dim),
        )
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.1)
        nn.init.zeros_(self.net[-1].bias)

        self.scorer = nn.Bilinear(embedding_dim, embedding_dim, 1)
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(temperature_init)))
        self.score_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, summaries: torch.Tensor):
        """Project learned summaries to source/target slot embeddings.

        Args:
            summaries: (M, S, D)

        Returns:
            src_slots: (M, S, E), tgt_slots: (M, S, E)
        """
        out = self.net(summaries)
        e = self.embedding_dim
        return out[..., :e], out[..., e:]

    def score(self, src_slots: torch.Tensor, tgt_slots: torch.Tensor) -> torch.Tensor:
        """Aggregate bilinear scores across summary-slot pairs."""
        if src_slots.dim() == 2:
            src_slots = src_slots.unsqueeze(1)
            tgt_slots = tgt_slots.unsqueeze(1)

        weight = self.scorer.weight.squeeze(0)  # (E, E)
        bias = self.scorer.bias.view(1, 1, 1)
        temperature = self.log_temperature.exp()
        sim = torch.einsum("pse,ef,ptf->pst", src_slots, weight, tgt_slots)
        sim = sim * temperature + bias

        n_pairs = max(src_slots.shape[1] * tgt_slots.shape[1], 1)
        return (torch.logsumexp(sim.flatten(1), dim=1)
                - math.log(n_pairs)
                + self.score_bias)

    def loss(
        self,
        summaries: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: torch.Tensor = None,
    ) -> torch.Tensor:
        src_slots, tgt_slots = self.forward(summaries)
        pos_scores = self.score(src_slots[pos_src], tgt_slots[pos_tgt])
        neg_scores = self.score(src_slots[neg_src], tgt_slots[neg_tgt])

        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([
            torch.ones_like(pos_scores),
            torch.zeros_like(neg_scores),
        ])

        if pos_weights is not None:
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none")
            return (per_sample * weights).mean()

        return F.binary_cross_entropy_with_logits(scores, labels)

    def evaluate(
        self,
        summaries: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
    ) -> dict:
        with torch.no_grad():
            src_slots, tgt_slots = self.forward(summaries)
            pos_scores = self.score(src_slots[pos_src], tgt_slots[pos_tgt])
            neg_scores = self.score(src_slots[neg_src], tgt_slots[neg_tgt])
        return _compute_eval_metrics(pos_scores, neg_scores)


class CrossAttentionBlock(nn.Module):
    """Bidirectional cross-attention block between two sequences.

    Pre-norm style: i attends to j, then j attends to updated i'.
    Separate weights for each direction. Uses SDPA (Flash/memory-efficient
    attention) for O(K) memory instead of O(K²).
    """

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model

        # i → j direction.
        self.norm_q_ij = nn.LayerNorm(d_model)
        self.norm_kv_ij = nn.LayerNorm(d_model)
        self.qkv_proj_ij = nn.Linear(d_model, 3 * d_model)
        self.out_proj_ij = nn.Linear(d_model, d_model)
        self.norm_ffn_ij = nn.LayerNorm(d_model)
        self.ffn_ij = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        # j → i' direction.
        self.norm_q_ji = nn.LayerNorm(d_model)
        self.norm_kv_ji = nn.LayerNorm(d_model)
        self.qkv_proj_ji = nn.Linear(d_model, 3 * d_model)
        self.out_proj_ji = nn.Linear(d_model, d_model)
        self.norm_ffn_ji = nn.LayerNorm(d_model)
        self.ffn_ji = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def _cross_attend(self, q_input, kv_input, qkv_proj, out_proj, kv_mask):
        """Single-direction cross-attention using SDPA.

        Args:
            q_input: (P, K_q, D) query input (pre-normed).
            kv_input: (P, K_kv, D) key/value input (pre-normed).
            qkv_proj: Linear(D, 3D) — Q from q_input, K/V from kv_input.
            out_proj: Linear(D, D) output projection.
            kv_mask: (P, K_kv) bool, True for valid kv positions.

        Returns:
            (P, K_q, D) attention output.
        """
        P, K_q, D = q_input.shape
        K_kv = kv_input.shape[1]
        H = self.n_heads
        head_dim = self.head_dim

        # Project Q from q_input, K/V from kv_input using slices of the
        # shared qkv projection parameters.
        W = qkv_proj.weight  # (3D, D)
        b = qkv_proj.bias    # (3D,)
        W_q, W_k, W_v = W[:D], W[D:2*D], W[2*D:]
        b_q, b_k, b_v = b[:D], b[D:2*D], b[2*D:]

        q = F.linear(q_input, W_q, b_q)     # (P, K_q, D)
        k = F.linear(kv_input, W_k, b_k)    # (P, K_kv, D)
        v = F.linear(kv_input, W_v, b_v)    # (P, K_kv, D)

        # Reshape to (P, H, K, head_dim).
        q = q.view(P, K_q, H, head_dim).transpose(1, 2)
        k = k.view(P, K_kv, H, head_dim).transpose(1, 2)
        v = v.view(P, K_kv, H, head_dim).transpose(1, 2)

        # Build attention mask from kv_mask: (P, 1, 1, K_kv) bool.
        attn_mask = None
        if kv_mask is not None:
            # SDPA expects: True = attend, or float mask with -inf for blocked.
            # Use float mask for compatibility.
            attn_mask = torch.zeros(P, 1, 1, K_kv, device=q.device, dtype=q.dtype)
            attn_mask.masked_fill_(~kv_mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        # SDPA with memory-efficient / flash attention.
        dropout_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

        # Reshape back: (P, H, K_q, head_dim) → (P, K_q, D).
        attn_out = attn_out.transpose(1, 2).contiguous().view(P, K_q, D)
        return out_proj(attn_out)

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        mask_i: torch.Tensor = None,
        mask_j: torch.Tensor = None,
    ) -> tuple:
        """Bidirectional cross-attention.

        Args:
            h_i: (P, K_i, D) hidden states for side i.
            h_j: (P, K_j, D) hidden states for side j.
            mask_i: (P, K_i) bool, True for valid.
            mask_j: (P, K_j) bool, True for valid.

        Returns:
            h_i': (P, K_i, D) updated i states.
            h_j': (P, K_j, D) updated j states.
        """
        # i attends to j.
        q_ij = self.norm_q_ij(h_i)
        kv_ij = self.norm_kv_ij(h_j)
        attn_out = self._cross_attend(q_ij, kv_ij, self.qkv_proj_ij,
                                       self.out_proj_ij, mask_j)
        h_i = h_i + attn_out
        h_i = h_i + self.ffn_ij(self.norm_ffn_ij(h_i))

        # j attends to updated i'.
        q_ji = self.norm_q_ji(h_j)
        kv_ji = self.norm_kv_ji(h_i)
        attn_out = self._cross_attend(q_ji, kv_ji, self.qkv_proj_ji,
                                       self.out_proj_ji, mask_i)
        h_j = h_j + attn_out
        h_j = h_j + self.ffn_ji(self.norm_ffn_ji(h_j))

        return h_i, h_j


class CrossAttentionScorer(nn.Module):
    """Per-pair cross-attention scorer for connectivity prediction.

    For each pair (i, j):
    1. Gather hidden states h_i, h_j from the encoder.
    2. Cross-attend: h_i', h_j' = CrossAttentionBlock(h_i, h_j).
    3. Project: pre = L2_norm(pre_proj(h_i')), post = L2_norm(post_proj(h_j')).
    4. Score: sim = pre @ post.T * temperature → log-mean-exp → logit.
    """

    def __init__(self, cfg: 'MorphoEncoderConfig'):
        super().__init__()
        self.cfg = cfg
        d_model = cfg.d_model
        embedding_dim = cfg.cross_attn_emb_dim
        dropout = cfg.dropout
        self.embedding_dim = embedding_dim
        self.chunk_size = cfg.cross_attn_chunk_size
        self.score_k = cfg.cross_attn_score_k
        self.reduce_chunk_k = cfg.cross_attn_reduce_chunk_k
        self.use_proximity_sampling = bool(cfg.cross_attn_proximity_sampling)
        self.proximity_mode = getattr(cfg, "cross_attn_proximity_mode", "centroid")
        self.synapse_derived_connectivity = bool(cfg.synapse_derived_connectivity)
        self.pair_summary_readout = bool(
            getattr(cfg, "cross_attn_pair_summary_readout", False))

        # Cross-attention blocks.
        self.cross_blocks = nn.ModuleList([
            CrossAttentionBlock(d_model, cfg.cross_attn_n_heads,
                                cfg.cross_attn_ffn_dim, dropout)
            for _ in range(cfg.cross_attn_n_layers)
        ])

        # Learnable temperature and bias.
        self.log_temperature = nn.Parameter(
            torch.tensor(math.log(cfg.cross_attn_temp_init)))
        self.score_bias = nn.Parameter(torch.tensor(0.0))

        # Node positions are set by the trainer/evaluators when needed
        # (soft synapse targets, proximity selection).
        # (M, K, 3) segment midpoint positions in normalized coords.
        self._node_positions = None

        # Single-layer projections: cross-attention already provides
        # nonlinear mixing, so the projection just needs to map to the
        # scoring embedding space. Shared by connectivity (via pooling)
        # and synapse localization (via marginals).
        self.pre_proj = nn.Linear(d_model, embedding_dim)
        self.post_proj = nn.Linear(d_model, embedding_dim)
        nn.init.xavier_uniform_(self.pre_proj.weight, gain=0.1)
        nn.init.zeros_(self.pre_proj.bias)
        nn.init.xavier_uniform_(self.post_proj.weight, gain=0.1)
        nn.init.zeros_(self.post_proj.bias)

        # Synapse marginal bias (per-node score calibration).
        self.syn_pre_bias = nn.Parameter(torch.tensor(0.0))
        self.syn_post_bias = nn.Parameter(torch.tensor(0.0))

        # Optional pair-summary connectivity readout. This appends one learned
        # token to each neuron before cross-attention, then predicts the
        # pair-level logit from the two cross-attended summary tokens plus the
        # node-pair aggregate. Connectivity gradients therefore flow through
        # the pair-local interaction module rather than a parallel pooled head.
        if self.pair_summary_readout:
            self.src_pair_summary_token = nn.Parameter(
                torch.zeros(1, 1, d_model))
            self.tgt_pair_summary_token = nn.Parameter(
                torch.zeros(1, 1, d_model))
            nn.init.normal_(self.src_pair_summary_token, std=0.02)
            nn.init.normal_(self.tgt_pair_summary_token, std=0.02)
            pair_hidden = int(getattr(
                cfg, "cross_attn_pair_summary_hidden_dim", 128))
            pair_in_dim = 4 * d_model + 1
            self.pair_summary_readout_mlp = nn.Sequential(
                nn.LayerNorm(pair_in_dim),
                nn.Linear(pair_in_dim, pair_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pair_hidden, 1),
            )

        # Cross-only scorers can consume the same learned arbor input as the
        # MLP and hybrid-cross controls. Hybrid-cross owns its separate
        # pooled+cross+arbor fusion module, so do not construct two fusers.
        self.concat_arbor_overlap = bool(
            getattr(cfg, "concat_arbor_overlap", False)
            and not getattr(cfg, "hybrid_cross_scorer", False)
        )
        self.arbor_fusion_mode = str(
            getattr(cfg, "arbor_fusion_mode", "mlp") or "mlp")
        self.arbor_penalty_beta = float(
            getattr(cfg, "arbor_penalty_beta", 1.0))
        self.arbor_penalty_tau = float(
            getattr(cfg, "arbor_penalty_tau", 1e-4))
        self.arbor_penalty_temp = float(
            getattr(cfg, "arbor_penalty_temp", 1e-4))
        self.arbor_penalty_eps = float(
            getattr(cfg, "arbor_penalty_eps", 1e-8))
        self.arbor_fusion = None
        if self.concat_arbor_overlap and self.arbor_fusion_mode == "mlp":
            self.arbor_fusion = LearnedArborFusion(
                n_morph_scores=1,
                hidden_dim=int(getattr(
                    cfg, "concat_arbor_overlap_hidden_dim", 16)),
                arbor_scale=self.arbor_penalty_tau,
            )

    def _fuse_arbor_overlap(
        self,
        scores: torch.Tensor,
        arbor_overlap: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply configured cross-only arbor fusion to pair logits."""
        if not self.concat_arbor_overlap or arbor_overlap is None:
            return scores
        arbor = arbor_overlap.to(device=scores.device, dtype=scores.dtype)
        if self.arbor_fusion_mode == "mlp":
            if self.arbor_fusion is None:
                raise RuntimeError("Learned arbor fusion was not initialized")
            return self.arbor_fusion(scores, scores, arbor)
        return apply_arbor_penalty(
            scores,
            arbor,
            mode=self.arbor_fusion_mode,
            beta=self.arbor_penalty_beta,
            tau=self.arbor_penalty_tau,
            temp=self.arbor_penalty_temp,
            eps=self.arbor_penalty_eps,
        )

    def _cross_attend_chunk(
        self,
        h_src: torch.Tensor,
        h_tgt: torch.Tensor,
        mask_src: torch.Tensor = None,
        mask_tgt: torch.Tensor = None,
    ) -> tuple:
        """Run cross-attention blocks on a chunk of pairs.

        Uses gradient checkpointing during training to reduce memory —
        QKV projections and attention intermediates are recomputed during
        backward instead of stored.

        Args:
            h_src: (C, K, D)
            h_tgt: (C, K, D)
            mask_src: (C, K) bool or None.
            mask_tgt: (C, K) bool or None.

        Returns:
            h_src': (C, K, D), h_tgt': (C, K, D)
        """
        use_ckpt = (self.training
                    and h_src.is_cuda
                    and torch.is_grad_enabled())
        for block in self.cross_blocks:
            if use_ckpt:
                def _run_block(hs, ht, ms, mt, _block=block):
                    return _block(hs, ht, ms, mt)
                h_src, h_tgt = torch.utils.checkpoint.checkpoint(
                    _run_block, h_src, h_tgt, mask_src, mask_tgt,
                    use_reentrant=False,
                )
            else:
                h_src, h_tgt = block(h_src, h_tgt, mask_src, mask_tgt)
        return h_src, h_tgt

    def _append_pair_summary_tokens(
        self,
        h_src: torch.Tensor,
        h_tgt: torch.Tensor,
        mask_src: Optional[torch.Tensor],
        mask_tgt: Optional[torch.Tensor],
    ) -> tuple:
        """Append learned pair-summary tokens before cross-attention."""
        if not self.pair_summary_readout:
            return h_src, h_tgt, mask_src, mask_tgt

        c = h_src.shape[0]
        src_token = self.src_pair_summary_token.to(
            device=h_src.device, dtype=h_src.dtype).expand(c, -1, -1)
        tgt_token = self.tgt_pair_summary_token.to(
            device=h_tgt.device, dtype=h_tgt.dtype).expand(c, -1, -1)
        h_src = torch.cat([h_src, src_token], dim=1)
        h_tgt = torch.cat([h_tgt, tgt_token], dim=1)

        if mask_src is not None:
            summary_mask = torch.ones(
                c, 1, dtype=torch.bool, device=mask_src.device)
            mask_src = torch.cat([mask_src, summary_mask], dim=1)
        if mask_tgt is not None:
            summary_mask = torch.ones(
                c, 1, dtype=torch.bool, device=mask_tgt.device)
            mask_tgt = torch.cat([mask_tgt, summary_mask], dim=1)
        return h_src, h_tgt, mask_src, mask_tgt

    def _split_pair_summary_tokens(
        self,
        h_src: torch.Tensor,
        h_tgt: torch.Tensor,
        mask_src: Optional[torch.Tensor],
        mask_tgt: Optional[torch.Tensor],
    ) -> tuple:
        """Remove pair-summary tokens after cross-attention."""
        if not self.pair_summary_readout:
            return h_src, h_tgt, mask_src, mask_tgt, None, None

        src_summary = h_src[:, -1]
        tgt_summary = h_tgt[:, -1]
        h_src = h_src[:, :-1]
        h_tgt = h_tgt[:, :-1]
        if mask_src is not None:
            mask_src = mask_src[:, :-1]
        if mask_tgt is not None:
            mask_tgt = mask_tgt[:, :-1]
        return h_src, h_tgt, mask_src, mask_tgt, src_summary, tgt_summary

    def _pair_summary_scores(
        self,
        src_summary: torch.Tensor,
        tgt_summary: torch.Tensor,
        aggregate_scores: torch.Tensor,
    ) -> torch.Tensor:
        """Predict connectivity from cross-attended pair summaries."""
        pair_features = torch.cat([
            src_summary,
            tgt_summary,
            (src_summary - tgt_summary).abs(),
            src_summary * tgt_summary,
            aggregate_scores.unsqueeze(-1),
        ], dim=-1)
        return self.pair_summary_readout_mlp(pair_features).squeeze(-1)

    def _has_scoring_budget(self) -> bool:
        """Whether scorer-side token subselection is enabled."""
        return self.score_k > 0

    def _select_scoring_tokens(
        self,
        h: torch.Tensor,
        mask: Optional[torch.Tensor],
        score_k: Optional[int] = None,
    ) -> tuple:
        """Subsample each sequence to a scorer-side token budget.

        Uses deterministic approximately-uniform sampling over the valid prefix.
        Returns the selected hidden states, selected masks, and selected original
        token indices. When the side budget is <= 0 or the sequence is already
        short enough, this is a no-op.
        """
        if score_k is None:
            score_k = self.score_k
        if score_k <= 0 or h.shape[1] <= score_k:
            return h, mask, None

        c, k, d = h.shape
        k_sel = min(score_k, k)
        device = h.device

        if mask is not None:
            valid_counts = mask.sum(dim=1).clamp(min=1)
        else:
            valid_counts = torch.full((c,), k, dtype=torch.long, device=device)

        # Keep at most one sampled copy of each valid token. When a neuron's
        # valid prefix is shorter than score_k, sample only within that prefix
        # and mark the remainder invalid instead of duplicating early tokens.
        k_eff = torch.minimum(
            valid_counts, torch.full_like(valid_counts, k_sel))
        sel_valid = (
            torch.arange(k_sel, device=device).unsqueeze(0)
            < k_eff.unsqueeze(1)
        )

        if k_sel == 1:
            sel_idx = torch.zeros((c, 1), dtype=torch.long, device=device)
        else:
            base = torch.arange(k_sel, device=device, dtype=torch.float32).unsqueeze(0)
            eff_span = (k_eff - 1).clamp(min=0).to(torch.float32).unsqueeze(1)
            eff_denom = (k_eff - 1).clamp(min=1).to(torch.float32).unsqueeze(1)
            sel_idx = torch.round(base * eff_span / eff_denom).long()
            sel_idx = torch.where(sel_valid, sel_idx, torch.zeros_like(sel_idx))

        gather_idx = sel_idx.unsqueeze(-1).expand(-1, -1, d)
        h_sel = h.gather(1, gather_idx)

        if mask is not None:
            sel_mask = sel_valid
        else:
            sel_mask = None

        return h_sel, sel_mask, sel_idx

    def _select_proximity_tokens(
        self,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        mask_src: Optional[torch.Tensor],
        mask_tgt: Optional[torch.Tensor],
        src_score_k: Optional[int] = None,
        tgt_score_k: Optional[int] = None,
    ) -> tuple:
        """Select tokens prioritizing spatial proximity to the partner neuron.

        For each neuron in a pair, selects score_k tokens:
          - Half closest to the partner's centroid (interaction zone)
          - Half uniformly spaced (global context)

        Args:
            pos_src: (C, K_src, 3) source positions.
            pos_tgt: (C, K_tgt, 3) target positions.
            mask_src: (C, K_src) bool or None.
            mask_tgt: (C, K_tgt) bool or None.

        Returns:
            src_sel: (C, score_k) long indices into K_src.
            tgt_sel: (C, score_k) long indices into K_tgt.
        """
        C = pos_src.shape[0]
        device = pos_src.device
        if src_score_k is None:
            src_score_k = self.score_k
        if tgt_score_k is None:
            tgt_score_k = self.score_k

        def _pairwise_min_dist(pos_self, pos_partner, mask_self, mask_partner):
            """Tiled min squared distance from each self token to partner tokens."""
            C, K = pos_self.shape[:2]
            min_dist = torch.full(
                (C, K), float("inf"), device=device, dtype=pos_self.dtype)
            tile = max(1, int(self.reduce_chunk_k))
            for start in range(0, pos_partner.shape[1], tile):
                end = min(start + tile, pos_partner.shape[1])
                partner_blk = pos_partner[:, start:end]
                diff = pos_self.unsqueeze(2) - partner_blk.unsqueeze(1)
                dist_sq = (diff * diff).sum(dim=-1)
                if mask_partner is not None:
                    blk_mask = mask_partner[:, start:end]
                    dist_sq = dist_sq.masked_fill(~blk_mask.unsqueeze(1), float("inf"))
                min_dist = torch.minimum(min_dist, dist_sq.min(dim=2).values)
            if mask_self is not None:
                min_dist = min_dist.masked_fill(~mask_self, float("inf"))
            return min_dist

        def _select_one(pos_self, pos_partner, mask_self, mask_partner, score_k):
            """Select k_sel tokens from self, biased toward partner."""
            C, K = pos_self.shape[:2]
            if score_k <= 0 or K <= score_k:
                return torch.arange(K, device=device).unsqueeze(0).expand(C, -1)
            k_sel = min(score_k, K)
            k_prox = k_sel // 2  # half proximity/contact zone, half uniform
            k_unif = k_sel - k_prox

            if self.proximity_mode == "pairwise":
                # Contact-zone selection: closest to any valid partner token.
                dist = _pairwise_min_dist(
                    pos_self, pos_partner, mask_self, mask_partner)
            else:
                # Legacy policy: closest to partner centroid.
                if mask_partner is not None:
                    w = mask_partner.float().unsqueeze(-1)  # (C, K_p, 1)
                    centroid = (pos_partner * w).sum(1) / w.sum(1).clamp(min=1)
                else:
                    centroid = pos_partner.mean(dim=1)  # (C, 3)
                dist = (pos_self - centroid.unsqueeze(1)).norm(dim=-1)  # (C, K)
                if mask_self is not None:
                    dist = dist.masked_fill(~mask_self, float('inf'))

            # Closest k_prox tokens.
            if k_prox > 0:
                _, prox_idx = dist.topk(min(k_prox, K), dim=1, largest=False)
            else:
                prox_idx = torch.zeros(C, 0, dtype=torch.long, device=device)

            # Uniform tokens (same as _select_scoring_tokens).
            if mask_self is not None:
                valid_counts = mask_self.sum(dim=1).clamp(min=1)
            else:
                valid_counts = torch.full((C,), K, dtype=torch.long, device=device)
            k_eff = torch.minimum(valid_counts,
                                  torch.full_like(valid_counts, k_unif))
            if k_unif > 0:
                base = torch.arange(k_unif, device=device, dtype=torch.float32).unsqueeze(0)
                eff_span = (k_eff - 1).clamp(min=0).float().unsqueeze(1)
                eff_denom = (k_eff - 1).clamp(min=1).float().unsqueeze(1)
                unif_idx = torch.round(base * eff_span / eff_denom).long()
            else:
                unif_idx = torch.zeros(C, 0, dtype=torch.long, device=device)

            # Combine and deduplicate (keep unique, fill with uniform if needed).
            combined = torch.cat([prox_idx, unif_idx], dim=1)
            # Sort and take first k_sel unique per row.
            combined = combined.sort(dim=1).values
            # Clamp to valid range.
            K_max = K - 1
            combined = combined.clamp(0, K_max)
            # Take first k_sel.
            if combined.shape[1] > k_sel:
                combined = combined[:, :k_sel]
            elif combined.shape[1] < k_sel:
                # Pad with zeros.
                pad = torch.zeros(C, k_sel - combined.shape[1],
                                  dtype=torch.long, device=device)
                combined = torch.cat([combined, pad], dim=1)
            return combined

        src_sel = _select_one(pos_src, pos_tgt, mask_src, mask_tgt, src_score_k)
        tgt_sel = _select_one(pos_tgt, pos_src, mask_tgt, mask_src, tgt_score_k)
        return src_sel, tgt_sel

    def _gather_label_tokens(
        self,
        labels: torch.Tensor,
        selection_idx: Optional[torch.Tensor],
        selection_mask: Optional[torch.Tensor],
    ) -> tuple:
        """Gather label vectors to the scorer-selected token subset."""
        if selection_idx is None:
            return labels, selection_mask

        k_label = labels.shape[1]
        gather_idx = selection_idx.clamp(max=max(k_label - 1, 0)).to(labels.device)
        gathered = labels.gather(1, gather_idx)
        if selection_mask is not None:
            valid = selection_mask.to(labels.device)
            valid = valid & (selection_idx.to(labels.device) < k_label)
            gathered = gathered * valid.to(gathered.dtype)
        else:
            valid = None
        return gathered, valid

    def _gather_selected_positions(
        self,
        pair_idx: torch.Tensor,
        selection_idx: Optional[torch.Tensor],
        selection_mask: Optional[torch.Tensor],
        out_device: torch.device,
        out_dtype: torch.dtype,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Gather scorer-selected token positions for localization supervision."""
        if self._node_positions is None or selection_idx is None:
            return None, selection_mask

        pos = self._node_positions
        pair_idx_local = pair_idx.to(pos.device, non_blocking=True)
        pair_pos = pos[pair_idx_local]
        k_pos = pair_pos.shape[1]
        gather_idx = selection_idx.clamp(max=max(k_pos - 1, 0)).to(pos.device)
        gathered = pair_pos.gather(
            1, gather_idx.unsqueeze(-1).expand(-1, -1, 3))

        if selection_mask is not None:
            valid = selection_mask.to(pos.device)
            valid = valid & (selection_idx.to(pos.device) < k_pos)
            gathered = gathered.masked_fill(~valid.unsqueeze(-1), 0.0)
        else:
            valid = selection_idx.to(pos.device) < k_pos

        return (
            gathered.to(out_device, dtype=out_dtype, non_blocking=True),
            valid.to(out_device, non_blocking=True),
        )

    def _build_soft_synapse_targets(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        positions: Optional[torch.Tensor],
        side: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-pair target distributions over selected tokens."""
        target = labels.float() * valid_mask.float()
        sigma = float(getattr(self.cfg, "synapse_node_soft_sigma", 0.0))
        if side == "pre":
            side_sigma = float(getattr(self.cfg, "synapse_node_pre_soft_sigma", -1.0))
            if side_sigma >= 0:
                sigma = side_sigma
        elif side == "post":
            side_sigma = float(getattr(self.cfg, "synapse_node_post_soft_sigma", -1.0))
            if side_sigma >= 0:
                sigma = side_sigma
        if positions is not None and sigma > 0:
            positive_mask = target > 0
            if positive_mask.any():
                diff = positions.unsqueeze(2) - positions.unsqueeze(1)
                dist_sq = (diff * diff).sum(dim=-1)
                kernel = torch.exp(-dist_sq / (2 * sigma * sigma))
                kernel = kernel * positive_mask.unsqueeze(1).to(kernel.dtype)
                target = kernel.sum(dim=2) * valid_mask.float()

        target_sum = target.sum(dim=1, keepdim=True)
        has_target = target_sum.squeeze(1) > 0
        target = target / target_sum.clamp(min=1e-8)

        eps = float(getattr(self.cfg, "synapse_node_label_smoothing", 0.0))
        if eps > 0:
            uniform = valid_mask.float()
            uniform = uniform / uniform.sum(dim=1, keepdim=True).clamp(min=1.0)
            mixed = (1.0 - eps) * target + eps * uniform
            target = torch.where(has_target.unsqueeze(1), mixed, target)

        return target, has_target

    def _tiled_logmeanexp_scores(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        tgt_mask: Optional[torch.Tensor],
        temperature: torch.Tensor,
    ) -> tuple:
        """Exact log-mean-exp aggregation without materializing full sim.

        Returns:
            base_scores: (C,) raw logmeanexp scores.
            row_marginals: (C, K_s) per-source-node logmeanexp over targets.
        """
        tile = max(1, int(self.reduce_chunk_k))
        row_acc = None
        for start in range(0, post.shape[1], tile):
            end = min(start + tile, post.shape[1])
            sim_blk = torch.bmm(pre, post[:, start:end].transpose(1, 2)) * temperature
            if src_mask is not None:
                sim_blk = sim_blk.masked_fill(~src_mask.unsqueeze(2), float('-inf'))
            if tgt_mask is not None:
                blk_mask = tgt_mask[:, start:end]
                sim_blk = sim_blk.masked_fill(~blk_mask.unsqueeze(1), float('-inf'))
            blk_row = torch.logsumexp(sim_blk, dim=2)  # (C, K_s)
            row_acc = blk_row if row_acc is None else torch.logaddexp(row_acc, blk_row)

        if src_mask is not None and tgt_mask is not None:
            n_valid = (src_mask.float().sum(1) * tgt_mask.float().sum(1)).clamp(min=1)
            n_valid_tgt = tgt_mask.float().sum(1, keepdim=True).clamp(min=1)
        else:
            K_s, K_t = pre.shape[1], post.shape[1]
            n_valid = torch.tensor(K_s * K_t, dtype=pre.dtype, device=pre.device)
            n_valid_tgt = torch.tensor(K_t, dtype=pre.dtype, device=pre.device)

        # Global score: logsumexp over rows of the row accumulator.
        global_lse = torch.logsumexp(row_acc, dim=1)
        base_scores = global_lse - torch.log(n_valid) + self.score_bias

        # Row marginals: normalize each row by number of valid targets.
        row_marginals = row_acc - torch.log(n_valid_tgt)
        if src_mask is not None:
            row_marginals = row_marginals.masked_fill(~src_mask, float('-inf'))

        return base_scores, row_marginals

    def _tiled_synapse_marginals(
        self,
        pre: torch.Tensor,
        post: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        tgt_mask: Optional[torch.Tensor],
        temperature: torch.Tensor,
        topk: Optional[int] = None,
    ) -> tuple:
        """Top-K synapse marginals without materializing full sim.

        For each source node, aggregates only the K strongest target matches
        (logsumexp over top-K). This focuses gradient on actual synapse
        candidates rather than spreading it across all targets. Biologically
        motivated: a pre-synaptic node connects to 1-3 specific post-synaptic
        nodes, not to the entire partner skeleton.

        Same for column marginals (per target node, top-K source matches).
        """
        if topk is None:
            topk = int(getattr(self.cfg, "synapse_marginal_topk", 5))
        tile = max(1, int(self.reduce_chunk_k))

        # Accumulate top-K values across tiles for row marginals.
        # Keep (C, K_src, topk) running buffer of best sim values.
        C = pre.shape[0]
        K_src = pre.shape[1]
        K_tgt = post.shape[1]
        device = pre.device
        k = min(topk, K_tgt)

        # Initialize with -inf.
        row_topk = torch.full((C, K_src, k), float('-inf'), device=device, dtype=pre.dtype)
        for start in range(0, K_tgt, tile):
            end = min(start + tile, K_tgt)
            sim_blk = torch.bmm(pre, post[:, start:end].transpose(1, 2)) * temperature
            if src_mask is not None:
                sim_blk = sim_blk.masked_fill(~src_mask.unsqueeze(2), float('-inf'))
            if tgt_mask is not None:
                blk_mask = tgt_mask[:, start:end]
                sim_blk = sim_blk.masked_fill(~blk_mask.unsqueeze(1), float('-inf'))
            # Merge this tile's values with running top-K.
            combined = torch.cat([row_topk, sim_blk], dim=2)  # (C, K_src, k + tile_size)
            row_topk = combined.topk(k, dim=2).values  # (C, K_src, k)

        # Row marginals: logsumexp over top-K, normalized by K.
        raw_pre = torch.logsumexp(row_topk, dim=2) - math.log(k)
        if src_mask is not None:
            raw_pre = raw_pre.masked_fill(~src_mask, 0.0)
        pre_marginals = raw_pre + self.syn_pre_bias

        # Column marginals: same approach, top-K source matches per target.
        k_col = min(topk, K_src)
        col_topk = torch.full((C, K_tgt, k_col), float('-inf'), device=device, dtype=pre.dtype)
        for start in range(0, K_src, tile):
            end = min(start + tile, K_src)
            sim_blk = torch.bmm(pre[:, start:end], post.transpose(1, 2)) * temperature
            if src_mask is not None:
                blk_mask = src_mask[:, start:end]
                sim_blk = sim_blk.masked_fill(~blk_mask.unsqueeze(2), float('-inf'))
            if tgt_mask is not None:
                sim_blk = sim_blk.masked_fill(~tgt_mask.unsqueeze(1), float('-inf'))
            sim_blk_t = sim_blk.transpose(1, 2)  # (C, K_tgt_tile... no)
            # sim_blk is (C, tile_src, K_tgt). We need per-target-column top-K.
            # Transpose to (C, K_tgt, tile_src) for topk along dim=2.
            combined = torch.cat([col_topk, sim_blk.transpose(1, 2)], dim=2)
            col_topk = combined.topk(k_col, dim=2).values

        raw_post = torch.logsumexp(col_topk, dim=2) - math.log(k_col)
        if tgt_mask is not None:
            raw_post = raw_post.masked_fill(~tgt_mask, 0.0)
        post_marginals = raw_post + self.syn_post_bias

        return pre_marginals, post_marginals

    def _connectivity_from_marginals(
        self,
        pre_marginals: torch.Tensor,
        post_marginals: torch.Tensor,
        src_mask: Optional[torch.Tensor],
        tgt_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Derive connectivity score from per-node synapse marginals.

        Connectivity = soft-OR over synapse probabilities: if any node
        is predicted as synaptic, the pair is connected. Uses logsumexp
        over marginals as a differentiable soft-count of predicted sites.

        This aligns connectivity and synapse localization: the connectivity
        gradient flows THROUGH the per-node scores, so improving localization
        directly improves connectivity prediction.

        Args:
            pre_marginals: (C, K_s) per-source-node synapse scores.
            post_marginals: (C, K_t) per-target-node synapse scores.
            src_mask: (C, K_s) bool or None.
            tgt_mask: (C, K_t) bool or None.

        Returns:
            (C,) connectivity logits.
        """
        # Mask invalid positions with -inf before logsumexp.
        pre = pre_marginals.clone()
        post = post_marginals.clone()
        if src_mask is not None:
            pre = pre.masked_fill(~src_mask, float('-inf'))
        if tgt_mask is not None:
            post = post.masked_fill(~tgt_mask, float('-inf'))

        # Soft-count: logsumexp is a smooth approximation of max but
        # retains gradient for all contributing nodes.
        # Average pre and post evidence (both must indicate a connection).
        n_valid_src = src_mask.float().sum(1).clamp(min=1) if src_mask is not None else pre.shape[1]
        n_valid_tgt = tgt_mask.float().sum(1).clamp(min=1) if tgt_mask is not None else post.shape[1]

        pre_score = torch.logsumexp(pre, dim=1) - torch.log(n_valid_src)
        post_score = torch.logsumexp(post, dim=1) - torch.log(n_valid_tgt)

        return (pre_score + post_score) / 2.0

    def _score_chunk(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Score a single chunk of pairs with cross-attention.

        Args:
            hidden_states: (M, K, D) all neurons' hidden states.
            node_mask: (M, K) bool.
            src_idx: (C,) source neuron indices.
            tgt_idx: (C,) target neuron indices.

        Returns:
            scores: (C,) logit scores.
        """
        param_device = self.log_temperature.device
        param_dtype = next(self.parameters()).dtype
        if src_idx.device != hidden_states.device:
            src_idx_local = src_idx.to(hidden_states.device)
            tgt_idx_local = tgt_idx.to(hidden_states.device)
        else:
            src_idx_local = src_idx
            tgt_idx_local = tgt_idx

        temperature = self.log_temperature.exp()

        h_src = hidden_states[src_idx_local]   # (C, K, D)
        h_tgt = hidden_states[tgt_idx_local]   # (C, K, D)
        m_src = node_mask[src_idx_local] if node_mask is not None else None
        m_tgt = node_mask[tgt_idx_local] if node_mask is not None else None

        # Gather positions for proximity-aware token selection.
        p_src = None
        p_tgt = None
        if self.use_proximity_sampling and self._node_positions is not None:
            K_h = h_src.shape[1]
            K_p = self._node_positions.shape[1]
            pos = self._node_positions
            if K_p > K_h:
                pos = pos[:, :K_h]
            elif K_p < K_h:
                pad = pos.new_zeros(pos.shape[0], K_h - K_p, 3)
                pos = torch.cat([pos, pad], dim=1)
            p_src = pos[src_idx_local]
            p_tgt = pos[tgt_idx_local]

        if h_src.device != param_device or h_src.dtype != param_dtype:
            h_src = h_src.to(param_device, dtype=param_dtype, non_blocking=True)
            h_tgt = h_tgt.to(param_device, dtype=param_dtype, non_blocking=True)
            if m_src is not None:
                m_src = m_src.to(param_device, non_blocking=True)
            if m_tgt is not None:
                m_tgt = m_tgt.to(param_device, non_blocking=True)
            if p_src is not None:
                p_src = p_src.to(param_device, dtype=param_dtype, non_blocking=True)
                p_tgt = p_tgt.to(param_device, dtype=param_dtype, non_blocking=True)

        # Token subsampling: proximity-aware if enabled AND positions available, else uniform.
        if (self.use_proximity_sampling
                and p_src is not None and p_tgt is not None
                and self._has_scoring_budget()):
            src_sel, tgt_sel = self._select_proximity_tokens(
                p_src, p_tgt, m_src, m_tgt)
            C, K_sel = src_sel.shape[0], src_sel.shape[1]
            d = h_src.shape[2]
            h_src = h_src.gather(1, src_sel.unsqueeze(-1).expand(-1, -1, d))
            h_tgt = h_tgt.gather(1, tgt_sel.unsqueeze(-1).expand(-1, -1, d))
            if m_src is not None:
                m_src = m_src.gather(1, src_sel)
            if m_tgt is not None:
                m_tgt = m_tgt.gather(1, tgt_sel)
        else:
            h_src, m_src, src_sel = self._select_scoring_tokens(
                h_src, m_src, score_k=self.score_k)
            h_tgt, m_tgt, tgt_sel = self._select_scoring_tokens(
                h_tgt, m_tgt, score_k=self.score_k)

        # Cross-attend. Pair-summary tokens, when enabled, participate in
        # cross-attention but are removed before the node×node similarity
        # matrix so localization still indexes only real morphology tokens.
        h_src, h_tgt, m_src, m_tgt = self._append_pair_summary_tokens(
            h_src, h_tgt, m_src, m_tgt)
        h_src, h_tgt = self._cross_attend_chunk(h_src, h_tgt, m_src, m_tgt)
        h_src, h_tgt, m_src, m_tgt, src_summary, tgt_summary = (
            self._split_pair_summary_tokens(h_src, h_tgt, m_src, m_tgt))

        # Project to L2-normalized embeddings (shared with synapse head).
        pre = F.normalize(self.pre_proj(h_src), dim=-1)   # (C, K, E)
        post = F.normalize(self.post_proj(h_tgt), dim=-1)  # (C, K, E)

        if self.synapse_derived_connectivity:
            # Derive connectivity from synapse marginals — aligns the two tasks.
            pre_marg, post_marg = self._tiled_synapse_marginals(
                pre, post, m_src, m_tgt, temperature)
            return self._connectivity_from_marginals(
                pre_marg, post_marg, m_src, m_tgt)

        scores, _ = self._tiled_logmeanexp_scores(
            pre, post, m_src, m_tgt, temperature)
        if self.pair_summary_readout:
            return self._pair_summary_scores(
                src_summary, tgt_summary, scores)
        return scores

    def _score_chunk_with_marginals(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
    ) -> tuple:
        """Score a chunk and return per-node synapse marginals.

        Args:
            hidden_states: (M, K, D) all neurons' hidden states.
            node_mask: (M, K) bool.
            src_idx: (C,) source neuron indices.
            tgt_idx: (C,) target neuron indices.
        Returns:
            scores: (C,) connectivity logits.
            pre_marginals: (C, K) per-source-node synapse scores.
            post_marginals: (C, K) per-target-node synapse scores.
        """
        param_device = self.log_temperature.device
        param_dtype = next(self.parameters()).dtype
        if src_idx.device != hidden_states.device:
            src_idx_local = src_idx.to(hidden_states.device)
            tgt_idx_local = tgt_idx.to(hidden_states.device)
        else:
            src_idx_local = src_idx
            tgt_idx_local = tgt_idx

        temperature = self.log_temperature.exp()

        h_src = hidden_states[src_idx_local]
        h_tgt = hidden_states[tgt_idx_local]
        m_src = node_mask[src_idx_local] if node_mask is not None else None
        m_tgt = node_mask[tgt_idx_local] if node_mask is not None else None

        p_src = None
        p_tgt = None
        if self.use_proximity_sampling and self._node_positions is not None:
            K_h = h_src.shape[1]
            K_p = self._node_positions.shape[1]
            pos = self._node_positions
            if K_p > K_h:
                pos = pos[:, :K_h]
            elif K_p < K_h:
                pad = pos.new_zeros(pos.shape[0], K_h - K_p, 3)
                pos = torch.cat([pos, pad], dim=1)
            p_src = pos[src_idx_local]
            p_tgt = pos[tgt_idx_local]

        if h_src.device != param_device or h_src.dtype != param_dtype:
            h_src = h_src.to(param_device, dtype=param_dtype, non_blocking=True)
            h_tgt = h_tgt.to(param_device, dtype=param_dtype, non_blocking=True)
            if m_src is not None:
                m_src = m_src.to(param_device, non_blocking=True)
            if m_tgt is not None:
                m_tgt = m_tgt.to(param_device, non_blocking=True)
            if p_src is not None:
                p_src = p_src.to(param_device, dtype=param_dtype, non_blocking=True)
                p_tgt = p_tgt.to(param_device, dtype=param_dtype, non_blocking=True)

        # Token subsampling: proximity-aware if enabled AND positions available, else uniform.
        if (self.use_proximity_sampling
                and p_src is not None and p_tgt is not None
                and self._has_scoring_budget()):
            src_sel_idx, tgt_sel_idx = self._select_proximity_tokens(
                p_src, p_tgt, m_src, m_tgt)
            d = h_src.shape[2]
            h_src = h_src.gather(1, src_sel_idx.unsqueeze(-1).expand(-1, -1, d))
            h_tgt = h_tgt.gather(1, tgt_sel_idx.unsqueeze(-1).expand(-1, -1, d))
            if m_src is not None:
                m_src = m_src.gather(1, src_sel_idx)
            if m_tgt is not None:
                m_tgt = m_tgt.gather(1, tgt_sel_idx)
        else:
            h_src, m_src, src_sel_idx = self._select_scoring_tokens(
                h_src, m_src, score_k=self.score_k)
            h_tgt, m_tgt, tgt_sel_idx = self._select_scoring_tokens(
                h_tgt, m_tgt, score_k=self.score_k)

        h_src, h_tgt, m_src, m_tgt = self._append_pair_summary_tokens(
            h_src, h_tgt, m_src, m_tgt)
        h_src, h_tgt = self._cross_attend_chunk(h_src, h_tgt, m_src, m_tgt)
        h_src, h_tgt, m_src, m_tgt, src_summary, tgt_summary = (
            self._split_pair_summary_tokens(h_src, h_tgt, m_src, m_tgt))

        pre = F.normalize(self.pre_proj(h_src), dim=-1)
        post = F.normalize(self.post_proj(h_tgt), dim=-1)

        # Synapse marginals: row/col readout from embeddings.
        # When synapse_derived_connectivity=True, connectivity flows through
        # these marginals (no detach). Otherwise detach to prevent conflict.
        marg_temp = temperature if self.synapse_derived_connectivity else temperature.detach()
        pre_marginals, post_marginals = self._tiled_synapse_marginals(
            pre, post, m_src, m_tgt, marg_temp)

        # Connectivity score.
        if self.synapse_derived_connectivity:
            # Derive connectivity FROM the marginals — aligned gradient.
            scores = self._connectivity_from_marginals(
                pre_marginals, post_marginals, m_src, m_tgt)
        else:
            scores, _ = self._tiled_logmeanexp_scores(
                pre, post, m_src, m_tgt, temperature)
        if self.pair_summary_readout:
            scores = self._pair_summary_scores(
                src_summary, tgt_summary, scores)

        return (scores, pre_marginals, post_marginals,
                src_sel_idx, tgt_sel_idx, m_src, m_tgt)

    def score_pairs_with_marginals(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
        return_selection: bool = False,
        arbor_overlap: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Score pairs with synapse marginals, chunked for memory.

        Args:
            hidden_states: (M, K, D) all neurons' hidden states.
            node_mask: (M, K) bool — True for valid nodes.
            src_idx: (P,) source neuron indices.
            tgt_idx: (P,) target neuron indices.

        Returns:
            scores: (P,) logit scores.
            pre_marginals: (P, K_sel) per-source-node synapse scores.
            post_marginals: (P, K_sel) per-target-node synapse scores.
        """
        P = len(src_idx)
        cs = self.chunk_size
        if cs > 0 and P > cs:
            all_scores = []
            all_pre = []
            all_post = []
            all_src_idx = []
            all_tgt_idx = []
            all_src_mask = []
            all_tgt_mask = []
            for start in range(0, P, cs):
                end = min(start + cs, P)
                chunk_out = self._score_chunk_with_marginals(
                    hidden_states, node_mask,
                    src_idx[start:end], tgt_idx[start:end],
                )
                s, pm, qm, si, ti, sm, tm = chunk_out
                all_scores.append(s)
                all_pre.append(pm)
                all_post.append(qm)
                all_src_idx.append(si)
                all_tgt_idx.append(ti)
                all_src_mask.append(sm)
                all_tgt_mask.append(tm)
            scores = self._fuse_arbor_overlap(
                torch.cat(all_scores), arbor_overlap)
            out = (scores, torch.cat(all_pre), torch.cat(all_post))
            if return_selection:
                return out + (
                    None if all_src_idx[0] is None else torch.cat(all_src_idx),
                    None if all_tgt_idx[0] is None else torch.cat(all_tgt_idx),
                    None if all_src_mask[0] is None else torch.cat(all_src_mask),
                    None if all_tgt_mask[0] is None else torch.cat(all_tgt_mask),
                )
            return out
        else:
            chunk_out = self._score_chunk_with_marginals(
                hidden_states, node_mask, src_idx, tgt_idx)
            scores = self._fuse_arbor_overlap(
                chunk_out[0], arbor_overlap)
            fused_out = (scores,) + chunk_out[1:]
            if return_selection:
                return fused_out
            return fused_out[:3]

    def conn_loss_with_synapse(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: Optional[torch.Tensor] = None,
        syn_pair_mask: Optional[torch.Tensor] = None,
        pre_labels: Optional[torch.Tensor] = None,
        post_labels: Optional[torch.Tensor] = None,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Joint connectivity + synapse node loss from shared similarity matrix.

        Synapse supervision is applied only on positive pairs that have labels
        (indicated by syn_pair_mask). Negative pairs are scored without marginals.

        Args:
            hidden_states: (S, K, D)
            node_mask: (S, K) bool.
            pos_src, pos_tgt: (P,) local indices.
            neg_src, neg_tgt: (N,) local indices.
            pos_weights: (P,) optional per-positive weights.
            syn_pair_mask: (P,) bool — which positive pairs have synapse labels.
            pre_labels: (N_labeled, K_label) binary — pre-synaptic node labels.
            post_labels: (N_labeled, K_label) binary — post-synaptic node labels.

        Returns:
            conn_loss: scalar connectivity BCE loss.
            syn_node_loss: scalar synapse node BCE loss (0 if no labels).
        """
        # Score positive pairs with marginals.
        result = self.score_pairs_with_marginals(
            hidden_states, node_mask, pos_src, pos_tgt,
            return_selection=True,
            arbor_overlap=arbor_overlap_pos)
        pos_scores, pre_marg, post_marg = result[:3]
        src_sel_idx, tgt_sel_idx, src_sel_mask, tgt_sel_mask = result[3:7]

        # Score negative pairs (no marginals needed).
        neg_scores = self.score_pairs(
            hidden_states, node_mask, neg_src, neg_tgt,
            arbor_overlap=arbor_overlap_neg)

        # Connectivity BCE.
        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([
            torch.ones_like(pos_scores),
            torch.zeros_like(neg_scores),
        ])
        if pos_weights is not None:
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none")
            conn_loss = (per_sample * weights).mean()
        else:
            conn_loss = F.binary_cross_entropy_with_logits(scores, labels)

        syn_loss = self.synapse_node_loss_from_marginals(
            hidden_states,
            node_mask,
            pos_src,
            pos_tgt,
            pre_marg,
            post_marg,
            src_sel_idx,
            tgt_sel_idx,
            src_sel_mask,
            tgt_sel_mask,
            syn_pair_mask=syn_pair_mask,
            pre_labels=pre_labels,
            post_labels=post_labels,
        )

        return conn_loss, syn_loss

    def _synapse_node_loss_core(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        labeled_src: torch.Tensor,
        labeled_tgt: torch.Tensor,
        pre_marg: torch.Tensor,
        post_marg: torch.Tensor,
        sel_src_idx: Optional[torch.Tensor],
        sel_tgt_idx: Optional[torch.Tensor],
        sel_src_mask: Optional[torch.Tensor],
        sel_tgt_mask: Optional[torch.Tensor],
        pre_labels: torch.Tensor,
        post_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute syn-node loss from already-filtered marginals/labels.

        Inputs already restricted to labeled positives. ``sel_*_idx`` may be
        ``None`` (full-token path) or in scorer-selection order.
        """
        pos_pre_labels, pos_pre_mask = self._gather_label_tokens(
            pre_labels, sel_src_idx, sel_src_mask)
        pos_post_labels, pos_post_mask = self._gather_label_tokens(
            post_labels, sel_tgt_idx, sel_tgt_mask)

        k_score = pre_marg.shape[1]
        k_label = pos_pre_labels.shape[1]
        k_min = min(k_score, k_label)
        pos_pre_marg = pre_marg[:, :k_min]
        pos_post_marg = post_marg[:, :k_min]
        pos_pre_labels = pos_pre_labels[:, :k_min]
        pos_post_labels = pos_post_labels[:, :k_min]
        if pos_pre_mask is not None:
            pos_pre_mask = pos_pre_mask[:, :k_min].to(hidden_states.device)
        else:
            pos_pre_mask = node_mask[labeled_src][:, :k_min]
        if pos_post_mask is not None:
            pos_post_mask = pos_post_mask[:, :k_min].to(hidden_states.device)
        else:
            pos_post_mask = node_mask[labeled_tgt][:, :k_min]

        loss_type = getattr(self.cfg, "synapse_node_loss_type", "bce")
        if loss_type == "soft_distribution":
            pos_pre_positions, pos_pre_mask = self._gather_selected_positions(
                labeled_src,
                sel_src_idx[:, :k_min] if sel_src_idx is not None else None,
                pos_pre_mask,
                hidden_states.device,
                pos_pre_marg.dtype,
            )
            pos_post_positions, pos_post_mask = self._gather_selected_positions(
                labeled_tgt,
                sel_tgt_idx[:, :k_min] if sel_tgt_idx is not None else None,
                pos_post_mask,
                hidden_states.device,
                pos_post_marg.dtype,
            )
            pre_targets, pre_has_target = self._build_soft_synapse_targets(
                pos_pre_labels, pos_pre_mask, pos_pre_positions, side="pre")
            post_targets, post_has_target = self._build_soft_synapse_targets(
                pos_post_labels, pos_post_mask, pos_post_positions, side="post")
            numer, denom = _synapse_distribution_loss_components(
                pos_pre_marg, pos_post_marg,
                pre_targets, post_targets,
                pos_pre_mask, pos_post_mask,
                pre_has_target, post_has_target,
                pre_side_weight=getattr(self.cfg, "synapse_node_pre_loss_weight", 1.0),
                post_side_weight=getattr(self.cfg, "synapse_node_post_loss_weight", 1.0),
            )
        else:
            pos_pre_mask = pos_pre_mask & (pos_pre_labels > 0)
            pos_post_mask = pos_post_mask & (pos_post_labels > 0)
            numer, denom = _synapse_node_loss_components(
                pos_pre_marg, pos_post_marg,
                pos_pre_labels, pos_post_labels,
                pos_pre_mask, pos_post_mask,
                pre_side_weight=getattr(self.cfg, "synapse_node_pre_loss_weight", 1.0),
                post_side_weight=getattr(self.cfg, "synapse_node_post_loss_weight", 1.0),
            )
        return numer / denom.clamp(min=1)

    def synapse_node_loss_from_marginals(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        pre_marg: torch.Tensor,
        post_marg: torch.Tensor,
        src_sel_idx: Optional[torch.Tensor],
        tgt_sel_idx: Optional[torch.Tensor],
        src_sel_mask: Optional[torch.Tensor],
        tgt_sel_mask: Optional[torch.Tensor],
        syn_pair_mask: Optional[torch.Tensor] = None,
        pre_labels: Optional[torch.Tensor] = None,
        post_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute synapse-node loss from cross-attn marginals over all positives."""
        if (syn_pair_mask is None or not syn_pair_mask.any()
                or pre_labels is None or post_labels is None):
            return hidden_states.new_tensor(0.0)

        return self._synapse_node_loss_core(
            hidden_states,
            node_mask,
            pos_src[syn_pair_mask],
            pos_tgt[syn_pair_mask],
            pre_marg[syn_pair_mask],
            post_marg[syn_pair_mask],
            src_sel_idx[syn_pair_mask] if src_sel_idx is not None else None,
            tgt_sel_idx[syn_pair_mask] if tgt_sel_idx is not None else None,
            src_sel_mask[syn_pair_mask] if src_sel_mask is not None else None,
            tgt_sel_mask[syn_pair_mask] if tgt_sel_mask is not None else None,
            pre_labels,
            post_labels,
        )


    def score_pairs(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
        arbor_overlap: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score connectivity for given pairs via cross-attention + matching.

        Processes pairs in chunks to limit peak memory.

        Args:
            hidden_states: (M, K, D) all neurons' hidden states.
            node_mask: (M, K) bool — True for valid nodes.
            src_idx: (P,) source neuron indices.
            tgt_idx: (P,) target neuron indices.

        Returns:
            scores: (P,) logit scores.
        """
        P = len(src_idx)
        cs = self.chunk_size
        if cs > 0 and P > cs:
            all_scores = []
            for start in range(0, P, cs):
                end = min(start + cs, P)
                chunk_scores = self._score_chunk(
                    hidden_states, node_mask,
                    src_idx[start:end], tgt_idx[start:end],
                )
                all_scores.append(chunk_scores)
            scores = torch.cat(all_scores)
        else:
            scores = self._score_chunk(
                hidden_states, node_mask, src_idx, tgt_idx)
        return self._fuse_arbor_overlap(scores, arbor_overlap)

    def conn_loss(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: torch.Tensor = None,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """BCE contrastive loss with cross-attention scoring.

        Args:
            hidden_states: (S, K, D)
            node_mask: (S, K) bool.
            pos_src, pos_tgt: (P,) local indices.
            neg_src, neg_tgt: (N,) local indices.
            pos_weights: (P,) optional per-positive weights.

        Returns:
            Scalar BCE loss.
        """
        pos_scores = self.score_pairs(
            hidden_states, node_mask, pos_src, pos_tgt,
            arbor_overlap=arbor_overlap_pos)
        neg_scores = self.score_pairs(
            hidden_states, node_mask, neg_src, neg_tgt,
            arbor_overlap=arbor_overlap_neg)

        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([
            torch.ones_like(pos_scores),
            torch.zeros_like(neg_scores),
        ])

        if pos_weights is not None:
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none")
            return (per_sample * weights).mean()

        return F.binary_cross_entropy_with_logits(scores, labels)

    def evaluate(
        self,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute AUROC, AP, and loss."""
        with torch.no_grad():
            pos_scores = self.score_pairs(
                hidden_states, node_mask, pos_src, pos_tgt,
                arbor_overlap=arbor_overlap_pos)
            neg_scores = self.score_pairs(
                hidden_states, node_mask, neg_src, neg_tgt,
                arbor_overlap=arbor_overlap_neg)
        return _compute_eval_metrics(pos_scores, neg_scores)


def apply_arbor_penalty(
    score: torch.Tensor,
    arbor: torch.Tensor,
    mode: str = "log_barrier",
    beta: float = 1.0,
    tau: float = 1e-4,
    temp: float = 1e-4,
    eps: float = 1e-8,
) -> torch.Tensor:
    """One-sided arbor-overlap feasibility penalty.

    Returns ``score + penalty(arbor)`` where the penalty is zero above
    ``tau`` and steeply negative below it. Used by both HybridCrossScorer
    (Connectoformer) and MLP baselines so the same prior can be applied
    in either architecture.

    Modes:
      - ``"log_barrier"``: ``β · min(0, log(max(arbor, ε) / τ))``
      - ``"softplus_penalty"``: ``-β · softplus((τ - arbor) / temp)``
      - anything else (incl. ``"mlp"`` or ``"off"``): no-op
    """
    if mode not in ("log_barrier", "softplus_penalty"):
        return score
    arbor_f32 = arbor.float()
    if mode == "softplus_penalty":
        temp_safe = max(temp, eps)
        penalty = beta * F.softplus((tau - arbor_f32) / temp_safe)
        return score - penalty.to(dtype=score.dtype)
    # log_barrier
    tau_safe = max(tau, eps)
    safe_arbor = arbor_f32.clamp_min(eps)
    log_ratio = torch.log(safe_arbor / tau_safe)
    penalty = beta * torch.minimum(log_ratio, torch.zeros_like(log_ratio))
    return score + penalty.to(dtype=score.dtype)


class LearnedArborFusion(nn.Module):
    """Learn a residual correction from morphology logits and arbor overlap.

    The arbor scalar is fixed and detached. ``log1p(arbor / scale)`` makes the
    very small overlap fractions numerically usable without imposing the
    one-sided feasibility behavior of the analytical prior. Zero-initializing
    the residual output makes the module exactly reproduce the morphology-only
    score at initialization.
    """

    def __init__(
        self,
        n_morph_scores: int,
        hidden_dim: int = 16,
        arbor_scale: float = 1e-4,
    ):
        super().__init__()
        if n_morph_scores <= 0:
            raise ValueError("n_morph_scores must be > 0")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be > 0")
        if arbor_scale <= 0:
            raise ValueError("arbor_scale must be > 0")
        self.n_morph_scores = int(n_morph_scores)
        self.arbor_scale = float(arbor_scale)
        self.residual_mlp = nn.Sequential(
            nn.Linear(self.n_morph_scores + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(
        self,
        base_score: torch.Tensor,
        morph_scores: torch.Tensor,
        arbor_overlap: torch.Tensor,
    ) -> torch.Tensor:
        if morph_scores.ndim == 1:
            morph_scores = morph_scores.unsqueeze(-1)
        if morph_scores.shape[-1] != self.n_morph_scores:
            raise ValueError(
                f"Expected {self.n_morph_scores} morphology scores, "
                f"got shape {tuple(morph_scores.shape)}"
            )
        arbor = arbor_overlap.detach().to(
            device=base_score.device, dtype=torch.float32)
        arbor_feature = torch.log1p(
            arbor.clamp_min(0.0) / self.arbor_scale)
        features = torch.cat(
            [morph_scores.float(), arbor_feature.unsqueeze(-1)], dim=-1)
        residual = self.residual_mlp(features).squeeze(-1)
        return base_score + residual.to(dtype=base_score.dtype)


class HybridCrossScorer(nn.Module):
    """Combine pooled ConnectivityScorer + CrossAttentionScorer with learned mixing.

    Default: ``score = alpha * pooled + (1 - alpha) * cross``, with
    ``alpha = sigmoid(alpha_logit)``.

    With ``concat_arbor_overlap=True`` and an arbor-overlap lookup
    callable attached via ``set_arbor_lookup(...)``, the simple alpha
    blend can either be replaced by a small MLP:

        score = MLP([pooled, cross, arbor_overlap(src, tgt)])

    or by a one-sided low-overlap penalty applied to the morphology
    score. Arbor overlap is fixed (precomputed CSR), no gradient flows
    through it. ``alpha_logit`` is preserved as a fallback and remains
    the morph-score mixer for penalty modes.
    """

    def __init__(self, conn_scorer: ConnectivityScorer,
                 cross_scorer: CrossAttentionScorer,
                 concat_arbor_overlap: bool = False,
                 fusion_hidden_dim: int = 16,
                 arbor_fusion_mode: str = "mlp",
                 arbor_penalty_beta: float = 1.0,
                 arbor_penalty_tau: float = 1e-4,
                 arbor_penalty_temp: float = 1e-4,
                 arbor_penalty_eps: float = 1e-8):
        super().__init__()
        self.conn_scorer = conn_scorer
        self.cross_scorer = cross_scorer
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5
        self.concat_arbor_overlap = concat_arbor_overlap
        self.arbor_fusion_mode = str(arbor_fusion_mode or "mlp")
        self.arbor_penalty_beta = float(arbor_penalty_beta)
        self.arbor_penalty_tau = float(arbor_penalty_tau)
        self.arbor_penalty_temp = float(arbor_penalty_temp)
        self.arbor_penalty_eps = float(arbor_penalty_eps)
        valid_modes = {"mlp", "softplus_penalty", "log_barrier"}
        if self.arbor_fusion_mode not in valid_modes:
            raise ValueError(
                f"Unknown arbor_fusion_mode={self.arbor_fusion_mode!r}; "
                f"expected one of {sorted(valid_modes)}")
        if concat_arbor_overlap and self.arbor_fusion_mode == "mlp":
            self.fusion_mlp = LearnedArborFusion(
                n_morph_scores=2,
                hidden_dim=fusion_hidden_dim,
                arbor_scale=arbor_penalty_tau,
            )
        # Set by trainer via set_arbor_lookup(...).
        self._arbor_lookup_fn = None

    def set_arbor_lookup(self, lookup_fn):
        """Attach a callable ``(src, tgt) -> torch.Tensor`` for arbor
        overlap. Called once at trainer init when concat_arbor_overlap
        is set. Result must align with the device/dtype of incoming
        scores; we cast inside ``_fuse``."""
        self._arbor_lookup_fn = lookup_fn

    def _morph_score(self, pooled: torch.Tensor,
                     cross: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * pooled + (1 - alpha) * cross

    def _apply_arbor_penalty(
        self,
        morph_score: torch.Tensor,
        arbor: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a one-sided low-overlap penalty to morph_score."""
        return apply_arbor_penalty(
            morph_score,
            arbor,
            mode=self.arbor_fusion_mode,
            beta=self.arbor_penalty_beta,
            tau=self.arbor_penalty_tau,
            temp=self.arbor_penalty_temp,
            eps=self.arbor_penalty_eps,
        )

    def _fuse(self, pooled, cross, src=None, tgt=None,
              arbor_overlap=None):
        """Combine pooled + cross scores into the final logit.

        When ``concat_arbor_overlap`` is enabled, uses the configured
        arbor mode. Resolution order for arbor:

        1. ``arbor_overlap`` kwarg if provided (preferred path —
           caller has the right index-space context).
        2. ``self._arbor_lookup_fn(src, tgt)`` if set AND src/tgt
           given (legacy convenience path; assumes GLOBAL indices).

        Otherwise (mode off, or mode on but no arbor source available),
        fall back to alpha blending. With concat_arbor_overlap=True
        and no arbor source, prints a one-time warning so silent
        misconfiguration is detectable.
        """
        if self.concat_arbor_overlap:
            arbor = arbor_overlap
            if arbor is None and self._arbor_lookup_fn is not None and src is not None and tgt is not None:
                arbor = self._arbor_lookup_fn(src, tgt)
            if arbor is not None:
                arbor = arbor.to(dtype=pooled.dtype, device=pooled.device)
                arbor = arbor.detach()
                if self.arbor_fusion_mode == "mlp":
                    morph_score = self._morph_score(pooled, cross)
                    return self.fusion_mlp(
                        morph_score,
                        torch.stack([pooled, cross], dim=-1),
                        arbor,
                    )
                return self._apply_arbor_penalty(
                    self._morph_score(pooled, cross), arbor)
            # Defensive: warn once if arbor mode is on but no source
            # of arbor scores was provided.
            if not getattr(self, "_warned_no_arbor", False):
                import warnings
                warnings.warn(
                    "HybridCrossScorer: concat_arbor_overlap=True but "
                    "no arbor_overlap tensor was passed and no global "
                    "_arbor_lookup_fn is attached. Falling back to "
                    "alpha blend; arbor signal is NOT being used.")
                self._warned_no_arbor = True
        return self._morph_score(pooled, cross)

    def loss(
        self,
        embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: torch.Tensor = None,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Combined BCE loss from both scorers.

        Args:
            embeddings: (S, E) pooled embeddings.
            hidden_states: (S, K, d_model) per-node hidden states.
            node_mask: (S, K) bool.
            pos_src, pos_tgt: (P,) **subset-local** indices into embeddings/hidden_states.
            neg_src, neg_tgt: (N,) subset-local indices.
            pos_weights: (P,) optional per-positive weights.
            arbor_overlap_pos / arbor_overlap_neg: (P,)/(N,) optional
                pre-computed arbor-overlap scores. The CALLER is
                responsible for looking these up using GLOBAL neuron
                indices (subset-local indices passed here would index
                into the wrong rows of the arbor CSR). When
                concat_arbor_overlap=True, these tensors are how the
                scorer receives the arbor signal.

        Returns:
            Scalar BCE loss.
        """
        # Pooled scores.
        src_emb, tgt_emb = self.conn_scorer(embeddings)
        pos_pooled = self.conn_scorer.score(src_emb[pos_src], tgt_emb[pos_tgt])
        neg_pooled = self.conn_scorer.score(src_emb[neg_src], tgt_emb[neg_tgt])

        # Cross-attention scores.
        pos_cross = self.cross_scorer.score_pairs(
            hidden_states, node_mask, pos_src, pos_tgt)
        neg_cross = self.cross_scorer.score_pairs(
            hidden_states, node_mask, neg_src, neg_tgt)

        # Mix (alpha blend or arbor-aware fusion). Pass pre-computed
        # arbor when caller supplied it; src/tgt fall through only as
        # a legacy convenience path that requires global indices.
        pos_scores = self._fuse(pos_pooled, pos_cross, pos_src, pos_tgt,
                                arbor_overlap=arbor_overlap_pos)
        neg_scores = self._fuse(neg_pooled, neg_cross, neg_src, neg_tgt,
                                arbor_overlap=arbor_overlap_neg)

        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([
            torch.ones_like(pos_scores),
            torch.zeros_like(neg_scores),
        ])

        if pos_weights is not None:
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none")
            return (per_sample * weights).mean()

        return F.binary_cross_entropy_with_logits(scores, labels)

    def evaluate(
        self,
        embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute AUROC with combined scores.

        Args:
            embeddings: (M, E) pooled.
            hidden_states: (M, K, D) per-node.
            node_mask: (M, K) bool.
            arbor_overlap_pos / arbor_overlap_neg: optional pre-computed
                arbor scores. See loss() docstring for index-space
                requirements.

        Returns:
            dict with 'auroc', 'ap', 'loss', 'alpha'.
        """
        with torch.no_grad():
            param_device = self.alpha_logit.device
            param_dtype = next(self.conn_scorer.parameters()).dtype

            def _pooled_scores(src_idx: torch.Tensor, tgt_idx: torch.Tensor) -> torch.Tensor:
                if len(src_idx) == 0:
                    return torch.empty(0, device=param_device)
                pair_chunk = max(1, int(getattr(self.cross_scorer, "chunk_size", 64)))
                scores = []
                for start in range(0, len(src_idx), pair_chunk):
                    end = min(start + pair_chunk, len(src_idx))
                    s = src_idx[start:end]
                    t = tgt_idx[start:end]
                    unique = torch.unique(torch.cat([s, t], dim=0))
                    local_map = torch.full(
                        (embeddings.shape[0],), -1, dtype=torch.long, device=s.device,
                    )
                    local_map[unique] = torch.arange(len(unique), device=s.device)
                    emb_chunk = embeddings[unique.cpu()].to(
                        param_device, dtype=param_dtype, non_blocking=True,
                    )
                    src_emb, tgt_emb = self.conn_scorer(emb_chunk)
                    scores.append(self.conn_scorer.score(
                        src_emb[local_map[s]], tgt_emb[local_map[t]],
                    ))
                return torch.cat(scores, dim=0)

            pos_pooled = _pooled_scores(pos_src, pos_tgt)
            neg_pooled = _pooled_scores(neg_src, neg_tgt)

            pos_cross = self.cross_scorer.score_pairs(
                hidden_states, node_mask, pos_src, pos_tgt)
            neg_cross = self.cross_scorer.score_pairs(
                hidden_states, node_mask, neg_src, neg_tgt)

            pos_scores = self._fuse(
                pos_pooled, pos_cross, pos_src, pos_tgt,
                arbor_overlap=arbor_overlap_pos)
            neg_scores = self._fuse(
                neg_pooled, neg_cross, neg_src, neg_tgt,
                arbor_overlap=arbor_overlap_neg)
            alpha = torch.sigmoid(self.alpha_logit)

        result = _compute_eval_metrics(pos_scores, neg_scores)
        result["alpha"] = alpha.item()
        return result

    def loss_with_cross_synapse(
        self,
        embeddings: torch.Tensor,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        pos_src: torch.Tensor,
        pos_tgt: torch.Tensor,
        neg_src: torch.Tensor,
        neg_tgt: torch.Tensor,
        pos_weights: Optional[torch.Tensor] = None,
        syn_pair_mask: Optional[torch.Tensor] = None,
        pre_labels: Optional[torch.Tensor] = None,
        post_labels: Optional[torch.Tensor] = None,
        arbor_overlap_pos: Optional[torch.Tensor] = None,
        arbor_overlap_neg: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Hybrid connectivity BCE plus branch-local synapse-node supervision.

        ``arbor_overlap_pos`` / ``arbor_overlap_neg``: see ``loss()`` —
        pre-computed by the caller using GLOBAL neuron indices.
        """
        src_emb, tgt_emb = self.conn_scorer(embeddings)
        pos_pooled = self.conn_scorer.score(src_emb[pos_src], tgt_emb[pos_tgt])
        neg_pooled = self.conn_scorer.score(src_emb[neg_src], tgt_emb[neg_tgt])

        result = self.cross_scorer.score_pairs_with_marginals(
            hidden_states, node_mask, pos_src, pos_tgt, return_selection=True)
        pos_cross, pre_marg, post_marg = result[:3]
        src_sel_idx, tgt_sel_idx, src_sel_mask, tgt_sel_mask = result[3:7]
        neg_cross = self.cross_scorer.score_pairs(
            hidden_states, node_mask, neg_src, neg_tgt)

        pos_scores = self._fuse(pos_pooled, pos_cross, pos_src, pos_tgt,
                                arbor_overlap=arbor_overlap_pos)
        neg_scores = self._fuse(neg_pooled, neg_cross, neg_src, neg_tgt,
                                arbor_overlap=arbor_overlap_neg)

        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([
            torch.ones_like(pos_scores),
            torch.zeros_like(neg_scores),
        ])

        if pos_weights is not None:
            weights = torch.cat([pos_weights, torch.ones_like(neg_scores)])
            per_sample = F.binary_cross_entropy_with_logits(
                scores, labels, reduction="none")
            conn_loss = (per_sample * weights).mean()
        else:
            conn_loss = F.binary_cross_entropy_with_logits(scores, labels)

        syn_loss = self.cross_scorer.synapse_node_loss_from_marginals(
            hidden_states,
            node_mask,
            pos_src,
            pos_tgt,
            pre_marg,
            post_marg,
            src_sel_idx,
            tgt_sel_idx,
            src_sel_mask,
            tgt_sel_mask,
            syn_pair_mask=syn_pair_mask,
            pre_labels=pre_labels,
            post_labels=post_labels,
        )
        return conn_loss, syn_loss


class MorphologyTransformer(nn.Module):
    """Encode neuron SWC skeletons into fixed-size embeddings.

    Growth-ordered causal Transformer with global conditioning,
    connectivity scorer, and auxiliary prediction heads.
    """

    def _build_pooled_connectivity_scorer(
        self,
        cfg: MorphoEncoderConfig,
    ) -> nn.Module:
        """Build the pooled neuron-level scorer used alone or in hybrids."""
        if cfg.learned_summary_slots > 0:
            return SummarySlotConnectivityScorer(
                cfg.d_model, cfg.embedding_dim,
                cfg.scorer_hidden_dim, dropout=cfg.dropout,
            )
        return ConnectivityScorer(
            cfg.embedding_dim, cfg.scorer_hidden_dim, dropout=cfg.dropout,
        )

    def _build_hybrid_cross_scorer(
        self,
        cfg: MorphoEncoderConfig,
    ) -> HybridCrossScorer:
        """Build pooled + cross-attention fusion after both branches exist."""
        return HybridCrossScorer(
            self.conn_scorer, self.cross_scorer,
            concat_arbor_overlap=getattr(cfg, "concat_arbor_overlap", False),
            fusion_hidden_dim=getattr(
                cfg, "concat_arbor_overlap_hidden_dim", 16),
            arbor_fusion_mode=getattr(cfg, "arbor_fusion_mode", "mlp"),
            arbor_penalty_beta=getattr(cfg, "arbor_penalty_beta", 1.0),
            arbor_penalty_tau=getattr(cfg, "arbor_penalty_tau", 1e-4),
            arbor_penalty_temp=getattr(cfg, "arbor_penalty_temp", 1e-4),
            arbor_penalty_eps=getattr(cfg, "arbor_penalty_eps", 1e-8),
        )

    def _init_connectivity_scorers(
        self,
        cfg: MorphoEncoderConfig,
    ) -> None:
        """Initialize exactly one configured connectivity scoring family."""
        self.cross_scorer = None
        self.hybrid_cross = None
        self.conn_scorer = None

        if cfg.cross_attention_scorer:
            self.cross_scorer = CrossAttentionScorer(cfg)
            if cfg.hybrid_cross_scorer:
                self.conn_scorer = self._build_pooled_connectivity_scorer(cfg)
                self.hybrid_cross = self._build_hybrid_cross_scorer(cfg)
            return

        self.conn_scorer = self._build_pooled_connectivity_scorer(cfg)

    def __init__(self, cfg: MorphoEncoderConfig):
        super().__init__()
        self.cfg = cfg

        # Node embedding: node_feat_dim (or branch_feat_dim) → d_model.
        if cfg.use_branch_tokens:
            input_dim = cfg.branch_feat_dim
        else:
            input_dim = cfg.node_feat_dim
        self.node_embed = NodeEmbedding(input_dim, cfg.d_model)

        # Positional encoding.
        if cfg.use_branch_tokens:
            if cfg.use_tree_pe:
                self.tree_pos_enc = TreePathPositionalEncoding(
                    cfg.d_model, max_depth=cfg.tree_pe_max_depth,
                    max_children=cfg.tree_pe_max_children,
                )
            else:
                self.tree_pos_enc = None
            self.pos_enc = None
        else:
            k_seq = cfg.k_nodes
            self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=k_seq + 1)
            self.tree_pos_enc = None

        # Global conditioning (only create modules for enabled components).
        if cfg.include_neuroblast_id:
            self.hemi_embed = nn.Embedding(cfg.n_neuroblasts, cfg.hemi_embed_dim)
        if cfg.include_flow:
            self.flow_embed = nn.Embedding(cfg.n_flow_classes, cfg.flow_embed_dim)
        if cfg.conditioning_dim > 0:
            self.conditioning_proj = ConditioningProjector(cfg.conditioning_dim, cfg.d_model)
        self.learned_summary_pool = (
            LearnedSummaryPooling(cfg.d_model, cfg.learned_summary_slots)
            if cfg.learned_summary_slots > 0 else None
        )
        # Transformer blocks.
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(cfg.d_model, cfg.n_heads, cfg.ffn_dim, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])

        # Final layer norm.
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Pooling → embedding.
        if cfg.embedding_dim == 2 * cfg.d_model:
            self.pool_proj = nn.Identity()
        else:
            self.pool_proj = nn.Linear(2 * cfg.d_model, cfg.embedding_dim)

        # Connectivity scorer.
        self._init_connectivity_scorers(cfg)

        # torch.compile on CUDA.
        self._compiled = False
        self._using_compiled_blocks = False
        self._eager_blocks = None
        self._compiled_blocks = None

    def maybe_compile(self, device: torch.device):
        """Apply torch.compile to individual transformer blocks if on CUDA.

        Compiles each CausalTransformerBlock rather than the entire encode()
        method. This preserves gradient checkpointing memory savings — compile
        on encode() traces through checkpoint() and inlines recomputation,
        materializing all layers' intermediates simultaneously.
        """
        if self._compiled or not self.cfg.use_compile or device.type != "cuda":
            return
        self._eager_blocks = list(self.blocks)
        compiled_blocks = []
        for block in self._eager_blocks:
            compiled_blocks.append(torch.compile(block, mode="default"))
        self.blocks = nn.ModuleList(compiled_blocks)
        self._compiled_blocks = list(self.blocks)
        self._using_compiled_blocks = True
        self._compiled = True

    def use_eager_blocks(self) -> None:
        """Switch back to the original eager transformer blocks."""
        if not self._compiled or not self._using_compiled_blocks:
            return
        self.blocks = nn.ModuleList(self._eager_blocks)
        self._using_compiled_blocks = False

    def use_compiled_blocks(self) -> None:
        """Re-enable compiled transformer blocks after a temporary eager pass."""
        if not self._compiled or self._using_compiled_blocks:
            return
        self.blocks = nn.ModuleList(self._compiled_blocks)
        self._using_compiled_blocks = True

    @contextmanager
    def eager_blocks_for_eval(self):
        """Temporarily disable compiled blocks for eval-only long-sequence passes."""
        if not self._compiled:
            yield
            return
        self.use_eager_blocks()
        try:
            yield
        finally:
            self.use_compiled_blocks()

    def _build_conditioning(self, batch: dict) -> torch.Tensor:
        """Build global conditioning vector from enabled components.

        Args:
            batch: dict with neuroblast_id, nt_probs, soma_position, cable_length.

        Returns:
            (B, conditioning_dim) tensor, or None if conditioning_dim == 0.
        """
        if self.cfg.conditioning_dim == 0:
            return None

        parts = []
        if self.cfg.include_neuroblast_id:
            parts.append(self.hemi_embed(batch["neuroblast_id"]))
        if self.cfg.include_nt_probs:
            parts.append(batch["nt_probs"])
        if self.cfg.include_soma_position:
            parts.append(batch["soma_position"])
        if self.cfg.include_cable_length:
            parts.append(torch.log1p(batch["cable_length"]).unsqueeze(-1))
        if self.cfg.include_flow:
            parts.append(self.flow_embed(batch["flow_id"]))
        if self.cfg.include_connectivity_tags:
            parts.append(batch["connectivity_tags"])
        if self.cfg.include_morpho_summary and "morpho_summary" in batch:
            parts.append(batch["morpho_summary"])

        return torch.cat(parts, dim=-1)

    def _encode_hidden_states(self, batch: dict) -> tuple:
        """Encode batch to per-token hidden states."""
        node_feats = batch["node_features"]  # (B, K, feat_dim)
        node_mask = batch["node_mask"]       # (B, K)
        B, K, _ = node_feats.shape

        # Node embedding + positional encoding.
        h = self.node_embed(node_feats)  # (B, K, d_model)
        if self.tree_pos_enc is not None and "path_depths" in batch:
            h = self.tree_pos_enc(h, batch["path_depths"][:, :K],
                                  batch["path_child_indices"][:, :K])
        elif self.pos_enc is not None:
            h = self.pos_enc(h)

        # Global conditioning (broadcast to all positions).
        cond = self._build_conditioning(batch)
        if cond is not None:
            cond_proj = self.conditioning_proj(cond)       # (B, d_model)
            h = h + cond_proj.unsqueeze(1)                 # (B, K, d_model)

        # Attention mask: simple causal or bidirectional.
        attn_mask = None
        # SDPA built-in causal: O(L) memory via Flash Attention.
        is_causal = bool(self.cfg.use_causal_mask)

        # Key padding mask: True for invalid positions (bool).
        # When using causal mask (is_causal=True), padding is always right-side
        # so causal masking already prevents valid tokens from attending to padding.
        # Skipping key_padding in this case lets SDPA dispatch to Flash Attention
        # (O(L) memory) instead of the efficient attention kernel (higher workspace).
        if is_causal and K > 1:
            has_internal_padding = ((~node_mask[:, :-1]) & node_mask[:, 1:]).any()
            if bool(has_internal_padding.detach().cpu().item()):
                raise ValueError(
                    "Causal attention assumes node_mask is right-padded only; "
                    "found valid tokens after padding."
                )
        if is_causal:
            key_padding = None
        else:
            key_padding = ~node_mask  # (B, K)
            # Ensure at least position 0 is unmasked to prevent NaN in attention
            # softmax when a neuron has no valid SWC data (all positions masked).
            key_padding = key_padding.clone()
            key_padding[:, 0] = False

        # Transformer blocks.
        for block in self.blocks:
            if self.training and self.cfg.gradient_checkpointing:
                h = torch.utils.checkpoint.checkpoint(
                    block, h, attn_mask, key_padding, is_causal,
                    use_reentrant=False,
                )
            else:
                h = block(h, attn_mask=attn_mask, key_padding_mask=key_padding,
                          is_causal=is_causal)

        h = self.final_norm(h)  # (B, K, d_model)

        return h, node_mask

    def _pool_hidden_states(self, h: torch.Tensor, node_mask: torch.Tensor) -> tuple:
        """Pool token states into shared neuron-level summaries."""
        b = h.shape[0]
        valid_counts = node_mask.sum(dim=1).clamp(min=1)
        last_idx = (valid_counts - 1).long()
        last_token = h[torch.arange(b, device=h.device), last_idx]

        mask_float = node_mask.float().unsqueeze(-1)
        mean_pool = (h * mask_float).sum(dim=1) / valid_counts.unsqueeze(-1)

        pooled = torch.cat([last_token, mean_pool], dim=-1)
        summary_slots = None
        if self.learned_summary_pool is not None:
            summary_slots = self.learned_summary_pool(h, node_mask)
        return pooled, summary_slots

    def encode_hidden_with_conn_repr(self, batch: dict) -> tuple:
        """Encode a batch to hidden states, node masks, and connectivity repr.

        This skips decoder heads while preserving the exact pooled connectivity
        representation used by the scorer path.
        """
        h, node_mask = self._encode_hidden_states(batch)
        pooled, summary_slots = self._pool_hidden_states(h, node_mask)
        embeddings = self.pool_proj(pooled)
        conn_repr = summary_slots if summary_slots is not None else embeddings
        return h, node_mask, conn_repr

    def encode_hidden(self, batch: dict) -> tuple:
        """Encode a batch only to hidden states and node masks.

        This skips pooling and the connectivity projection.
        """
        return self._encode_hidden_states(batch)

    def encode(self, batch: dict) -> tuple:
        """Encode a batch of neurons into embeddings.

        Args:
            batch: dict from MorphologyDataset.__getitem__ (batched).

        Returns:
            embeddings: (B, embedding_dim)
            hidden_states: (B, K, d_model) — per-position hidden states.
        """
        h, node_mask = self._encode_hidden_states(batch)

        pooled, summary_slots = self._pool_hidden_states(h, node_mask)
        embeddings = self.pool_proj(pooled)  # (B, embedding_dim)

        self._last_conn_repr = (
            summary_slots if summary_slots is not None else embeddings
        )
        return embeddings, h

    def forward(self, batch: dict) -> dict:
        """Full forward pass with all losses.

        Args:
            batch: dict from MorphologyDataset.

        Returns:
            dict with embeddings, conn_repr and hidden_states.
        """
        embeddings, hidden_states = self.encode(batch)

        return {
            "embeddings": embeddings,
            "conn_repr": getattr(self, "_last_conn_repr", embeddings),
            "hidden_states": hidden_states,
            "batch": batch,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
