"""Regression tests for trainer-level pair-loss scorer dispatch.

The trainer's ``_compute_cross_pair_losses`` helper should be a pure plumbing
layer: it chooses the right scorer method, but must not change how any scorer
computes the connectivity or synapse-node losses.

Run:
    PYTHONPATH=. python tests/test_pair_loss_dispatch.py
"""

import os
import sys
from types import SimpleNamespace

import torch

# Make sure we use the local src/, not any installed version.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connectoformer.config import MorphoEncoderConfig
from connectoformer.model import (
    ConnectivityScorer,
    CrossAttentionScorer,
    HybridCrossScorer,
)
from connectoformer.trainer import (
    MorphoEncoderTrainer,
    _PairScoringBatch,
    _SynapseLabelLookup,
)


def _base_cfg(**overrides) -> MorphoEncoderConfig:
    kwargs = {
        "cross_attention_scorer": True,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "ffn_dim": 16,
        "dropout": 0.0,
        "embedding_dim": 12,
        "scorer_hidden_dim": 10,
        "cross_attn_n_layers": 1,
        "cross_attn_n_heads": 2,
        "cross_attn_ffn_dim": 16,
        "cross_attn_emb_dim": 4,
        "cross_attn_chunk_size": 3,
        "cross_attn_reduce_chunk_k": 3,
        "cross_attn_score_k": 0,
        "synapse_node_loss_type": "bce",
    }
    kwargs.update(overrides)
    return MorphoEncoderConfig(**kwargs)


def _fake_inputs():
    torch.manual_seed(17)
    hidden_states = torch.randn(6, 5, 8)
    node_mask = torch.ones(6, 5, dtype=torch.bool)
    node_mask[0, -1] = False
    node_mask[3, -2:] = False
    conn_repr = torch.randn(6, 12)

    pos_src = torch.tensor([0, 1, 2], dtype=torch.long)
    pos_tgt = torch.tensor([1, 2, 3], dtype=torch.long)
    neg_src = torch.tensor([3, 4, 5], dtype=torch.long)
    neg_tgt = torch.tensor([4, 5, 0], dtype=torch.long)
    pos_weights = torch.tensor([1.0, 1.4, 0.8])

    syn_pair_mask = torch.tensor([True, False, True])
    pre_labels = torch.zeros(2, 5)
    post_labels = torch.zeros(2, 5)
    pre_labels[0, [0, 2]] = 1.0
    post_labels[0, [1]] = 1.0
    pre_labels[1, [1]] = 1.0
    post_labels[1, [0, 3]] = 1.0

    arbor_overlap_pos = torch.tensor([0.2, 0.0, 0.5])
    arbor_overlap_neg = torch.tensor([0.0, 0.1, 0.3])

    pair_batch = _PairScoringBatch(
        pos_src=pos_src,
        pos_tgt=pos_tgt,
        neg_src=neg_src,
        neg_tgt=neg_tgt,
        pos_weights=pos_weights,
        syn_pair_mask=syn_pair_mask,
        pre_labels=pre_labels,
        post_labels=post_labels,
        arbor_overlap_pos=arbor_overlap_pos,
        arbor_overlap_neg=arbor_overlap_neg,
    )
    return hidden_states, node_mask, conn_repr, pair_batch


def _trainer_with_cross(cfg: MorphoEncoderConfig):
    torch.manual_seed(101)
    cross_scorer = CrossAttentionScorer(cfg)
    cross_scorer.eval()

    trainer = object.__new__(MorphoEncoderTrainer)
    trainer.cfg = cfg
    trainer.model = SimpleNamespace(
        cross_scorer=cross_scorer,
        hybrid_cross=None,
    )
    return trainer, cross_scorer


def _trainer_with_hybrid(cfg: MorphoEncoderConfig):
    torch.manual_seed(101)
    cross_scorer = CrossAttentionScorer(cfg)
    conn_scorer = ConnectivityScorer(
        cfg.embedding_dim, cfg.scorer_hidden_dim, cfg.dropout)
    hybrid_cross = HybridCrossScorer(
        conn_scorer,
        cross_scorer,
        concat_arbor_overlap=cfg.concat_arbor_overlap,
        fusion_hidden_dim=cfg.concat_arbor_overlap_hidden_dim,
        arbor_fusion_mode=cfg.arbor_fusion_mode,
        arbor_penalty_beta=cfg.arbor_penalty_beta,
        arbor_penalty_tau=cfg.arbor_penalty_tau,
        arbor_penalty_temp=cfg.arbor_penalty_temp,
        arbor_penalty_eps=cfg.arbor_penalty_eps,
    )
    hybrid_cross.eval()

    trainer = object.__new__(MorphoEncoderTrainer)
    trainer.cfg = cfg
    trainer.model = SimpleNamespace(
        cross_scorer=cross_scorer,
        hybrid_cross=hybrid_cross,
    )
    return trainer, hybrid_cross


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor):
    if not torch.allclose(actual, expected, atol=0.0, rtol=0.0):
        raise AssertionError(
            f"{name} mismatch: actual={actual.item()} expected={expected.item()}")


def test_cross_pair_loss_dispatch_matches_direct_scorer_calls():
    hidden_states, node_mask, _conn_repr, pair_batch = _fake_inputs()

    cases = [
        ("cross_no_syn", _base_cfg(synapse_node_weight=0.0)),
        ("cross_syn", _base_cfg(synapse_node_weight=0.02)),
        (
            "cross_syn_derived_syn",
            _base_cfg(
                synapse_node_weight=0.02,
                synapse_derived_connectivity=True,
            ),
        ),
        (
            "cross_pair_summary_syn",
            _base_cfg(
                synapse_node_weight=0.02,
                cross_attn_pair_summary_readout=True,
                cross_attn_pair_summary_hidden_dim=16,
            ),
        ),
    ]

    with torch.no_grad():
        for name, cfg in cases:
            trainer, cross_scorer = _trainer_with_cross(cfg)
            actual = trainer._compute_cross_pair_losses(
                pair_batch,
                hidden_states=hidden_states,
                node_mask=node_mask,
            )

            if cfg.synapse_node_weight > 0:
                expected_conn, expected_syn = cross_scorer.conn_loss_with_synapse(
                    hidden_states,
                    node_mask,
                    pair_batch.pos_src,
                    pair_batch.pos_tgt,
                    pair_batch.neg_src,
                    pair_batch.neg_tgt,
                    pos_weights=pair_batch.pos_weights,
                    syn_pair_mask=pair_batch.syn_pair_mask,
                    pre_labels=pair_batch.pre_labels,
                    post_labels=pair_batch.post_labels,
                )
            else:
                expected_conn = cross_scorer.conn_loss(
                    hidden_states,
                    node_mask,
                    pair_batch.pos_src,
                    pair_batch.pos_tgt,
                    pair_batch.neg_src,
                    pair_batch.neg_tgt,
                    pos_weights=pair_batch.pos_weights,
                )
                expected_syn = hidden_states.new_tensor(0.0)

            _assert_close(f"{name} conn", actual.conn_loss, expected_conn)
            _assert_close(f"{name} syn", actual.syn_node_loss, expected_syn)
            print(
                f"{name}: ok conn={actual.conn_loss.item():.6f} "
                f"syn={actual.syn_node_loss.item():.6f}")


def test_hybrid_pair_loss_dispatch_matches_direct_scorer_calls():
    hidden_states, node_mask, conn_repr, pair_batch = _fake_inputs()

    cases = [
        (
            "hybrid_no_syn",
            _base_cfg(
                hybrid_cross_scorer=True,
                synapse_node_weight=0.0,
                concat_arbor_overlap=True,
                arbor_fusion_mode="log_barrier",
            ),
        ),
        (
            "hybrid_syn",
            _base_cfg(
                hybrid_cross_scorer=True,
                synapse_node_weight=0.02,
                concat_arbor_overlap=True,
                arbor_fusion_mode="log_barrier",
            ),
        ),
    ]

    with torch.no_grad():
        for name, cfg in cases:
            trainer, hybrid_cross = _trainer_with_hybrid(cfg)
            actual = trainer._compute_cross_pair_losses(
                pair_batch,
                hidden_states=hidden_states,
                node_mask=node_mask,
                conn_repr=conn_repr,
            )

            if cfg.synapse_node_weight > 0:
                expected_conn, expected_syn = hybrid_cross.loss_with_cross_synapse(
                    conn_repr,
                    hidden_states,
                    node_mask,
                    pair_batch.pos_src,
                    pair_batch.pos_tgt,
                    pair_batch.neg_src,
                    pair_batch.neg_tgt,
                    pos_weights=pair_batch.pos_weights,
                    syn_pair_mask=pair_batch.syn_pair_mask,
                    pre_labels=pair_batch.pre_labels,
                    post_labels=pair_batch.post_labels,
                    arbor_overlap_pos=pair_batch.arbor_overlap_pos,
                    arbor_overlap_neg=pair_batch.arbor_overlap_neg,
                )
            else:
                expected_conn = hybrid_cross.loss(
                    conn_repr,
                    hidden_states,
                    node_mask,
                    pair_batch.pos_src,
                    pair_batch.pos_tgt,
                    pair_batch.neg_src,
                    pair_batch.neg_tgt,
                    pos_weights=pair_batch.pos_weights,
                    arbor_overlap_pos=pair_batch.arbor_overlap_pos,
                    arbor_overlap_neg=pair_batch.arbor_overlap_neg,
                )
                expected_syn = hidden_states.new_tensor(0.0)

            _assert_close(f"{name} conn", actual.conn_loss, expected_conn)
            _assert_close(f"{name} syn", actual.syn_node_loss, expected_syn)
            print(
                f"{name}: ok conn={actual.conn_loss.item():.6f} "
                f"syn={actual.syn_node_loss.item():.6f}")


def test_synapse_label_lookup_selects_full_and_streaming_subsets():
    pre_labels = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    post_labels = pre_labels + 100
    pair_mask = torch.tensor([True, False, True, True])
    lookup = _SynapseLabelLookup(
        pre_labels=pre_labels,
        post_labels=post_labels,
        pair_mask=pair_mask,
    )

    mask, pre, post = lookup.selected_labels(torch.device("cpu"))
    assert torch.equal(mask, pair_mask)
    assert torch.equal(pre, pre_labels[[0, 2, 3]])
    assert torch.equal(post, post_labels[[0, 2, 3]])

    stream_indices = torch.tensor([3, 1, 0])
    stream_mask, stream_pre, stream_post = lookup.slice_selected_labels(
        stream_indices, torch.device("cpu"))
    assert torch.equal(stream_mask, torch.tensor([True, False, True]))
    assert torch.equal(stream_pre, pre_labels[[3, 0]])
    assert torch.equal(stream_post, post_labels[[3, 0]])

    empty_lookup = _SynapseLabelLookup()
    assert empty_lookup.selected_labels(torch.device("cpu")) == (None, None, None)
    assert empty_lookup.slice_selected_labels(
        stream_indices, torch.device("cpu")) == (None, None, None)


if __name__ == "__main__":
    test_cross_pair_loss_dispatch_matches_direct_scorer_calls()
    test_hybrid_pair_loss_dispatch_matches_direct_scorer_calls()
    test_synapse_label_lookup_selects_full_and_streaming_subsets()
    print("test_pair_loss_dispatch: PASS")
