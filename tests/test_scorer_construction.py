"""Smoke tests for config-driven scorer construction.

Run:
    PYTHONPATH=. python tests/test_scorer_construction.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from connectoformer.config import MorphoEncoderConfig
from connectoformer.model import (
    ConnectivityScorer,
    CrossAttentionScorer,
    HybridCrossScorer,
    MorphologyTransformer,
    SummarySlotConnectivityScorer,
)


def _cfg(**overrides) -> MorphoEncoderConfig:
    kwargs = {
        "k_nodes": 8,
        "node_feat_dim": 5,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "ffn_dim": 16,
        "embedding_dim": 12,
        "scorer_hidden_dim": 10,
        "dropout": 0.0,
        "cross_attn_n_layers": 1,
        "cross_attn_n_heads": 2,
        "cross_attn_ffn_dim": 16,
        "cross_attn_emb_dim": 4,
    }
    kwargs.update(overrides)
    return MorphoEncoderConfig(**kwargs)


def test_default_uses_pooled_connectivity_scorer():
    model = MorphologyTransformer(_cfg())
    assert isinstance(model.conn_scorer, ConnectivityScorer)
    assert model.cross_scorer is None
    assert model.hybrid_cross is None


def test_learned_summary_slots_use_summary_slot_pooled_scorer():
    model = MorphologyTransformer(_cfg(learned_summary_slots=2))
    assert isinstance(model.conn_scorer, SummarySlotConnectivityScorer)
    assert model.cross_scorer is None


def test_cross_attention_scorer_can_run_without_pooled_branch():
    model = MorphologyTransformer(_cfg(cross_attention_scorer=True))
    assert model.conn_scorer is None
    assert isinstance(model.cross_scorer, CrossAttentionScorer)
    assert model.hybrid_cross is None


def test_hybrid_cross_scorer_builds_pooled_and_cross_branches():
    model = MorphologyTransformer(_cfg(
        cross_attention_scorer=True,
        hybrid_cross_scorer=True,
        concat_arbor_overlap=True,
        arbor_fusion_mode="log_barrier",
    ))
    assert isinstance(model.conn_scorer, ConnectivityScorer)
    assert isinstance(model.cross_scorer, CrossAttentionScorer)
    assert isinstance(model.hybrid_cross, HybridCrossScorer)


if __name__ == "__main__":
    test_default_uses_pooled_connectivity_scorer()
    test_learned_summary_slots_use_summary_slot_pooled_scorer()
    test_cross_attention_scorer_can_run_without_pooled_branch()
    test_hybrid_cross_scorer_builds_pooled_and_cross_branches()
    print("test_scorer_construction: PASS")
