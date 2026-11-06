"""Focused tests for the confirmatory NeurIPS validation sweep."""

import importlib.util
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from connectoformer.baselines import BaselineMLP
from connectoformer.config import MorphoEncoderConfig
from connectoformer.model import (
    LearnedArborFusion,
    MorphologyTransformer,
)


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _clean_sweep_filters():
    names = ("MODELS", "SPLITS", "SEEDS", "FOLDS", "SMOKE")
    previous = {name: os.environ.pop(name, None) for name in names}
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is not None:
                os.environ[name] = value


def _load_sweep(filename="neurips_validation_sweep.py"):
    path = ROOT / "configs" / filename
    module_name = Path(filename).stem
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_cfg(**overrides):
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
        "cross_attention_scorer": True,
        "cross_attn_n_layers": 1,
        "cross_attn_n_heads": 2,
        "cross_attn_ffn_dim": 16,
        "cross_attn_emb_dim": 4,
        "concat_arbor_overlap": True,
        "arbor_fusion_mode": "mlp",
    }
    kwargs.update(overrides)
    return MorphoEncoderConfig(**kwargs)


def test_validation_sweep_is_complete_and_unique():
    with _clean_sweep_filters():
        sweep = _load_sweep()

    assert sweep.SWEEP_NAME == "neurips_validation_v1"
    assert len(sweep.SWEEP) == 150
    names = [arm["name"] for arm in sweep.SWEEP]
    assert len(names) == len(set(names))

    random_arms = [name for name in names if "__random__" in name]
    region_arms = [name for name in names if "__region__" in name]
    assert len(random_arms) == 120
    assert len(region_arms) == 30

    for model_name in sweep.MODELS:
        model_arms = [name for name in names if name.startswith(f"{model_name}__")]
        assert len(model_arms) == 25


def test_matched_mlp_correction_sweep_is_complete_and_uses_79d_mode():
    with _clean_sweep_filters():
        sweep = _load_sweep("neurips_validation_matched_mlp_sweep.py")

    assert sweep.SWEEP_NAME == "neurips_validation_matched_mlp_v1"
    assert len(sweep.SWEEP) == 50
    names = [arm["name"] for arm in sweep.SWEEP]
    assert len(names) == len(set(names))

    random_arms = [name for name in names if "__random__" in name]
    region_arms = [name for name in names if "__region__" in name]
    assert len(random_arms) == 40
    assert len(region_arms) == 10

    for arm in sweep.SWEEP:
        overrides = arm["overrides"]
        assert overrides["baseline_mode"] == "mlp_token_stats_morpho"
        assert overrides["hierarchical_summary_tokens"] == 16
        assert overrides["synapse_node_weight"] == 0.0
        assert overrides["synapse_ranking_weight"] == 0.0


def test_matched_mlp_and_transformer_cells_share_validation_protocol():
    with _clean_sweep_filters():
        primary = _load_sweep()
        matched = _load_sweep("neurips_validation_matched_mlp_sweep.py")

    primary_arm = next(
        arm for arm in primary.SWEEP
        if arm["name"] == "parallel_head__random__seed42__fold0"
    )
    matched_arm = next(
        arm for arm in matched.SWEEP
        if arm["name"] == "mlp_token_stats_morpho__random__seed42__fold0"
    )

    assert primary.BASE_CONFIG == matched.BASE_CONFIG
    shared_keys = {
        "conn_split_mode",
        "cv_fold",
        "random_seed",
        "directed",
        "variable_length_branches",
        "varlen_max_k",
        "hierarchical_summary_tokens",
        "epochs",
        "eval_every",
        "fast_eval_every",
        "full_eval_every",
        "eval_n_pos",
        "eval_n_neg",
    }
    assert {
        key: primary_arm["overrides"][key] for key in shared_keys
    } == {
        key: matched_arm["overrides"][key] for key in shared_keys
    }

    learned_arbor = next(
        arm for arm in matched.SWEEP
        if arm["name"] == (
            "mlp_token_stats_morpho_learned_arbor"
            "__random__seed42__fold0"
        )
    )
    for key, value in primary._LEARNED_ARBOR.items():
        assert learned_arbor["overrides"][key] == value


def test_group_disjoint_sweep_is_paired_complete_and_unique():
    with _clean_sweep_filters():
        sweep = _load_sweep("neurips_group_disjoint_sweep.py")

    assert sweep.SWEEP_NAME == "neurips_group_disjoint_v1"
    assert len(sweep.SWEEP) == 40
    names = [arm["name"] for arm in sweep.SWEEP]
    assert len(names) == len(set(names))
    assert sum("__lineage__" in name for name in names) == 20
    assert sum("__motif__" in name for name in names) == 20

    for model_name in sweep.MODELS:
        model_arms = [
            arm for arm in sweep.SWEEP
            if arm["name"].startswith(f"{model_name}__")
        ]
        assert len(model_arms) == 10
        assert {arm["overrides"]["cv_fold"] for arm in model_arms} == set(
            range(5))
        assert {
            arm["overrides"]["random_seed"] for arm in model_arms
        } == {42}
        assert {
            arm["overrides"]["group_split_seed"] for arm in model_arms
        } == {20260726}

    assert all(
        arm["overrides"]["baseline_mode"] == "mlp_token_stats_morpho"
        for arm in sweep.SWEEP
        if arm["name"].startswith("matched_mlp")
    )
    assert all(
        arm["overrides"]["hierarchical_summary_tokens"] == 16
        for arm in sweep.SWEEP
    )


def test_learned_arbor_fusion_is_identity_initialized_and_trainable():
    fusion = LearnedArborFusion(
        n_morph_scores=1, hidden_dim=4, arbor_scale=1e-4)
    morphology = torch.tensor([-1.0, 0.5, 2.0], requires_grad=True)
    arbor = torch.tensor([0.0, 1e-4, 1e-2])

    initial = fusion(morphology, morphology, arbor)
    assert torch.equal(initial, morphology)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        initial, torch.tensor([0.0, 1.0, 1.0]))
    loss.backward()
    final_weight = fusion.residual_mlp[-1].weight.grad
    assert final_weight is not None
    assert torch.count_nonzero(final_weight).item() > 0
    assert arbor.grad is None


def test_mlp_learned_arbor_path_preserves_initial_scores():
    torch.manual_seed(7)
    model = BaselineMLP(
        continuous_dim=3,
        hidden_dim=8,
        embedding_dim=6,
        scorer_hidden_dim=5,
        n_layers=1,
        dropout=0.0,
        learned_arbor_fusion=True,
        arbor_fusion_hidden_dim=4,
    )
    features = torch.randn(5, 3)
    embeddings = model.encode(features, None)
    src = torch.tensor([0, 1, 2])
    tgt = torch.tensor([2, 3, 4])
    base = model.score_pairs(embeddings, src, tgt)
    fused = model.score_pairs(
        embeddings, src, tgt,
        arbor_overlap=torch.tensor([0.0, 1e-4, 1e-2]),
    )
    assert torch.equal(base, fused)


def test_cross_only_and_parallel_models_build_one_arbor_fuser_each():
    cross_only = MorphologyTransformer(_tiny_cfg(
        hybrid_cross_scorer=False,
        cross_attn_pair_summary_readout=True,
    ))
    assert cross_only.hybrid_cross is None
    assert cross_only.cross_scorer.arbor_fusion is not None

    parallel = MorphologyTransformer(_tiny_cfg(hybrid_cross_scorer=True))
    assert parallel.hybrid_cross is not None
    assert parallel.hybrid_cross.fusion_mlp is not None
    assert parallel.cross_scorer.arbor_fusion is None
