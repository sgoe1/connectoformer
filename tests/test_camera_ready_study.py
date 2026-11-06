"""Matrix, numerics and resume tests for the camera-ready study runner."""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.run_camera_ready_study import (
    STUDY, StudyTrainer, atomic_torch_save, configure_numerics, metric_pair,
    require_finite_gradients, run_mlp, selection_stopped, unique_draw,
    validate_checkpoint,
)


class _Target:
    def __init__(self):
        self._rng = np.random.default_rng(42)

    def sample_batch(self, n_pos, n_neg, device, split):
        def draw(n):
            src = self._rng.integers(0, 12, n)
            tgt = (src + self._rng.integers(1, 12, n)) % 12
            return torch.as_tensor(src, device=device), torch.as_tensor(tgt, device=device)
        return (*draw(n_pos), *draw(n_neg))

    def get_rng_state(self):
        return copy.deepcopy(self._rng.bit_generator.state)

    def set_rng_state(self, state):
        self._rng.bit_generator.state = copy.deepcopy(state)


# ----- Matrix --------------------------------------------------------------

def test_complete_fixed_matrix():
    sweep = STUDY.SWEEP
    assert len(sweep) == 300
    assert len({a["name"] for a in sweep}) == 300
    assert len({a["panel"] for a in sweep}) == 30
    assert [a["index"] for a in sweep] == list(range(300))
    assert len(STUDY.RECIPES) == 10
    for recipe in STUDY.RECIPES:
        rows = [a for a in sweep if a["recipe"] == recipe]
        assert [sum(a["split"] == s for a in rows)
                for s in ("random", "region", "ball")] == [20, 5, 5]
    # The first recipe's arms cover every panel once (used for --prepare-only).
    assert {a["panel"] for a in sweep[:30]} == {a["panel"] for a in sweep}


def test_protocol_settings():
    modes = {"random": "cv_4fold", "region": "spatial_inverse_bridgeval",
             "ball": "spatial_ball"}
    for arm in STUDY.SWEEP:
        cfg = arm["overrides"]
        assert cfg["conn_split_mode"] == modes[arm["split"]]
        assert cfg["val_frac"] == 0.1
        assert cfg["early_stop_patience"] == 10
        assert cfg["epochs"] == 1000
        assert cfg["hierarchical_summary_tokens"] == 16
        assert cfg["varlen_max_k"] == 2048
        assert not cfg["include_neuroblast_id"]
        assert cfg["random_seed"] in STUDY.SEEDS
        if arm["split"] == "ball":
            assert cfg["spatial_ball_n_seeds"] == 30
            assert cfg["spatial_ball_radius"] == 75_000.0
        if arm["split"] == "random":
            assert cfg["cv_fold"] in range(4)


def test_every_arm_applies_to_the_release_config():
    from connectoformer.data_loading import build_config
    from scripts.train_morpho_encoder import apply_overrides
    repo = Path(__file__).resolve().parents[1]
    for arm in STUDY.SWEEP:
        cfg, files = build_config(str(repo / STUDY.BASE_CONFIG))
        apply_overrides(cfg, dict(arm["overrides"]), files)
        assert files["USE_REAL_DATA"]


# ----- Numerics ------------------------------------------------------------

def test_determinism_is_explicit_before_cuda_work():
    with patch.dict(os.environ, {}, clear=True), \
         patch("torch.use_deterministic_algorithms") as enable:
        configure_numerics()
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        enable.assert_called_once_with(True)


def test_transformer_precision_is_explicit_and_unscaled():
    def init(trainer, *args, **kwargs):
        trainer.device = torch.device("cuda")
        trainer.use_amp = True
        trainer.optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(1))])
    with patch("scripts.run_camera_ready_study.MorphoEncoderTrainer.__init__", init), \
         patch("torch.cuda.is_bf16_supported", return_value=True), \
         patch("torch.set_autocast_dtype") as dtype:
        trainer = StudyTrainer()
    dtype.assert_called_once_with("cuda", torch.bfloat16)
    assert not trainer.scaler.is_enabled()


def test_nonfinite_gradient_never_updates_parameters():
    parameter = torch.nn.Parameter(torch.tensor([1.]))
    optimizer = torch.optim.Adam([parameter], lr=.1)
    optimizer.register_step_pre_hook(require_finite_gradients)
    parameter.grad = torch.tensor([float("inf")])
    with pytest.raises(ValueError, match="before optimizer update"):
        optimizer.step()
    assert parameter.item() == 1.
    assert len(optimizer.state) == 0
    parameter.grad = torch.tensor([1.])
    optimizer.step()
    assert parameter.item() < 1.


# ----- Selection and panels ------------------------------------------------

def test_study_never_evaluates_test_labels_during_training():
    trainer = object.__new__(StudyTrainer)
    assert np.isnan(trainer._evaluate("test")["auroc"])
    assert trainer._evaluate_synapse_node(None)["skip_study_endpoint_only"] == 1.


def test_study_oom_bypasses_generic_retry():
    trainer = object.__new__(StudyTrainer)
    with patch("scripts.run_camera_ready_study.MorphoEncoderTrainer._train_step",
               side_effect=torch.cuda.OutOfMemoryError("test")):
        with pytest.raises(RuntimeError) as raised:
            trainer._train_step(0)
    assert not isinstance(raised.value, torch.cuda.OutOfMemoryError)


def test_strict_ties_preserve_patience():
    assert selection_stopped([.7, .7, .7], 2)
    assert not selection_stopped([.7, .7, .8], 2)


def test_unique_pairs_and_support_failure():
    assert unique_draw(lambda n: [(0, 1), (0, 1), (1, 2)], 2).tolist() == [[0, 1], [1, 2]]
    with pytest.raises(ValueError):
        unique_draw(lambda n: [(0, 1)], 2)


def test_rare_valid_pairs_are_not_mistaken_for_missing_support():
    attempts = 0

    def draw(n):
        nonlocal attempts
        attempts += 1
        return [(0, 1), (1, 2)] if attempts == 101 else []
    assert unique_draw(draw, 2).tolist() == [[0, 1], [1, 2]]
    assert attempts == 101


def test_metrics_do_not_accept_nan():
    assert metric_pair(np.array([2.]), np.array([1.]))["auroc"] == 1.
    with pytest.raises(ValueError):
        metric_pair(np.array([np.nan]), np.array([1.]))


# ----- Resume --------------------------------------------------------------

@pytest.mark.parametrize("mode", ["none", "log_barrier", "mlp"])
def test_mlp_interruption_exactly_matches_uninterrupted(tmp_path, mode):
    cfg = SimpleNamespace(baseline_mode="mlp_morpho", embedding_dim=8,
                          scorer_hidden_dim=4, concat_arbor_overlap=mode != "none",
                          arbor_fusion_mode=mode, lr=.001, early_stop_patience=10,
                          epochs=2, n_pos_pairs=8, n_neg_pairs=8, conn_subset_size=12,
                          eval_every=1)
    dataset = SimpleNamespace(morpho_features=torch.arange(300).reshape(12, 25).float() / 300)
    panel = {"positive": np.array([[0, 1], [2, 3], [4, 5]]),
             "overall": np.array([[1, 5], [2, 6], [3, 7]])}

    def arbor(s, t):
        return np.where((np.asarray(s) + np.asarray(t)) % 2 == 0, 1e-3, 1e-8).astype(np.float32)

    def seed():
        torch.manual_seed(12)
        np.random.seed(12)
        random.seed(12)

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir()
    resumed.mkdir()
    with patch("torch.cuda.is_available", return_value=False):
        seed()
        run_mlp(cfg, {"dataset": dataset, "conn_target": _Target()}, {"val": panel}, arbor, full, "test")
        seed()
        with pytest.raises(InterruptedError):
            run_mlp(cfg, {"dataset": dataset, "conn_target": _Target()}, {"val": panel}, arbor,
                    resumed, "test", stop_after=1)
        seed()
        run_mlp(cfg, {"dataset": dataset, "conn_target": _Target()}, {"val": panel}, arbor, resumed, "test")
    a = validate_checkpoint(full / "latest.pt", "test")
    b = validate_checkpoint(resumed / "latest.pt", "test")
    assert a["selection"] == b["selection"]
    for key in a["model_state_dict"]:
        torch.testing.assert_close(a["model_state_dict"][key], b["model_state_dict"][key],
                                   rtol=0, atol=0)
    with pytest.raises(ValueError):
        validate_checkpoint(resumed / "latest.pt", "wrong-contract")
    a["model_state_dict"][next(iter(a["model_state_dict"]))].fill_(float("nan"))
    atomic_torch_save(a, full / "bad.pt")
    with pytest.raises(ValueError):
        validate_checkpoint(full / "bad.pt", "test")
