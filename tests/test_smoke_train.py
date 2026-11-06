"""No-data end-to-end smoke tests for scripts/train_morpho_encoder.py.

Trains the headline recipe (configs/smoke_config.py: synthetic data, tiny
model, CPU) in a subprocess, reloads the checkpoint through the eval
utilities, resumes from a simulated pre-release checkpoint, and runs one MLP
baseline. Nothing is logged to W&B.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_SCRIPT = os.path.join("scripts", "train_morpho_encoder.py")
_CONFIG = os.path.join("configs", "smoke_config.py")


def _train(output_dir, *extra, timeout=120):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["WANDB_MODE"] = "disabled"
    proc = subprocess.run(
        [sys.executable, _SCRIPT, "--config", _CONFIG,
         "--output_dir", str(output_dir), *extra],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"exit {proc.returncode}\nSTDOUT:\n{proc.stdout[-4000:]}\n"
        f"STDERR:\n{proc.stderr[-4000:]}")
    return proc.stdout


@pytest.fixture(scope="module")
def headline_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("smoke_headline")
    stdout = _train(out)
    return out, stdout


def test_headline_recipe_trains_and_reloads(headline_run):
    from eval.utils import load_config_from_checkpoint, load_model_from_state_dict

    out, stdout = headline_run
    for name in ("best.pt", "latest.pt", "final.pt", "resolved_model_config.json"):
        assert (out / name).exists(), name
    # Synapse-node + ranking auxiliaries ran on synthetic labels.
    assert "synapse cache loaded: True" in stdout
    assert "SYN_NODE:" in stdout

    cfg, file_vals, ckpt = load_config_from_checkpoint(str(out / "best.pt"))
    assert file_vals["USE_REAL_DATA"] is False
    assert cfg.hybrid_cross_scorer and cfg.include_morpho_summary
    assert cfg.synapse_node_weight > 0 and cfg.synapse_ranking_weight > 0
    model = load_model_from_state_dict(
        cfg, ckpt["model_state_dict"], torch.device("cpu"))
    loaded = model.state_dict()
    for key, value in ckpt["model_state_dict"].items():
        assert torch.equal(loaded[key.replace("._orig_mod.", ".")], value), key


def test_resume_from_prerelease_checkpoint(headline_run, tmp_path):
    """Dropped-module weights are stripped and a mismatched optimizer state
    falls back to a fresh optimizer instead of crashing."""
    out, _ = headline_run
    ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    ckpt["model_state_dict"]["next_node_head.weight"] = torch.zeros(4, 4)
    group = ckpt["optimizer_state_dict"]["param_groups"][0]
    group["params"] = list(group["params"]) + [max(group["params"]) + 1]
    torch.save(ckpt, tmp_path / "latest.pt")

    stdout = _train(tmp_path, "--resume", "--set", "epochs=4")
    assert "Dropped 1 weights of removed modules" in stdout
    assert "could not restore optimizer state" in stdout
    assert "Resumed from" in stdout
    assert (tmp_path / "final.pt").exists()


def test_mlp_morpho_baseline(tmp_path):
    stdout = _train(tmp_path, "--set", "baseline_mode=mlp_morpho",
                    "USE_REAL_DATA=false")
    assert "Baseline: mlp_morpho" in stdout
    assert (tmp_path / "best.pt").exists()


def test_set_overrides_coerce_data_source_keys():
    from scripts.train_morpho_encoder import apply_overrides
    from connectoformer.config import MorphoEncoderConfig

    cfg, file_vals = MorphoEncoderConfig(), {"USE_REAL_DATA": True}
    apply_overrides(cfg, {"USE_REAL_DATA": "false", "n_neurons": "64",
                          "N_NEUROBLASTS": "4", "epochs": "7"}, file_vals)
    assert file_vals == {"USE_REAL_DATA": False, "N_NEURONS": 64, "N_NEUROBLASTS": 4}
    assert cfg.epochs == 7
    apply_overrides(cfg, {"USE_REAL_DATA": "Yes"}, file_vals)
    assert file_vals["USE_REAL_DATA"] is True
    apply_overrides(cfg, {"USE_REAL_DATA": False, "N_NEURONS": 10}, file_vals)
    assert file_vals["USE_REAL_DATA"] is False and file_vals["N_NEURONS"] == 10


def test_embeddings_for_umap_handles_all_encode_outputs():
    from scripts.train_morpho_encoder import embeddings_for_umap

    pooled = torch.randn(5, 8)
    assert embeddings_for_umap(pooled).shape == (5, 8)
    hidden = torch.randn(5, 3, 4, dtype=torch.float16)
    mask = torch.tensor([[1, 1, 0]] * 5, dtype=torch.bool)
    slots = torch.randn(5, 2, 4)
    assert embeddings_for_umap((slots, hidden, mask)).shape == (5, 8)
    cross = embeddings_for_umap((hidden, mask))
    assert cross.shape == (5, 4)
    np.testing.assert_allclose(
        cross, hidden[:, :2].float().mean(dim=1).numpy(), rtol=1e-5, atol=1e-6)
