#!/usr/bin/env python3
"""Run one arm of the camera-ready three-split study (paper Table 2).

Each arm of ``configs/camera_ready_table2_sweep.py`` is trained with
validation-AUROC selection and scored once, from ``best.pt``, on fixed test
panels. Compared with ``train_morpho_encoder.py`` the study runner:

- restricts every partition to neurons with <= ``varlen_max_k`` (2048) tokens
  after the split is drawn, so all recipes share one population;
- freezes the validation and test panels per replicate (positives plus
  Overall, Hard, In-Type and uniform negatives) and checks that every recipe
  regenerates identical arrays;
- trains the MLP recipes with a plain Adam/BCE loop and the Transformer
  recipes with the standard trainer, both selecting on the frozen validation
  panel and never evaluating test labels during training;
- applies the study's numerical policy (explicit BF16 autocast without
  gradient scaling for Transformers, FP32 MLPs, deterministic algorithms,
  fail-closed checks on non-finite gradients, scores and checkpoints);
- scores the three rule baselines (hemilineage, soma proximity, arbor
  overlap) on the same saved test pairs.

Outputs per arm, under ``<root>/<arm name>/``: ``identity.json``,
``latest.pt``/``best.pt`` (resumable after preemption), ``scores.npz`` and
``endpoint.json``. Frozen panels are written to ``<root>/panels/``.
Aggregate with ``scripts/aggregate_camera_ready_table2.py``.

Usage:
    python scripts/run_camera_ready_study.py --root results/camera_ready --arm 0
    # Freeze the 30 panels without training (used by compute_split_stats.py):
    python scripts/run_camera_ready_study.py --root results/camera_ready \\
        --arm 0 --prepare-only
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from connectoformer.baselines import (
    BaselineMLP, build_baseline_features, load_or_build_arbor_overlap_csr,
    make_arbor_overlap_scorer,
)
from connectoformer.data_loading import build_config, prepare_experiment, _load_morpho_features
from connectoformer.model import MorphologyTransformer, apply_arbor_penalty
from connectoformer.pair_sampling import cap_sampled_pairs_to_neuron_budget
from connectoformer.stratified_eval import _sample_in_type_hard_negatives
from connectoformer.trainer import MorphoEncoderTrainer
from scripts.train_morpho_encoder import apply_overrides


def _load_study(path=REPO_ROOT / "configs" / "camera_ready_table2_sweep.py"):
    spec = importlib.util.spec_from_file_location("camera_ready_table2_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STUDY = _load_study()


# ---------------------------------------------------------------------------
# Artifacts, RNG and numerics
# ---------------------------------------------------------------------------

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def rng_state(target):
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
            "python": random.getstate(), "conn_target": target.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, target):
    # Strict restoration: a broken checkpoint must never silently restart an arm.
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    target.set_rng_state(state["conn_target"])
    if torch.cuda.is_available():
        if state["cuda"] is None:
            raise ValueError("CUDA RNG missing from resumed GPU arm")
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


def require_finite_gradients(optimizer, args, kwargs):
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise ValueError("Non-finite gradient before optimizer update")


def configure_numerics():
    # Set before the first CUDA operation; otherwise cuBLAS can cache an
    # incompatible workspace policy before deterministic mode is enabled.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = STUDY.NUMERICAL_POLICY["cublas_workspace_config"]
    torch.use_deterministic_algorithms(True)


def validate_checkpoint(path, contract, transformer=False):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("study_contract") != contract:
        raise ValueError(f"Checkpoint contract mismatch: {path}")
    required = {"model_state_dict", "optimizer_state_dict", "epoch", "rng_state"}
    required |= {"scheduler_state_dict", "history", "scaler_state_dict", "coverage_state"} if transformer else {"selection"}
    if not required.issubset(ckpt) or ckpt["epoch"] < 0:
        raise ValueError(f"Incomplete checkpoint: {path}")

    def check(value):
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite checkpoint tensor: {path}")
        elif isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)
    check(ckpt["model_state_dict"])
    check(ckpt["optimizer_state_dict"])
    if set(ckpt["rng_state"]) != {"torch", "numpy", "python", "cuda", "conn_target"}:
        raise ValueError("Incomplete RNG state")
    if ckpt.get("best_metric_source") != "val_auroc" or ckpt["rng_state"]["conn_target"] is None:
        raise ValueError("Invalid selection or sampler state")
    history = ckpt["history"]["val_auroc"] if transformer else ckpt["selection"]["history"]
    if not np.isfinite(history).all():
        raise ValueError("Non-finite validation history")
    return ckpt


# ---------------------------------------------------------------------------
# Shared population and frozen panels
# ---------------------------------------------------------------------------

def restrict_population(data, cap):
    """Keep only neurons with <= cap tokens in every partition (after the split)."""
    target, dataset = data["conn_target"], data["dataset"]
    eligible = set(np.flatnonzero(dataset.seq_lengths.cpu().numpy() <= cap).tolist())
    partitions = []
    for split in ("train", "val", "test"):
        indices = getattr(target, f"_{split}_neuron_indices")
        if indices is None:
            raise ValueError("Study requires three neuron-disjoint partitions")
        kept = np.asarray(sorted(set(indices.tolist()) & eligible), dtype=np.int64)
        setattr(target, f"_{split}_neuron_indices", kept)
        keep = set(kept.tolist())
        setattr(target, f"{split}_pairs", [p for p in getattr(target, f"{split}_pairs")
                                          if p[0] in keep and p[1] in keep])
        if not keep or not getattr(target, f"{split}_pairs"):
            raise ValueError(f"Empty eligible {split}")
        partitions.append(keep)
    if any(partitions[i] & partitions[j] for i in range(3) for j in range(i)):
        raise ValueError("Neuron leakage between partitions")
    target._init_pair_sampling_indices()


def unique_draw(draw, count, forbidden=()):
    seen, result = set(forbidden), []
    # Small neuron-disjoint validation partitions have low global rejection-
    # sampling acceptance. Exhaustion here is not proof of insufficient support.
    for _ in range(1000):
        for pair in draw(max(count - len(result), 256)):
            pair = tuple(map(int, pair))
            if pair[0] != pair[1] and pair not in seen:
                seen.add(pair)
                result.append(pair)
                if len(result) == count:
                    return np.asarray(result, dtype=np.int64)
    raise ValueError(f"Unique-pair sampling budget exhausted: {len(result)}/{count}")


def make_panel(target, dataset, split, seed, count):
    rng = np.random.default_rng(seed)
    pool = np.unique(np.asarray(getattr(target, f"{split}_pairs"), dtype=np.int64), axis=0)
    if len(pool) < count:
        raise ValueError(f"Insufficient positive support for {split}: {len(pool)}")
    positive = pool[rng.choice(len(pool), count, replace=False)]
    indices = getattr(target, f"_{split}_neuron_indices")
    allowed = set(indices.tolist())
    hard = unique_draw(lambda n: target._sample_hard_negatives(n, rng, allowed), count)
    uniform = unique_draw(lambda n: target._rejection_sample_negatives(n, rng, indices),
                          count, forbidden=map(tuple, hard))
    in_type = unique_draw(lambda n: _sample_in_type_hard_negatives(
        dataset.neuroblast_ids.cpu().numpy(), target._knn_indices,
        target._pos_set_directed, rng, n_neg=n, partition_indices_set=allowed,
        directed=True), count)
    # Overall is the declared 50/50 hard/uniform mixture, not a population census.
    overall = np.concatenate((hard[:count // 2], uniform[:count - count // 2]))
    panel = {"positive": positive, "overall": overall, "hard": hard,
             "in_type": in_type, "uniform": uniform}
    for name, pairs in panel.items():
        if not np.isin(pairs, indices).all() or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError("Invalid panel endpoints")
        labels = np.array([tuple(p) in target._pos_set_directed for p in pairs])
        if not np.all(labels == (name == "positive")):
            raise ValueError("Panel label mismatch")
    return panel


def freeze_panels(root, arm, data, count):
    """All recipes regenerate and compare exact arrays; the first writer freezes them."""
    root.mkdir(parents=True, exist_ok=True)
    target, dataset = data["conn_target"], data["dataset"]
    # Region evaluates every optimization seed on the same fixed panel.
    panel_seed = 42 if arm["split"] == "region" else arm["seed"]
    panels = {split: make_panel(target, dataset, split,
                               panel_seed + (20001 if split == "test" else 30001), count)
              for split in ("val", "test")}
    arrays = {f"{split}_{name}": value for split, panel in panels.items() for name, value in panel.items()}
    arrays["neuron_ids"] = np.asarray(target.neuron_ids, dtype=np.int64)
    arrays["lengths"] = dataset.seq_lengths.cpu().numpy()
    for split in ("train", "val", "test"):
        arrays[f"{split}_indices"] = getattr(target, f"_{split}_neuron_indices")
    path = root / f"{arm['panel']}.npz"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path) as saved:
                if set(saved.files) != set(arrays) or any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                    raise ValueError("Frozen panel mismatch across recipes")
        else:
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            os.replace(tmp, path)
    return panels, digest(path)


def metric_pair(pos, neg):
    scores = np.concatenate((pos, neg))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return {"auroc": float(roc_auc_score(labels, scores)),
            "ap": float(average_precision_score(labels, scores)),
            "loss": float(np.mean(np.logaddexp(0, scores) - labels * scores))}


def score_array(scorer, pairs, device):
    chunks = []
    for start in range(0, len(pairs), 256):
        batch = torch.as_tensor(pairs[start:start + 256], device=device)
        with torch.no_grad():
            score = scorer(batch[:, 0], batch[:, 1])
        if isinstance(score, torch.Tensor):
            score = score.detach().float().cpu().numpy()
        chunks.append(np.asarray(score).reshape(-1))
    result = np.concatenate(chunks)
    if len(result) != len(pairs) or not np.isfinite(result).all():
        raise ValueError("Invalid score shape/values")
    return result


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class StudyTrainer(MorphoEncoderTrainer):
    """Standard Transformer optimization with fixed validation and no test peeking."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Study Transformers require a BF16-capable CUDA GPU")
        if not self.use_amp:
            raise ValueError("Study Transformer autocast must be enabled")
        # The base trainer leaves the autocast dtype implicit (FP16). BF16
        # avoids FP16 loss-scale overflow without changing FP32 optimizer state.
        torch.set_autocast_dtype("cuda", torch.bfloat16)
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.optimizer.register_step_pre_hook(require_finite_gradients)

    def _train_step(self, epoch):
        try:
            losses = super()._train_step(epoch)
        except torch.cuda.OutOfMemoryError as exc:
            # The generic trainer retries OOM internally; this study fails closed.
            raise RuntimeError("Study OOM requires resource inspection, not an automatic retry") from exc
        for value in losses.values():
            if isinstance(value, (float, int)) and not np.isfinite(value):
                raise ValueError("Non-finite Transformer training diagnostic")
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ValueError("Non-finite Transformer training tensor")
        return losses

    def _ensure_synapse_node_cache(self):
        super()._ensure_synapse_node_cache()
        if (self.cfg.synapse_node_weight > 0 or self.cfg.synapse_ranking_weight > 0) and self._synapse_node_cache is None:
            raise ValueError("Required auxiliary-supervision cache is unavailable")

    def _evaluate(self, split, encoded=None, **kwargs):
        if split != "val":
            return {"auroc": float("nan"), "ap": float("nan"), "loss": float("nan")}
        scorer = lambda s, t: self._score_pairs(encoded, s, t)
        return metric_pair(score_array(scorer, self.study_panel["positive"], self.device),
                           score_array(scorer, self.study_panel["overall"], self.device))

    def _evaluate_train_diagnostics(self, encoded):
        return {key: float("nan") for key in
                ("train_easy_neg_auroc", "train_no_weak_neg_auroc", "train_large_auroc")}

    def _evaluate_synapse_node(self, encoded):
        # The generic fast-eval path also evaluates held-out localization labels.
        return {"skipped": 1.0, "skip_study_endpoint_only": 1.0}

    def _should_run_full_eval(self, epoch):
        return False  # Test scoring happens once, from best.pt, in main().

    def _save_checkpoint(self, filename, epoch=-1):
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Non-finite Transformer parameters")
        state = {"model_state_dict": self._canonicalize_model_state_dict(self.model.state_dict()),
                 "optimizer_state_dict": self.optimizer.state_dict(),
                 "scheduler_state_dict": self.scheduler.state_dict(),
                 "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
                 "config": vars(self.cfg), "file_config": self._run_file_config,
                 "history": self.history, "epoch": epoch, "rng_state": rng_state(self.conn_target),
                 "coverage_state": {
                     "subset_neurons": list(self._recent_subset_neurons),
                     "pos_pair_keys": list(self._recent_pos_pair_keys)},
                 "study_contract": self.study_contract, "best_metric_source": "val_auroc"}
        # The base trainer labels final.pt with the safety cap even after an
        # early stop. It is not a study endpoint, so it is not written.
        if filename != "final.pt":
            atomic_torch_save(state, Path(self.output_dir) / filename)
        if filename == "latest.pt" and getattr(self, "stop_after", 0) == epoch + 1:
            raise InterruptedError("Deliberate checkpoint boundary")

    def resume_from_checkpoint(self, path):
        ckpt = validate_checkpoint(path, self.study_contract, transformer=True)
        self.model.load_state_dict(self._align_model_state_dict_to_target(
            ckpt["model_state_dict"], self.model.state_dict()), strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler and ckpt["scaler_state_dict"] is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.history = ckpt["history"]
        self._recent_subset_neurons.clear()
        self._recent_subset_neurons.extend(ckpt["coverage_state"]["subset_neurons"])
        self._recent_pos_pair_keys.clear()
        self._recent_pos_pair_keys.extend(ckpt["coverage_state"]["pos_pair_keys"])
        restore_rng(ckpt["rng_state"], self.conn_target)
        return ckpt["epoch"] + 1


def selection_stopped(history, patience):
    if not history or patience <= 0:
        return False
    # Strict > selection means a tied maximum does not reset patience.
    best_index = history.index(max(history))
    return len(history) - best_index - 1 >= patience


def run_mlp(cfg, data, panels, arbor, output, contract, stop_after=0):
    """Train (or resume) an MLP recipe; return its best-checkpoint scorer.

    ``stop_after`` raises InterruptedError after that many epochs (tests use
    it to check that resuming reproduces an uninterrupted run exactly).
    """
    target, dataset = data["conn_target"], data["dataset"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features, nb, dim, n_nb = build_baseline_features(dataset, cfg.baseline_mode, device)
    if nb is not None or n_nb:
        raise ValueError("Unexpected identity input")
    learned = cfg.concat_arbor_overlap and cfg.arbor_fusion_mode == "mlp"
    model = BaselineMLP(continuous_dim=dim, n_neuroblasts=0, hidden_dim=128,
                        embedding_dim=cfg.embedding_dim, scorer_hidden_dim=cfg.scorer_hidden_dim,
                        n_layers=3, learned_arbor_fusion=learned,
                        arbor_fusion_hidden_dim=16, arbor_feature_scale=1e-4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    selection = {"best": -1.0, "bad": 0, "best_epoch": -1, "history": []}
    start = 0
    latest = output / "latest.pt"
    if latest.exists():
        ckpt = validate_checkpoint(latest, contract)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        selection = ckpt["selection"]
        start = ckpt["epoch"] + 1
        restore_rng(ckpt["rng_state"], target)

    def score(emb, src, tgt):
        overlap = None
        if cfg.concat_arbor_overlap:
            overlap = torch.as_tensor(arbor(src.cpu().numpy(), tgt.cpu().numpy()), device=device)
        result = model.score_pairs(emb, src, tgt, arbor_overlap=overlap if learned else None)
        if overlap is not None and not learned:
            result = apply_arbor_penalty(result, overlap, mode="log_barrier", beta=1.0, tau=1e-4, eps=1e-8)
        return result

    def checkpoint(epoch):
        return {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": None, "epoch": epoch, "selection": selection,
                "rng_state": rng_state(target), "config": vars(cfg), "study_contract": contract,
                "best_metric_source": "val_auroc"}

    if not (output / "training_complete.json").exists():
        for epoch in range(start, cfg.epochs):
            if selection["bad"] >= cfg.early_stop_patience > 0:
                break
            model.train()
            pairs = target.sample_batch(cfg.n_pos_pairs, cfg.n_neg_pairs, device=device, split="train")[:4]
            pairs = cap_sampled_pairs_to_neuron_budget(*pairs, cfg.conn_subset_size)[:4]
            if not len(pairs[0]) or not len(pairs[2]):
                raise ValueError("Empty training batch")
            emb = model.encode(features, None)
            pos, neg = score(emb, *pairs[:2]), score(emb, *pairs[2:])
            loss = F.binary_cross_entropy_with_logits(torch.cat((pos, neg)),
                                                      torch.cat((torch.ones_like(pos), torch.zeros_like(neg))))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Non-finite gradients")
            optimizer.step()
            if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
                model.eval()
                with torch.no_grad():
                    emb = model.encode(features, None)
                    scorer = lambda s, t: score(emb, s, t)
                    val = metric_pair(score_array(scorer, panels["val"]["positive"], device),
                                      score_array(scorer, panels["val"]["overall"], device))["auroc"]
                selection["history"].append(val)
                if val > selection["best"]:
                    selection.update(best=val, bad=0, best_epoch=epoch)
                    atomic_torch_save(checkpoint(epoch), output / "best.pt")
                else:
                    selection["bad"] += 1
                print(f"Epoch {epoch + 1}: loss={loss.item():.6f} val={val:.6f}", flush=True)
            if (epoch + 1) % 5 == 0 or (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs or stop_after == epoch + 1:
                atomic_torch_save(checkpoint(epoch), latest)
            if stop_after == epoch + 1:
                raise InterruptedError("Deliberate checkpoint boundary")
        validate_checkpoint(latest, contract)
        validate_checkpoint(output / "best.pt", contract)
        write_json(output / "training_complete.json", {"contract": contract, "selection": selection,
                   "last_epoch": torch.load(latest, map_location="cpu", weights_only=False)["epoch"]})
    best = validate_checkpoint(output / "best.pt", contract)
    model.load_state_dict(best["model_state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        emb = model.encode(features, None)
    return lambda s, t: score(emb, s, t), best["epoch"], model.param_count()


def run_transformer(cfg, data, files, panels, output, contract):
    """Train (or resume) a Transformer recipe; return its best-checkpoint scorer."""
    device = torch.device("cuda")
    trainer = StudyTrainer(MorphologyTransformer(cfg), cfg, data["dataset"], data["conn_target"],
                           device, str(output), soma_positions_raw=data["soma_positions_raw"],
                           run_file_config=files)
    trainer.study_contract, trainer.study_panel = contract, panels["val"]
    if cfg.concat_arbor_overlap:
        trainer._ensure_arbor_overlap_loaded()
        if trainer._arbor_overlap_scorer_fn is None or trainer._arbor_lookup_global is None:
            raise ValueError("Required arbor fusion input is unavailable")
    start = 0
    if (output / "latest.pt").exists():
        start = trainer.resume_from_checkpoint(str(output / "latest.pt"))
    if not (output / "training_complete.json").exists():
        if start < cfg.epochs and not selection_stopped(trainer.history["val_auroc"], cfg.early_stop_patience):
            result = trainer.train(start_epoch=start)
            if result["best_metric_source"] != "val_auroc":
                raise ValueError("Test-selected model")
        latest = validate_checkpoint(output / "latest.pt", contract, True)
        write_json(output / "training_complete.json", {"contract": contract, "last_epoch": latest["epoch"]})
    best = validate_checkpoint(output / "best.pt", contract, True)
    trainer.model.load_state_dict(trainer._align_model_state_dict_to_target(
        best["model_state_dict"], trainer.model.state_dict()), strict=True)
    trainer.model.eval()
    with torch.no_grad():
        encoded = trainer._encode_all()
    return (lambda s, t: trainer._score_pairs(encoded, s, t),
            best["epoch"], trainer.model.param_count())


# ---------------------------------------------------------------------------
# Endpoint scoring
# ---------------------------------------------------------------------------

def score_endpoint(scorer, test, data, arbor, device):
    """Score the frozen test panel with the model and the three rule baselines."""
    scores = {name: score_array(scorer, pairs, device) for name, pairs in test.items()}
    metrics = {name: metric_pair(scores["positive"], scores[name]) for name in test if name != "positive"}
    arrays = {f"{name}_pairs": pairs for name, pairs in test.items()}
    arrays.update({f"{name}_scores": value for name, value in scores.items()})
    # Rule baselines share the exact saved pairs, including eligibility and labels.
    nb = data["dataset"].neuroblast_ids.cpu().numpy()
    xyz = data["soma_positions_raw"]
    if isinstance(xyz, torch.Tensor):
        xyz = xyz.cpu().numpy()
    rules = {"hemilineage": lambda s, t: (nb[s] == nb[t]).astype(float),
             "soma_proximity": lambda s, t: -np.linalg.norm(xyz[s] - xyz[t], axis=1),
             "arbor_overlap": arbor}
    rule_metrics = {}
    for rule, fn in rules.items():
        values = {name: np.asarray(fn(p[:, 0], p[:, 1])) for name, p in test.items()}
        arrays.update({f"{rule}_{name}_scores": v for name, v in values.items()})
        rule_metrics[rule] = {name: metric_pair(values["positive"], values[name])
                              for name in test if name != "positive"}
    return metrics, rule_metrics, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", type=int, required=True,
                        help=f"Arm index into configs/camera_ready_table2_sweep.py (0-{len(STUDY.SWEEP) - 1})")
    parser.add_argument("--root", type=Path, required=True, help="Study output root")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Build data and freeze this arm's panels, then exit")
    args = parser.parse_args()
    configure_numerics()
    if args.arm not in range(len(STUDY.SWEEP)):
        raise ValueError(f"--arm must be in 0..{len(STUDY.SWEEP) - 1}")
    arm = STUDY.SWEEP[args.arm]
    output = args.root / arm["name"]
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "active.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / "endpoint.json").exists():
        report = json.loads((output / "endpoint.json").read_text())
        if report["scores_sha256"] != digest(output / "scores.npz"):
            raise ValueError("Completed score artifact changed")
        print("Verified existing endpoint; no optimization or evaluation repeated.")
        return

    cfg, files = build_config(str(REPO_ROOT / STUDY.BASE_CONFIG))
    apply_overrides(cfg, dict(arm["overrides"]), files)
    cfg.wandb_project = ""  # Local artifacts are authoritative; no test history online.
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    random.seed(cfg.random_seed)
    started = time.time()

    data = prepare_experiment(cfg, files, output_dir=str(output))
    restrict_population(data, cfg.varlen_max_k)
    cfg.n_neuroblasts = data["n_neuroblasts"]
    if data["dataset"].morpho_features is not None:
        # Refit summary normalization on the restricted training population.
        _load_morpho_features(cfg, data["dataset"], data["neuron_ids"], True,
                              str(output), data["conn_target"]._train_neuron_indices)
    panels, panel_hash = freeze_panels(args.root / "panels", arm, data, cfg.eval_n_pos)
    config = dict(vars(cfg))
    contract = object_digest({"study": STUDY.SWEEP_NAME, "arm": arm, "config": config,
                              "panel": panel_hash, "numerics": STUDY.NUMERICAL_POLICY})
    identity = output / "identity.json"
    if identity.exists() and json.loads(identity.read_text())["contract"] != contract:
        raise ValueError("Existing arm identity differs; refusing to overwrite")
    write_json(identity, {"contract": contract, "arm": arm, "config": config,
               "panel_sha256": panel_hash, "study": STUDY.SWEEP_NAME,
               "numerics": STUDY.NUMERICAL_POLICY})
    if args.prepare_only:
        print(f"Prepared {arm['panel']}: {panel_hash}")
        return

    from connectoformer.paths import FLYWIRE_DATA_DIR
    swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
    cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)
    arbor = make_arbor_overlap_scorer(load_or_build_arbor_overlap_csr(
        data["neuron_ids"], swc_dir, data["soma_positions_raw"], grid_resolution=128,
        cache_path=os.path.join(cache_dir, "arbor_overlap_R128.pt"), n_workers=4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Training requires a CUDA GPU")
    if cfg.baseline_mode:
        scorer, best_epoch, n_params = run_mlp(cfg, data, panels, arbor, output, contract)
    else:
        scorer, best_epoch, n_params = run_transformer(cfg, data, files, panels, output, contract)

    metrics, rule_metrics, arrays = score_endpoint(scorer, panels["test"], data, arbor, device)
    tmp = output / "scores.tmp"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, output / "scores.npz")
    report = {"passed": True, "study": STUDY.SWEEP_NAME, "arm": arm,
              "contract": contract, "panel_sha256": panel_hash, "metrics": metrics,
              "rules": rule_metrics, "best_epoch": best_epoch, "selection": "val_auroc",
              "checkpoint_sha256": digest(output / "best.pt"),
              "scores_sha256": digest(output / "scores.npz"), "n_params": n_params,
              "attempt_elapsed_s": time.time() - started, "job_id": os.getenv("SLURM_JOB_ID"),
              "array_id": os.getenv("SLURM_ARRAY_JOB_ID"), "task_id": os.getenv("SLURM_ARRAY_TASK_ID")}
    write_json(output / "endpoint.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
