"""Training loop for Morphology Encoder.

Encodes all neurons in minibatches, re-encodes a subset with gradient
for connectivity backprop, and computes auxiliary losses.
"""

from __future__ import annotations

import os
import random
import time
import gc
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    wandb = None
    _HAS_WANDB = False

from .config import MorphoEncoderConfig
from .model import MorphologyTransformer, _compute_eval_metrics
from .data import MorphologyDataset
from .visualization import _build_batch
from .stratified_eval import (
    evaluate_all_stratified,
)
from .metadata_eval import (
    cell_type_retrieval,
    connectivity_tag_probe,
    flow_classification_probe,
)
from .pair_sampling import (
    cap_sampled_pairs_to_neuron_budget,
    filter_pairs_by_excluded_neurons,
)


@dataclass
class _PairScoringBatch:
    """Inputs shared by pair-level connectivity scorer variants.

    The trainer still owns sampling, label lookup, and streaming group
    construction. This container is the narrow interface between those trainer
    concerns and the scorer/loss implementation, which lets us swap scorer
    architectures without duplicating dispatch logic.
    """
    pos_src: torch.Tensor
    pos_tgt: torch.Tensor
    neg_src: torch.Tensor
    neg_tgt: torch.Tensor
    pos_weights: Optional[torch.Tensor] = None
    syn_pair_mask: Optional[torch.Tensor] = None
    pre_labels: Optional[torch.Tensor] = None
    post_labels: Optional[torch.Tensor] = None
    arbor_overlap_pos: Optional[torch.Tensor] = None
    arbor_overlap_neg: Optional[torch.Tensor] = None


@dataclass
class _PairLossResult:
    """Losses returned by a pair scorer for one full subset or stream group."""
    conn_loss: torch.Tensor
    syn_node_loss: torch.Tensor


@dataclass
class _SynapseLabelLookup:
    """Synapse-node labels aligned to a queried list of positive pairs.

    ``pre_labels`` and ``post_labels`` stay in full query order on CPU, matching
    the cache lookup return. ``pair_mask`` lives on the trainer device and marks
    which queried pairs should receive synapse-node supervision.
    """
    pre_labels: Optional[torch.Tensor] = None
    post_labels: Optional[torch.Tensor] = None
    pair_mask: Optional[torch.Tensor] = None

    def selected_labels(
        self,
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return ``(mask, pre, post)`` in the format scorer losses expect."""
        if self.pair_mask is None or self.pre_labels is None or self.post_labels is None:
            return None, None, None
        mask_cpu = self.pair_mask.detach().cpu()
        return (
            self.pair_mask,
            self.pre_labels[mask_cpu].to(device),
            self.post_labels[mask_cpu].to(device),
        )

    def slice_selected_labels(
        self,
        pair_indices: torch.Tensor,
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Select a subset of queried pairs, then return scorer-ready labels."""
        if self.pair_mask is None or self.pre_labels is None or self.post_labels is None:
            return None, None, None
        pair_indices_cpu = pair_indices.detach().cpu()
        pair_mask = self.pair_mask[pair_indices]
        mask_cpu = pair_mask.detach().cpu()
        return (
            pair_mask,
            self.pre_labels[pair_indices_cpu][mask_cpu].to(device),
            self.post_labels[pair_indices_cpu][mask_cpu].to(device),
        )


def _build_adaptive_chunk_bounds(
    sorted_lengths: torch.Tensor,
    chunk_size: int,
    max_tokens: Optional[int] = None,
    tokens_per_neuron_budget: int = 512,
) -> list:
    """Build chunk bounds using a length-aware token budget.

    Short sequences are grouped into larger chunks, while long sequences get
    smaller chunks so that ``B_chunk * L_max`` stays roughly bounded.
    """
    S = int(sorted_lengths.shape[0])
    if S == 0:
        return []

    if max_tokens is None or int(max_tokens) <= 0:
        max_tokens = int(chunk_size) * int(tokens_per_neuron_budget)
    max_tokens = max(int(max_tokens), 1)
    chunk_bounds = []
    start = 0
    while start < S:
        end = start + 1
        while end < S:
            b_chunk = end - start + 1
            l_max = int(sorted_lengths[end].item())
            if b_chunk * l_max > max_tokens and b_chunk > 1:
                break
            end += 1
        end = max(end, start + 1)
        chunk_bounds.append((start, min(end, S)))
        start = min(end, S)
    return chunk_bounds


def _summarize_chunk_stats(
    sorted_lengths: torch.Tensor,
    chunk_bounds: list,
) -> dict:
    """Summarize chunk geometry for lightweight memory diagnostics."""
    if sorted_lengths.numel() == 0:
        return {
            "n_chunks": 0,
            "max_chunk_size": 0,
            "max_chunk_len": 0,
            "max_chunk_tokens": 0,
        }

    max_chunk_size = 0
    max_chunk_len = 0
    max_chunk_tokens = 0
    for start, end in chunk_bounds:
        b_chunk = end - start
        if b_chunk <= 0:
            continue
        l_max = int(sorted_lengths[end - 1].item())
        max_chunk_size = max(max_chunk_size, b_chunk)
        max_chunk_len = max(max_chunk_len, l_max)
        max_chunk_tokens = max(max_chunk_tokens, b_chunk * l_max)
    return {
        "n_chunks": len(chunk_bounds),
        "max_chunk_size": max_chunk_size,
        "max_chunk_len": max_chunk_len,
        "max_chunk_tokens": max_chunk_tokens,
    }


def _subsample_mask(mask: torch.Tensor, max_count: int) -> torch.Tensor:
    """Randomly downsample a boolean mask to at most ``max_count`` True entries.

    No-op when ``max_count <= 0`` or the mask already has fewer Trues. Used by
    syn-node and ranking pair caps so they share the same sampler.
    """
    if max_count <= 0:
        return mask
    if mask.sum() <= max_count:
        return mask
    valid_idx = mask.nonzero(as_tuple=True)[0]
    perm = torch.randperm(len(valid_idx), device=mask.device)[:max_count]
    new_mask = torch.zeros_like(mask)
    new_mask[valid_idx[perm]] = True
    return new_mask


class MorphoEncoderTrainer:
    """Train the Morphology Encoder on real or synthetic data.

    Loss = conn_weight * BCE(connectivity) + enabled auxiliary losses.
    """

    def __init__(
        self,
        model: MorphologyTransformer,
        cfg: MorphoEncoderConfig,
        dataset: MorphologyDataset,
        conn_target,
        device: torch.device = torch.device("cpu"),
        output_dir: str = "/tmp/morpho_encoder",
        soma_positions_raw: torch.Tensor = None,
        allow_wandb_resume: bool = False,
        run_file_config: dict | None = None,
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.dataset = dataset
        self.conn_target = conn_target
        self.device = device
        self.output_dir = output_dir
        self._soma_positions_raw = soma_positions_raw  # (M, 3) in physical nm
        self._allow_wandb_resume = allow_wandb_resume
        self._run_file_config = dict(run_file_config) if run_file_config is not None else None

        os.makedirs(output_dir, exist_ok=True)

        # Optimizer.
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
        if cfg.warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1e-2, total_iters=cfg.warmup_epochs,
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.epochs - cfg.warmup_epochs,
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer, [warmup_sched, cosine_sched],
                milestones=[cfg.warmup_epochs],
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.epochs,
            )

        # AMP.
        self.use_amp = cfg.use_amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Pre-transfer dataset to GPU (saves per-batch CPU→GPU transfers).
        if device.type == "cuda":
            self.dataset.to_device(device)

        # Validate node masks (catches stale cache with missing SWC data).
        # Skip for varlen datasets (node_mask is a placeholder).
        if not self.dataset.is_varlen:
            n_valid = self.dataset.node_mask.any(dim=1).sum().item()
            n_total = len(self.dataset)
            if n_valid < n_total:
                print(f"  WARNING: {n_total - n_valid:,}/{n_total:,} neurons have empty node masks "
                      f"(missing SWC data). Consider deleting and rebuilding the sequence cache.")

        train_pairs = conn_target.train_pairs
        self._coverage_window = 25
        train_neuron_idx = getattr(conn_target, "_train_neuron_indices", None)
        if train_neuron_idx is not None:
            self._n_train_neurons = int(len(train_neuron_idx))
        else:
            self._n_train_neurons = int(len(dataset))
        self._n_train_pos_pairs = int(len(train_pairs))
        self._recent_subset_neurons = deque(maxlen=self._coverage_window)
        self._recent_pos_pair_keys = deque(maxlen=self._coverage_window)
        self._last_stream_stats = {}

        # Undirected positive keys are used for weak-connection filtering.
        undirected_pairs = list(getattr(conn_target, '_pos_set', set()))
        if undirected_pairs:
            undirected_M = len(conn_target.neuron_ids)
            src = np.array([p[0] for p in undirected_pairs], dtype=np.int64)
            tgt = np.array([p[1] for p in undirected_pairs], dtype=np.int64)
            undirected_keys = np.sort(src * undirected_M + tgt)
            self._undirected_pos_keys_sorted = torch.from_numpy(
                undirected_keys).to(device)
            self._undirected_pos_keys_M = undirected_M
        else:
            self._undirected_pos_keys_sorted = torch.empty(
                0, dtype=torch.long, device=device)
            self._undirected_pos_keys_M = len(conn_target.neuron_ids)

        # Morphology train/test split — reuse connectivity neuron holdout
        # (used to restrict metadata probes to training neurons).
        M = len(dataset)
        self._morpho_train_mask = torch.ones(M, dtype=torch.bool)
        if hasattr(conn_target, '_test_neuron_indices') and len(conn_target._test_neuron_indices) > 0:
            test_idx = torch.from_numpy(conn_target._test_neuron_indices).long()
            self._morpho_train_mask[test_idx] = False
            n_morpho_train = int(self._morpho_train_mask.sum())
            n_morpho_test = M - n_morpho_train
            print(f"  Morphology split: train={n_morpho_train:,}, test={n_morpho_test:,}")
        self._morpho_train_mask = self._morpho_train_mask.to(device)

        self._weak_pairs = None
        self._cell_type_ids = None
        self._cell_type_names = None
        self._tag_matrix = None
        self._tag_names = None
        self._flow_labels = None
        self._arbor_overlap_scorer_fn = None
        self._weak_pairs_loaded = False
        self._metadata_loaded = False
        self._arbor_overlap_loaded = False

        # Arbor-aware scorers share the cached CSR. Hybrid-cross also gets a
        # convenience lookup; cross-only paths receive explicitly aligned
        # tensors because their training indices are usually subset-local.
        if (getattr(cfg, "concat_arbor_overlap", False)
                and getattr(self.model, "cross_scorer", None) is not None):
            self._ensure_arbor_overlap_loaded()
            if self._arbor_overlap_scorer_fn is not None:
                _np_scorer = self._arbor_overlap_scorer_fn

                def _arbor_lookup(src, tgt):
                    """torch.Tensor (P,) → torch.Tensor (P,) wrapper
                    around the cached numpy CSR scorer. Indices are
                    moved to CPU once per call (small) and the result
                    comes back as float32 on the device of the caller."""
                    arbor = _np_scorer(src, tgt)
                    return torch.as_tensor(arbor, dtype=torch.float32)

                self._arbor_lookup_global = _arbor_lookup
                if (getattr(self.model, "hybrid_cross", None) is not None
                        and getattr(
                            self.model.hybrid_cross,
                            "concat_arbor_overlap",
                            False,
                        )):
                    self.model.hybrid_cross.set_arbor_lookup(_arbor_lookup)
                arbor_mode = getattr(cfg, "arbor_fusion_mode", "mlp")
                print(f"  Arbor-overlap fusion: enabled "
                      f"(R={cfg.concat_arbor_overlap_resolution}, "
                      f"mode={arbor_mode}, "
                      f"hidden_dim={cfg.concat_arbor_overlap_hidden_dim})")
            else:
                self._arbor_lookup_global = None
                print("  WARN: concat_arbor_overlap=True but arbor CSR "
                      "could not be loaded; the arbor input will be omitted.")
        else:
            self._arbor_lookup_global = None

        # Synapse node labels — loaded lazily on first access to speed up
        # job restarts after preemption. The cache (76M+ entries) takes
        # significant I/O time but is only needed at the first training step
        # or eval that uses synapse supervision.
        self._synapse_node_cache = None
        self._synapse_node_query_index_map = None
        self._synapse_node_cache_loaded = False

        # torch.compile the encoder on CUDA.
        self.model.maybe_compile(device)

        # W&B — deterministic run ID so manual resubmits of the same
        # (sweep_name, arm_name) coalesce into one run instead of creating
        # a fresh wandb entry per resubmit. Scoped to (group, run_name):
        # bumping SWEEP_NAME (e.g. final_models_v2 → v3) produces a
        # different hash → fresh wandb run, which is the intended
        # behavior for a new experiment generation.
        self._wandb_run = None
        if cfg.wandb_project:
            if _HAS_WANDB:
                try:
                    import hashlib
                    det_id = None
                    if cfg.wandb_group and cfg.wandb_run_name:
                        det_id = hashlib.md5(
                            f"{cfg.wandb_group}/{cfg.wandb_run_name}".encode()
                        ).hexdigest()[:16]
                    self._wandb_run = wandb.init(
                        project=cfg.wandb_project,
                        entity=cfg.wandb_entity or None,
                        name=cfg.wandb_run_name or None,
                        group=cfg.wandb_group or None,
                        config={k: v for k, v in vars(cfg).items() if not k.startswith("_")},
                        dir=output_dir,
                        id=det_id,
                        # "allow" → if a run with id=det_id exists in this
                        # project, resume it; otherwise create a new run with
                        # that ID. Means first launch creates, every
                        # subsequent launch (manual resubmit, auto-requeue,
                        # checkpoint replay) consolidates into the same run.
                        resume="allow" if det_id else None,
                    )
                    # Diagnostic-only: persist the resolved run ID so a
                    # human can grep for it. No longer load-bearing for
                    # resume — the det_id derivation is.
                    try:
                        with open(os.path.join(output_dir, "wandb_run_id.txt"), "w") as f:
                            f.write(self._wandb_run.id)
                    except Exception:
                        pass
                except Exception as e:
                    print(f"WARNING: wandb.init() failed: {e}")
            else:
                print("WARNING: wandb_project set but wandb not installed.")


        # Loss history.
        self.history = {
            "total_loss": [], "conn_loss": [],
            "train_auroc": [], "test_auroc": [], "val_auroc": [],
            "train_ap": [], "test_ap": [], "val_ap": [],
            "lr": [],
            "train_easy_neg_auroc": [], "train_no_weak_neg_auroc": [],
            "train_large_auroc": [],
            "subset_unique_neurons": [],
            "rolling_neuron_coverage": [],
            "rolling_pos_pair_coverage": [],
        }

        # Last eval metrics (populated during training, used for end-of-run figures).
        self._last_strat_metrics = {}
        self._last_meta_metrics = {}

    def _ensure_synapse_node_cache(self):
        """Load synapse node label cache on first access (lazy)."""
        if self._synapse_node_cache_loaded:
            return
        self._synapse_node_cache_loaded = True

        cfg = self.cfg
        conn_target = self.conn_target
        # Synthetic targets ship an in-memory cache in dataset order.
        provided = getattr(conn_target, "synapse_node_cache", None)
        if cfg.cross_attention_scorer and provided is not None:
            self._synapse_node_cache = provided
            return
        if not (cfg.cross_attention_scorer
                and hasattr(conn_target, 'neuron_ids')
                and len(conn_target.neuron_ids) > 1000):
            return

        try:
            from .synapse_node_labels import (
                build_synapse_node_labels,
                get_synapse_node_cache_path,
                validate_synapse_node_cache,
            )
            from connectoformer.paths import FLYWIRE_DATA_DIR
            cache_dir = cfg.cache_dir or str(FLYWIRE_DATA_DIR)

            if cfg.variable_length_branches:
                current_neuron_ids = list(conn_target.neuron_ids)
                sort_idx = getattr(self.dataset, "_varlen_sort_indices", None)
                presort_neuron_ids = None
                if sort_idx is not None:
                    presort_neuron_ids = [None] * len(current_neuron_ids)
                    for new_idx, old_idx in enumerate(sort_idx.cpu().tolist()):
                        presort_neuron_ids[old_idx] = current_neuron_ids[new_idx]

                preferred_path = get_synapse_node_cache_path(
                    cache_dir=cache_dir,
                    is_varlen=True,
                    traversal_order=cfg.traversal_order,
                    hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
                )
                legacy_path = get_synapse_node_cache_path(
                    cache_dir=cache_dir,
                    is_varlen=True,
                    traversal_order=None,
                )
                candidate_paths = [preferred_path]
                if legacy_path not in candidate_paths:
                    candidate_paths.append(legacy_path)

                found_candidate = False
                for candidate_path in candidate_paths:
                    if not os.path.exists(candidate_path):
                        continue
                    found_candidate = True

                    loaded = torch.load(
                        candidate_path, map_location="cpu", weights_only=False)
                    ok, reason = validate_synapse_node_cache(
                        loaded,
                        neuron_ids=current_neuron_ids,
                        is_varlen=True,
                        traversal_order=cfg.traversal_order,
                        hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
                    )
                    if ok:
                        self._synapse_node_cache = loaded
                        break

                    cached_neuron_ids = loaded.get("neuron_ids")
                    cached_traversal = loaded.get("traversal_order")
                    supports_presort_lookup = (
                        loaded.get("K") == "varlen"
                        and loaded.get("M_MAX") == len(current_neuron_ids)
                        and sort_idx is not None
                        and (
                            cached_traversal == cfg.traversal_order
                            or (cached_traversal is None and cfg.traversal_order == "bfs")
                        )
                        and int(loaded.get("hierarchical_summary_tokens", 0) or 0)
                        == int(cfg.hierarchical_summary_tokens or 0)
                    )
                    if supports_presort_lookup:
                        presort_match = False
                        if cached_neuron_ids is None:
                            presort_match = (candidate_path == legacy_path)
                        elif presort_neuron_ids is not None:
                            cached_ids = torch.as_tensor(
                                cached_neuron_ids, dtype=torch.int64).cpu()
                            presort_ids = torch.as_tensor(
                                presort_neuron_ids, dtype=torch.int64)
                            presort_match = torch.equal(cached_ids, presort_ids)

                        if presort_match:
                            self._synapse_node_cache = loaded
                            self._synapse_node_query_index_map = sort_idx.cpu().long()
                            print(
                                "  WARNING: Using pre-sort synapse-node cache order; "
                                "query indices will be remapped. Rebuild task 5 to "
                                "write traversal-specific caches with metadata."
                            )
                            break

                    print(f"  WARNING: Incompatible synapse cache at {candidate_path} "
                          f"({reason})")

                if self._synapse_node_cache is None:
                    if found_candidate:
                        print("  WARNING: No compatible varlen synapse-node cache found")
                    else:
                        print(f"  WARNING: Varlen synapse labels not found at {preferred_path}")
                    print("  Run: python scripts/precompute_morpho_cache.py --task 5 --force")
            else:
                # Fixed-K FPS mode.
                from .synapse_density import extract_fps_positions
                swc_dir = cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
                k = cfg.k_branches if cfg.use_branch_tokens else cfg.k_nodes
                fps_pos = extract_fps_positions(
                    list(conn_target.neuron_ids), swc_dir, k_nodes=k,
                    cache_dir=cache_dir)
                self._synapse_node_cache = build_synapse_node_labels(
                    list(conn_target.neuron_ids), fps_pos, k_nodes=k,
                    cache_dir=cache_dir)
            if self._synapse_node_cache is not None:
                n_pairs = len(self._synapse_node_cache["pair_keys"])
                n_entries = len(self._synapse_node_cache["pre_node_idx"])
                print(f"  Synapse node labels: {n_pairs:,} pairs, "
                      f"{n_entries:,} synapse-node entries")
        except Exception as e:
            print(f"  WARNING: Synapse node labels not loaded ({e})")
            import traceback; traceback.print_exc()
            self._synapse_node_cache = None
            self._synapse_node_query_index_map = None

    def _eval_seed(self, split: str, offset: int = 0) -> int:
        """Stable per-split seed for deterministic evaluation sampling."""
        base = int(self.cfg.random_seed)
        split_offset = 10_001 if split == "train" else 20_001
        return base + split_offset + int(offset)

    def _sample_eval_pairs(
        self,
        split: str,
        n_pos: Optional[int] = None,
        n_neg: Optional[int] = None,
        offset: int = 0,
        hard_negative_frac: Optional[float] = None,
        exclude_weak_neg: bool = False,
    ):
        """Sample deterministic eval pairs without mutating training RNG."""
        n_pos = self.cfg.eval_n_pos if n_pos is None else n_pos
        n_neg = self.cfg.eval_n_neg if n_neg is None else n_neg
        seed = self._eval_seed(split, offset)
        if hard_negative_frac is None and not exclude_weak_neg and hasattr(self.conn_target, "sample_batch_seeded"):
            return self.conn_target.sample_batch_seeded(
                seed, n_pos, n_neg, device=self.device, split=split,
            )[:4]
        return self._sample_eval_pairs_custom(
            split=split,
            n_pos=n_pos,
            n_neg=n_neg,
            seed=seed,
            hard_negative_frac=hard_negative_frac,
            exclude_weak_neg=exclude_weak_neg,
        )

    def _sample_eval_pairs_custom(
        self,
        split: str,
        n_pos: int,
        n_neg: int,
        seed: int,
        hard_negative_frac: Optional[float] = None,
        exclude_weak_neg: bool = False,
    ):
        """Deterministic eval pair sampling with custom negative controls."""
        conn = self.conn_target
        rng = np.random.default_rng(seed)

        if split == "train":
            pool = conn.train_pairs
        elif split == "test":
            pool = conn.test_pairs
        else:
            pool = conn.pos_pairs

        n_pos = min(n_pos, len(pool)) if pool else 0
        if n_pos > 0:
            idx = rng.choice(len(pool), size=n_pos, replace=True)
            pos = [pool[int(i)] for i in np.asarray(idx).reshape(-1)]
            pos_src = torch.tensor([p[0] for p in pos], dtype=torch.long, device=self.device)
            pos_tgt = torch.tensor([p[1] for p in pos], dtype=torch.long, device=self.device)
        else:
            pos_src = torch.zeros(0, dtype=torch.long, device=self.device)
            pos_tgt = torch.zeros(0, dtype=torch.long, device=self.device)

        partition_indices = None
        partition_indices_set = None
        if split is not None and getattr(conn, "_train_neuron_indices", None) is not None:
            if split == "train":
                partition_indices = conn._train_neuron_indices
                partition_indices_set = set(partition_indices.tolist())
            elif split == "test" and getattr(conn, "_test_neuron_indices", None) is not None:
                partition_indices = conn._test_neuron_indices
                partition_indices_set = set(partition_indices.tolist())

        effective_hard_frac = conn.hard_negative_frac if hard_negative_frac is None else hard_negative_frac
        effective_hard_frac = float(np.clip(effective_hard_frac, 0.0, 1.0))
        n_hard = int(n_neg * effective_hard_frac) if (
            n_neg > 0 and getattr(conn, "_knn_indices", None) is not None
        ) else 0
        n_random = max(0, n_neg - n_hard)

        weak_set = None
        if exclude_weak_neg:
            self._ensure_weak_pairs_loaded()
            weak_pairs = getattr(self, "_weak_pairs", None)
            if weak_pairs is not None and len(weak_pairs) > 0:
                weak_set = set(map(tuple, np.asarray(weak_pairs, dtype=np.int64)))

        directed = getattr(conn, "directed", False)

        def _filter_keep(pairs, n_keep):
            keep = []
            for p in pairs:
                pair = (int(p[0]), int(p[1]))
                if weak_set is not None and pair in weak_set:
                    continue
                keep.append(pair)
                if len(keep) >= n_keep:
                    break
            return keep

        neg = []
        if n_random > 0:
            attempts = 0
            while len(neg) < n_random and attempts < 8:
                need = n_random - len(neg)
                cand = conn._rejection_sample_negatives(
                    max(need * 4, need, 256), rng, partition_indices=partition_indices,
                )
                neg.extend(_filter_keep(cand, need))
                attempts += 1
        if n_hard > 0:
            hard = []
            attempts = 0
            while len(hard) < n_hard and attempts < 8:
                need = n_hard - len(hard)
                cand = conn._sample_hard_negatives(
                    max(need * 4, need, 256), rng,
                    partition_indices_set=partition_indices_set,
                )
                hard.extend(_filter_keep(cand, need))
                attempts += 1
            neg.extend(hard)

        if neg:
            if not directed:
                neg = [(min(i, j), max(i, j)) for i, j in neg]
            neg_src = torch.tensor([p[0] for p in neg], dtype=torch.long, device=self.device)
            neg_tgt = torch.tensor([p[1] for p in neg], dtype=torch.long, device=self.device)
        else:
            neg_src = torch.zeros(0, dtype=torch.long, device=self.device)
            neg_tgt = torch.zeros(0, dtype=torch.long, device=self.device)

        return pos_src, pos_tgt, neg_src, neg_tgt

    def _select_deterministic_subset(
        self,
        indices: torch.Tensor,
        n_keep: int,
        seed: int,
    ) -> torch.Tensor:
        """Select a deterministic subset of indices using a fixed numpy seed."""
        if len(indices) <= n_keep:
            return indices
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(indices), size=n_keep, replace=False))
        chosen_t = torch.from_numpy(chosen).to(indices.device)
        return indices[chosen_t]

    def _map_synapse_node_query_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Map dataset indices into the synapse-node cache index space."""
        idx_cpu = indices.cpu()
        if self._synapse_node_query_index_map is None:
            return idx_cpu
        return self._synapse_node_query_index_map[idx_cpu]

    def _synapse_node_label_k(self) -> int:
        """Token count to request from the synapse-node cache for scorer loss."""
        cfg = self.cfg
        if cfg.variable_length_branches:
            return cfg.varlen_max_k if cfg.varlen_max_k > 0 else cfg.max_branch_segments
        return cfg.k_branches if cfg.use_branch_tokens else cfg.k_nodes

    def _lookup_synapse_node_labels_for_pairs(
        self,
        src_global: torch.Tensor,
        tgt_global: torch.Tensor,
        *,
        min_syn: int = 1,
        max_pairs: int = 0,
        k_lookup: Optional[int] = None,
    ) -> _SynapseLabelLookup:
        """Lookup synapse-node labels for positive pairs.

        The returned labels remain aligned to the queried pair order. Callers
        can either select all supervised pairs with ``selected_labels`` or slice
        into a streaming group with ``slice_selected_labels``.
        """
        if self._synapse_node_cache is None or len(src_global) == 0:
            return _SynapseLabelLookup()

        from .synapse_node_labels import lookup_pair_node_labels

        if k_lookup is None:
            k_lookup = self._synapse_node_label_k()
        syn_src_idx = self._map_synapse_node_query_indices(src_global)
        syn_tgt_idx = self._map_synapse_node_query_indices(tgt_global)
        pre_labels, post_labels, has_data = lookup_pair_node_labels(
            self._synapse_node_cache, syn_src_idx, syn_tgt_idx, K=k_lookup)

        if min_syn > 1 and has_data.any():
            syn_count = pre_labels.sum(dim=1) + post_labels.sum(dim=1)
            has_data = has_data & (syn_count >= min_syn).cpu()

        pair_mask = has_data.to(self.device)
        pair_mask = _subsample_mask(pair_mask, max_pairs)
        return _SynapseLabelLookup(
            pre_labels=pre_labels,
            post_labels=post_labels,
            pair_mask=pair_mask,
        )

    def _slice_batch(self, start: int, end: int) -> dict:
        """Build a batch by directly slicing dataset tensors (no DataLoader).

        For variable-length datasets, delegates to _build_batch_varlen which
        pads to max-in-batch K. Contiguous slices on length-sorted data give
        natural length bucketing (similar lengths → minimal padding).
        """
        ds = self.dataset

        # Variable-length: pad-to-max-in-batch via _build_batch_varlen.
        if ds.is_varlen:
            from .visualization import _build_batch_varlen
            return _build_batch_varlen(ds, range(start, end), self.device)

        dev = self.device
        batch = {
            "node_features": ds.node_features[start:end].to(dev),
            "node_mask": ds.node_mask[start:end].to(dev),
            "cable_length": ds.cable_lengths[start:end].to(dev),
            "neuroblast_id": ds.neuroblast_ids[start:end].to(dev),
            "nt_probs": ds.nt_probs[start:end].to(dev),
            "soma_position": ds.soma_positions[start:end].to(dev),
        }
        if ds.path_depths is not None:
            batch["path_depths"] = ds.path_depths[start:end].to(dev)
        if ds.path_child_indices is not None:
            batch["path_child_indices"] = ds.path_child_indices[start:end].to(dev)

        if ds.flow_ids is not None:
            batch["flow_id"] = ds.flow_ids[start:end].to(dev)
        if ds.connectivity_tags is not None:
            batch["connectivity_tags"] = ds.connectivity_tags[start:end].to(dev)
        if ds.morpho_features is not None:
            batch["morpho_summary"] = ds.morpho_features[start:end].to(dev)
        return batch

    def _eval_compile_guard(self):
        """Use eager eval blocks when available; otherwise fall back to no-op.

        This makes eval robust to mixed-code launches where trainer.py expects
        the helper but model.py on the node is from an older checkout.
        """
        guard = getattr(self.model, "eager_blocks_for_eval", None)
        if guard is None:
            return nullcontext()
        return guard()

    def _record_coverage(self, subset_idx: torch.Tensor,
                         pos_src_g: torch.Tensor,
                         pos_tgt_g: torch.Tensor) -> dict:
        """Track rolling train-graph coverage over recent epochs."""
        subset_cpu = subset_idx.detach().cpu().long().unique(sorted=True)
        self._recent_subset_neurons.append(subset_cpu)

        if len(pos_src_g) > 0:
            src_cpu = pos_src_g.detach().cpu().long()
            tgt_cpu = pos_tgt_g.detach().cpu().long()
            if getattr(self.conn_target, "directed", False):
                keys = torch.stack([src_cpu, tgt_cpu], dim=1).unique(dim=0)
            else:
                lo = torch.minimum(src_cpu, tgt_cpu)
                hi = torch.maximum(src_cpu, tgt_cpu)
                keys = torch.stack([lo, hi], dim=1).unique(dim=0)
        else:
            keys = torch.zeros((0, 2), dtype=torch.long)
        self._recent_pos_pair_keys.append(keys)

        if self._recent_subset_neurons:
            neuron_union = torch.unique(torch.cat(list(self._recent_subset_neurons)))
            neuron_cov = float(len(neuron_union) / max(self._n_train_neurons, 1))
        else:
            neuron_cov = 0.0

        if self._recent_pos_pair_keys:
            non_empty = [k for k in self._recent_pos_pair_keys if len(k) > 0]
            if non_empty:
                pos_union = torch.cat(non_empty, dim=0).unique(dim=0)
                pos_cov = float(len(pos_union) / max(self._n_train_pos_pairs, 1))
            else:
                pos_cov = 0.0
        else:
            pos_cov = 0.0

        return {
            "subset_unique_neurons": int(len(subset_cpu)),
            "rolling_neuron_coverage": neuron_cov,
            "rolling_pos_pair_coverage": pos_cov,
            "coverage_window_epochs": int(self._coverage_window),
        }

    def _cross_attn_needs_positions(self) -> bool:
        """Whether the cross-attention scorer needs token positions."""
        return bool(
            self.model.cross_scorer is not None
            and self.cfg.cross_attn_proximity_sampling
        )

    def _build_cross_attn_positions_for_indices(
        self,
        indices: torch.Tensor,
        max_tokens: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Build a padded (N, K, 3) position tensor matching encoded rows."""
        if len(indices) == 0:
            K = int(max_tokens or 0)
            return torch.empty(0, K, 3, dtype=torch.float32, device=self.device)

        idx_cpu = indices.detach().cpu()
        K_target = int(max_tokens) if max_tokens is not None and max_tokens > 0 else None

        if (getattr(self.dataset, "node_features", None) is not None
                and self.dataset.node_features.shape[1] > 0
                and self.dataset.node_features.shape[-1] >= 18):
            pos = self.dataset.node_features[idx_cpu, :, 15:18].to(dtype=torch.float32)
            if K_target is not None:
                if pos.shape[1] > K_target:
                    pos = pos[:, :K_target]
                elif pos.shape[1] < K_target:
                    pad = torch.zeros(
                        pos.shape[0], K_target - pos.shape[1], 3,
                        dtype=pos.dtype, device=pos.device,
                    )
                    pos = torch.cat([pos, pad], dim=1)
            return pos.to(self.device, non_blocking=True)

        varlen_features = getattr(self.dataset, "_varlen_node_features", None)
        if (varlen_features is None or len(varlen_features) == 0
                or varlen_features[0].shape[-1] < 18):
            return None

        idx_list = idx_cpu.tolist()
        if K_target is None:
            K_target = max(varlen_features[int(i)].shape[0] for i in idx_list)
        pos = torch.zeros(len(idx_list), K_target, 3, dtype=torch.float32)
        for row, idx in enumerate(idx_list):
            nf = varlen_features[int(idx)]
            L = min(int(nf.shape[0]), K_target)
            if L > 0:
                pos[row, :L] = nf[:L, 15:18].to(dtype=torch.float32)
        return pos.to(self.device, non_blocking=True)

    def _set_cross_attn_positions_for_indices(
        self,
        indices: torch.Tensor,
        max_tokens: Optional[int] = None,
    ) -> bool:
        """Attach scorer positions in the same row order as hidden_states."""
        if self.model.cross_scorer is None:
            return False
        positions = self._build_cross_attn_positions_for_indices(
            indices, max_tokens=max_tokens)
        self.model.cross_scorer._node_positions = positions
        return positions is not None

    def _encode_all(self):
        """Encode all neurons without gradient.

        Uses a larger batch size than training since no gradient storage
        is needed (~3x less memory per batch).

        Returns:
            If hybrid_cross_scorer: (embeddings, hidden_states, node_mask) tuple.
            If cross_attention_scorer: (hidden_states, node_mask) tuple.
            Else: (M, embedding_dim) float tensor.
        """
        M = len(self.dataset)
        if self.cfg.use_branch_tokens:
            if self.cfg.variable_length_branches:
                if getattr(self.dataset, "node_mask", None) is not None:
                    K = int(self.dataset.node_mask.shape[1])
                else:
                    K = (self.cfg.varlen_max_k if self.cfg.varlen_max_k > 0
                         else self.cfg.max_branch_segments)
            else:
                K = self.cfg.k_branches
        else:
            K = self.cfg.k_nodes

        self.model.eval()
        use_summary_slots = self.cfg.learned_summary_slots > 0
        if use_summary_slots:
            conn_shape = (self.cfg.learned_summary_slots, self.cfg.d_model)
        else:
            conn_shape = (self.cfg.embedding_dim,)

        if self.cfg.cross_attention_scorer:
            D = self.cfg.d_model
            score_k = 0
            if self.model.cross_scorer is not None:
                score_k = max(0, int(getattr(self.model.cross_scorer, "score_k", 0)))
            K_store = score_k if score_k > 0 else max(int(K), 1)
            hidden_dtype = torch.float16
            all_hidden = torch.empty(M, K_store, D, device="cpu", dtype=hidden_dtype)
            all_mask = torch.empty(M, K_store, device="cpu", dtype=torch.bool)

            if self.cfg.hybrid_cross_scorer:
                all_emb = torch.empty((M, *conn_shape), device="cpu", dtype=torch.float32)

            bs = self.cfg.batch_size * 4  # larger batches for no-grad eval
            with self._eval_compile_guard():
                with torch.inference_mode():
                    for start in range(0, M, bs):
                        batch = self._slice_batch(start, min(start + bs, M))
                        if self.use_amp:
                            with torch.amp.autocast("cuda"):
                                emb, hidden = self.model.encode(batch)
                        else:
                            emb, hidden = self.model.encode(batch)
                        conn_repr = self.model._last_conn_repr
                        mask_out = batch["node_mask"]
                        if score_k > 0:
                            hidden, mask_out, _ = self.model.cross_scorer._select_scoring_tokens(
                                hidden, mask_out)
                        hidden_cpu = hidden.detach().to("cpu", dtype=hidden_dtype)
                        mask_cpu = mask_out.detach().to("cpu")
                        k_chunk = hidden_cpu.shape[1]
                        if k_chunk < K_store:
                            pad_hidden = torch.zeros(
                                hidden_cpu.shape[0], K_store - k_chunk, D,
                                dtype=hidden_dtype, device="cpu")
                            pad_mask = torch.zeros(
                                mask_cpu.shape[0], K_store - k_chunk,
                                dtype=torch.bool, device="cpu")
                            hidden_cpu = torch.cat([hidden_cpu, pad_hidden], dim=1)
                            mask_cpu = torch.cat([mask_cpu, pad_mask], dim=1)
                        elif k_chunk > K_store:
                            hidden_cpu = hidden_cpu[:, :K_store]
                            mask_cpu = mask_cpu[:, :K_store]
                        end = start + hidden.shape[0]
                        all_hidden[start:end] = hidden_cpu
                        all_mask[start:end] = mask_cpu
                        if self.cfg.hybrid_cross_scorer:
                            all_emb[start:end] = conn_repr.detach().to("cpu", dtype=torch.float32)
                        del batch, emb, hidden, conn_repr, mask_out, hidden_cpu, mask_cpu
            self.model.train()
            if self.cfg.hybrid_cross_scorer:
                return all_emb, all_hidden, all_mask
            return all_hidden, all_mask

        all_emb = torch.empty((M, *conn_shape), device=self.device, dtype=torch.float32)

        bs = self.cfg.batch_size * 4  # larger batches for no-grad eval
        with torch.no_grad():
            for start in range(0, M, bs):
                batch = self._slice_batch(start, min(start + bs, M))
                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        emb, _ = self.model.encode(batch)
                else:
                    emb, _ = self.model.encode(batch)
                conn_repr = self.model._last_conn_repr
                end = start + emb.shape[0]
                all_emb[start:end] = conn_repr.float()
        self.model.train()
        return all_emb

    def _varlen_chunk_token_budget(self, chunk_size: int) -> int:
        """Return the token budget used for adaptive varlen chunking."""
        if self.cfg.varlen_chunk_token_budget > 0:
            return int(self.cfg.varlen_chunk_token_budget)
        return int(chunk_size) * 512

    @staticmethod
    def _trim_chunk_batch(batch: dict) -> dict:
        """Trim a batch to its chunk-local maximum valid sequence length."""
        chunk_mask = batch["node_mask"]
        max_valid = int(chunk_mask.sum(dim=1).max().item())
        if max_valid >= chunk_mask.shape[1]:
            return batch

        k_trim = max(max_valid, 1)
        trimmed = {}
        for k, v in batch.items():
            if not isinstance(v, torch.Tensor):
                trimmed[k] = v
            elif v.dim() == 3 and v.shape[1] == v.shape[2]:
                trimmed[k] = v[:, :k_trim, :k_trim].contiguous()
            elif v.dim() >= 2:
                trimmed[k] = v[:, :k_trim].contiguous()
            else:
                trimmed[k] = v
        return trimmed

    @staticmethod
    def _pad_and_unsort_seq_parts(parts, unsort_perm, pad_value=0):
        """Pad along sequence dim, concatenate, and unsort back to input order."""
        if not parts:
            return None
        max_k = max(p.shape[1] for p in parts)
        padded = []
        for p in parts:
            if p.shape[1] < max_k:
                pad_shape = list(p.shape)
                pad_shape[1] = max_k - p.shape[1]
                pad = p.new_full(pad_shape, pad_value)
                p = torch.cat([p, pad], dim=1)
            padded.append(p)
        return torch.cat(padded, dim=0)[unsort_perm]

    @staticmethod
    def _is_cuda_oom(exc: RuntimeError) -> bool:
        msg = str(exc).lower()
        return ("out of memory" in msg and "cuda" in msg)

    def _compute_cross_pair_losses(
        self,
        pair_batch: _PairScoringBatch,
        hidden_states: torch.Tensor,
        node_mask: torch.Tensor,
        conn_repr: Optional[torch.Tensor] = None,
    ) -> _PairLossResult:
        """Compute connectivity/syn-node losses for cross-attention scorers.

        This is intentionally a thin dispatch layer over the existing scorer
        methods. It centralizes architecture selection while preserving the
        old call semantics: callers still decide whether synapse labels exist,
        how they are filtered/subsampled, and whether arbor overlaps are
        available in the correct index space.
        """
        cfg = self.cfg
        zero = hidden_states.new_tensor(0.0)
        has_syn_supervision = (
            cfg.synapse_node_weight > 0
            and pair_batch.syn_pair_mask is not None
            and pair_batch.pre_labels is not None
            and pair_batch.post_labels is not None
        )

        if cfg.hybrid_cross_scorer:
            if self.model.hybrid_cross is None:
                raise RuntimeError(
                    "hybrid_cross_scorer=True but model.hybrid_cross is None")
            if conn_repr is None:
                raise RuntimeError(
                    "hybrid_cross_scorer requires conn_repr for pair losses")

            if has_syn_supervision:
                conn_loss, syn_node_loss = (
                    self.model.hybrid_cross.loss_with_cross_synapse(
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
                )
            else:
                conn_loss = self.model.hybrid_cross.loss(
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
                syn_node_loss = zero
            return _PairLossResult(conn_loss, syn_node_loss)

        if self.model.cross_scorer is None:
            raise RuntimeError(
                "cross_attention_scorer=True but model.cross_scorer is None")

        if has_syn_supervision:
            conn_loss, syn_node_loss = self.model.cross_scorer.conn_loss_with_synapse(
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
            conn_loss = self.model.cross_scorer.conn_loss(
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
            syn_node_loss = zero
        return _PairLossResult(conn_loss, syn_node_loss)

    def _cross_attn_should_stream_training(
        self,
        eff_conn_weight: float,
    ) -> bool:
        """Whether to stream connectivity training over pair groups.

        This is gated behind an explicit config flag and only enabled for
        connectivity-only cross/hybrid runs, where it materially reduces
        peak graph size without changing the objective. Wide hybrid-cross
        runs auto-enable streaming even if an older sweep config omitted
        the explicit flag.
        """
        cfg = self.cfg
        if eff_conn_weight <= 0:
            return False
        if self.model.cross_scorer is None:
            return False
        if cfg.stream_cross_attn_training:
            return True
        return bool(
            cfg.hybrid_cross_scorer
            and (
                cfg.d_model >= 256
                or cfg.cross_attn_proximity_sampling
                or cfg.synapse_ranking_weight > 0
            )
        )

    def _build_streaming_pair_groups(
        self,
        src_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
        max_neurons: int,
        max_pairs: int,
    ) -> tuple:
        """Order pairs and split into streamed training groups.

        Each group is a contiguous prefix of the permuted pairs that respects
        the unique-neuron cap and optional pair-count cap. Pairs are shuffled
        and then bucketed by their higher-frequency endpoint, reducing repeated
        per-neuron encoder work without changing the set of supervised pairs
        or loss weights.
        """
        n_pairs = len(src_idx)
        if n_pairs == 0:
            empty = torch.empty(0, dtype=torch.long, device=src_idx.device)
            return empty, [], {
                "mode_endpoint": 1.0,
                "n_groups": 0.0,
                "mean_pairs_per_group": 0.0,
                "max_pairs_per_group": 0.0,
                "mean_unique_neurons_per_group": 0.0,
                "max_unique_neurons_per_group": 0.0,
                "encoded_neuron_reuse": 0.0,
                "pairs_per_encoded_neuron": 0.0,
            }

        base_perm = torch.randperm(n_pairs, device=src_idx.device)
        base_src = src_idx[base_perm].detach().cpu().tolist()
        base_tgt = tgt_idx[base_perm].detach().cpu().tolist()

        endpoint_counts = {}
        for src, tgt in zip(base_src, base_tgt):
            endpoint_counts[src] = endpoint_counts.get(src, 0) + 1
            endpoint_counts[tgt] = endpoint_counts.get(tgt, 0) + 1

        buckets = {}
        bucket_order = []
        for pos, (src, tgt) in enumerate(zip(base_src, base_tgt)):
            # Use the more frequent endpoint as the bucket key. Ties keep
            # source-side anchoring for directed-pair locality.
            anchor = src if endpoint_counts[src] >= endpoint_counts[tgt] else tgt
            if anchor not in buckets:
                buckets[anchor] = []
                bucket_order.append(anchor)
            buckets[anchor].append(pos)
        ordered_positions = [
            pos
            for anchor in bucket_order
            for pos in buckets[anchor]
        ]

        order_cpu = torch.tensor(
            ordered_positions,
            dtype=torch.long,
            device=src_idx.device,
        )
        perm = base_perm[order_cpu]
        src_perm = [base_src[i] for i in ordered_positions]
        tgt_perm = [base_tgt[i] for i in ordered_positions]

        groups = []
        start = 0
        while start < n_pairs:
            seen = set()
            end = start
            while end < n_pairs:
                if max_pairs > 0 and (end - start) >= max_pairs:
                    break
                src = src_perm[end]
                tgt = tgt_perm[end]
                if max_neurons > 0:
                    new_seen = seen | {src, tgt}
                    if len(new_seen) > max_neurons:
                        if end == start:
                            end += 1
                        break
                    seen = new_seen
                end += 1
            groups.append((start, end))
            start = end

        pair_counts = [end - start for start, end in groups]
        unique_counts = [
            len(set(src_perm[start:end]) | set(tgt_perm[start:end]))
            for start, end in groups
        ]
        encoded_neuron_total = float(sum(unique_counts))
        unique_total = float(len(set(src_perm) | set(tgt_perm)))
        stats = {
            "mode_endpoint": 1.0,
            "n_groups": float(len(groups)),
            "mean_pairs_per_group": float(np.mean(pair_counts)) if pair_counts else 0.0,
            "max_pairs_per_group": float(max(pair_counts)) if pair_counts else 0.0,
            "mean_unique_neurons_per_group": (
                float(np.mean(unique_counts)) if unique_counts else 0.0
            ),
            "max_unique_neurons_per_group": (
                float(max(unique_counts)) if unique_counts else 0.0
            ),
            "encoded_neuron_reuse": (
                encoded_neuron_total / unique_total if unique_total > 0 else 0.0
            ),
            "pairs_per_encoded_neuron": (
                float(n_pairs) / encoded_neuron_total
                if encoded_neuron_total > 0 else 0.0
            ),
        }
        return perm, groups, stats

    def _stream_cross_attention_conn_backward(
        self,
        subset_idx: torch.Tensor,
        pos_src_l: torch.Tensor,
        pos_tgt_l: torch.Tensor,
        neg_src_l: torch.Tensor,
        neg_tgt_l: torch.Tensor,
        pos_weights: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Backprop connectivity / syn losses over pair groups.

        This avoids keeping one giant encoder graph alive for the full
        conn_subset_size. Each group re-encodes only the neurons referenced by
        that group's pairs, computes a weighted fraction of the total loss, and
        backprops immediately.
        """
        cfg = self.cfg
        device = self.device

        n_pos = len(pos_src_l)
        n_neg = len(neg_src_l)
        total_pairs = max(n_pos + n_neg, 1)

        all_src = torch.cat([pos_src_l, neg_src_l], dim=0)
        all_tgt = torch.cat([pos_tgt_l, neg_tgt_l], dim=0)
        all_is_pos = torch.cat([
            torch.ones(n_pos, dtype=torch.bool, device=device),
            torch.zeros(n_neg, dtype=torch.bool, device=device),
        ], dim=0)
        pos_order = torch.cat([
            torch.arange(n_pos, device=device),
            torch.full((n_neg,), -1, dtype=torch.long, device=device),
        ], dim=0)
        neg_order = torch.cat([
            torch.full((n_pos,), -1, dtype=torch.long, device=device),
            torch.arange(n_neg, device=device),
        ], dim=0)

        perm, groups, stream_stats = self._build_streaming_pair_groups(
            all_src, all_tgt,
            max_neurons=max(0, int(cfg.cross_attn_group_max_neurons)),
            max_pairs=max(0, int(cfg.cross_attn_group_max_pairs)),
        )
        self._last_stream_stats = stream_stats
        if not getattr(self, "_logged_stream_grouping", False):
            self._logged_stream_grouping = True
            print(
                "    Stream grouping: "
                f"groups={int(stream_stats['n_groups'])} "
                f"pairs/group={stream_stats['mean_pairs_per_group']:.1f} "
                f"unique/group={stream_stats['mean_unique_neurons_per_group']:.1f} "
                f"reuse={stream_stats['encoded_neuron_reuse']:.2f}x"
            )
        all_src = all_src[perm]
        all_tgt = all_tgt[perm]
        all_is_pos = all_is_pos[perm]
        pos_order = pos_order[perm]
        neg_order = neg_order[perm]

        syn_pair_mask_full = None
        syn_lookup = _SynapseLabelLookup()
        total_syn_denom = 0.0
        rank_pre_labels = None
        rank_post_labels = None
        rank_pair_mask_full = None
        total_rank_pairs = 0.0
        subset_lengths = None
        score_k = cfg.cross_attn_score_k if cfg.cross_attn_score_k > 0 else None
        if getattr(self.dataset, "seq_lengths", None) is not None:
            subset_lengths = self.dataset.seq_lengths[subset_idx.detach().cpu()].to(device)
        elif getattr(self.dataset, "node_mask", None) is not None:
            subset_lengths = self.dataset.node_mask[subset_idx.detach().cpu()].sum(dim=1).to(device)
        else:
            subset_lengths = torch.full(
                (len(subset_idx),),
                cfg.varlen_max_k if cfg.varlen_max_k > 0 else cfg.k_nodes,
                dtype=torch.long,
                device=device,
            )
        if cfg.synapse_node_weight > 0 and self._synapse_node_cache is not None and n_pos > 0:
            syn_lookup = self._lookup_synapse_node_labels_for_pairs(
                subset_idx[pos_src_l],
                subset_idx[pos_tgt_l],
                min_syn=1,
                max_pairs=cfg.synapse_node_train_max_pairs,
            )
            syn_pair_mask_full = syn_lookup.pair_mask

            if getattr(cfg, "synapse_node_loss_type", "bce") == "soft_distribution":
                total_syn_denom = float(syn_pair_mask_full.sum().item() * 2)
            else:
                sel_src_counts = subset_lengths[pos_src_l]
                sel_tgt_counts = subset_lengths[pos_tgt_l]
                if score_k is not None:
                    sel_src_counts = torch.minimum(
                        sel_src_counts, torch.full_like(sel_src_counts, score_k))
                    sel_tgt_counts = torch.minimum(
                        sel_tgt_counts, torch.full_like(sel_tgt_counts, score_k))
                total_syn_denom = float(
                    (sel_src_counts[syn_pair_mask_full] + sel_tgt_counts[syn_pair_mask_full])
                    .sum().item()
                )

        if (cfg.synapse_ranking_weight > 0
                and self.model.cross_scorer is not None
                and self._synapse_node_cache is not None
                and n_pos > 0):
            from .synapse_node_labels import lookup_pair_node_labels
            K_label = cfg.varlen_max_k if cfg.varlen_max_k > 0 else cfg.max_branch_segments
            syn_src_idx = self._map_synapse_node_query_indices(subset_idx[pos_src_l])
            syn_tgt_idx = self._map_synapse_node_query_indices(subset_idx[pos_tgt_l])
            rank_pre_labels, rank_post_labels, rank_has_data = lookup_pair_node_labels(
                self._synapse_node_cache, syn_src_idx, syn_tgt_idx, K=K_label)
            rank_pair_mask_full = rank_has_data.to(device)
            total_rank_pairs = float(rank_pair_mask_full.sum().item())

        conn_loss_accum = 0.0
        syn_loss_numer_accum = 0.0
        rank_loss_numer_accum = 0.0
        pair_weighted_syn = (
            getattr(cfg, "synapse_node_loss_type", "bce") == "soft_distribution"
        )

        amp_ctx = torch.amp.autocast("cuda") if self.use_amp else nullcontext()
        for start, end in groups:
            grp_src = all_src[start:end]
            grp_tgt = all_tgt[start:end]
            grp_is_pos = all_is_pos[start:end]
            grp_pos_order = pos_order[start:end]
            grp_neg_order = neg_order[start:end]

            unique_local = torch.unique(torch.cat([grp_src, grp_tgt], dim=0))
            node_map = torch.full((len(subset_idx),), -1, dtype=torch.long, device=device)
            node_map[unique_local] = torch.arange(len(unique_local), device=device)
            grp_pos_src = node_map[grp_src[grp_is_pos]]
            grp_pos_tgt = node_map[grp_tgt[grp_is_pos]]
            grp_neg_src = node_map[grp_src[~grp_is_pos]]
            grp_neg_tgt = node_map[grp_tgt[~grp_is_pos]]
            grp_pos_weights = None
            if pos_weights is not None and grp_is_pos.any():
                grp_pos_weights = pos_weights[grp_pos_order[grp_is_pos]]

            token_budget = self._varlen_chunk_token_budget(
                min(self.cfg.batch_size, max(len(unique_local), 1)))
            with amp_ctx:
                if cfg.hybrid_cross_scorer:
                    h_grp, m_grp, conn_grp = self._encode_hidden_conn_subset(
                        subset_idx[unique_local],
                        token_budget=token_budget,
                        require_grad=True,
                    )
                else:
                    h_grp, m_grp = self._encode_hidden_subset(
                        subset_idx[unique_local],
                        token_budget=token_budget,
                        require_grad=True,
                    )
                    conn_grp = None

                if self._cross_attn_needs_positions():
                    self._set_cross_attn_positions_for_indices(
                        subset_idx[unique_local],
                        max_tokens=h_grp.shape[1],
                    )
                    if not getattr(self, '_logged_spatial', False):
                        self._logged_spatial = True
                        has_pos = self.model.cross_scorer._node_positions is not None
                        if has_pos:
                            pos_shape = self.model.cross_scorer._node_positions.shape
                            print(
                                "    Cross-attn positions: LOADED "
                                f"(shape={pos_shape}; streaming=True; "
                                f"proximity_sampling={cfg.cross_attn_proximity_sampling})"
                            )
                        else:
                            print("    Cross-attn positions: UNAVAILABLE (no segment positions)")

                grp_arbor_pos = None
                grp_arbor_neg = None
                if cfg.concat_arbor_overlap:
                    # Recover GLOBAL neuron indices for arbor lookup —
                    # subset_idx maps subset-local 0..S-1 back to the
                    # full neuron list. grp_*_src/tgt above are
                    # ``unique_local``-local; map twice: through
                    # node_map and subset_idx.
                    grp_pos_src_g = subset_idx[unique_local[grp_pos_src]]
                    grp_pos_tgt_g = subset_idx[unique_local[grp_pos_tgt]]
                    grp_neg_src_g = subset_idx[unique_local[grp_neg_src]]
                    grp_neg_tgt_g = subset_idx[unique_local[grp_neg_tgt]]
                    grp_arbor_pos = self._arbor_overlap_for_pairs(
                        grp_pos_src_g, grp_pos_tgt_g)
                    grp_arbor_neg = self._arbor_overlap_for_pairs(
                        grp_neg_src_g, grp_neg_tgt_g)

                grp_syn_mask = None
                grp_pre_labels = None
                grp_post_labels = None
                if (cfg.synapse_node_weight > 0
                        and syn_pair_mask_full is not None
                        and grp_is_pos.any()):
                    grp_global_pos = grp_pos_order[grp_is_pos]
                    grp_syn_mask, grp_pre_labels, grp_post_labels = (
                        syn_lookup.slice_selected_labels(grp_global_pos, device)
                    )

                pair_losses = self._compute_cross_pair_losses(
                    _PairScoringBatch(
                        pos_src=grp_pos_src,
                        pos_tgt=grp_pos_tgt,
                        neg_src=grp_neg_src,
                        neg_tgt=grp_neg_tgt,
                        pos_weights=grp_pos_weights,
                        syn_pair_mask=grp_syn_mask,
                        pre_labels=grp_pre_labels,
                        post_labels=grp_post_labels,
                        arbor_overlap_pos=grp_arbor_pos,
                        arbor_overlap_neg=grp_arbor_neg,
                    ),
                    hidden_states=h_grp,
                    node_mask=m_grp,
                    conn_repr=conn_grp,
                )
                conn_group = pair_losses.conn_loss
                syn_group = pair_losses.syn_node_loss

                rank_group = torch.tensor(0.0, device=device)
                grp_rank_pairs = 0.0
                if rank_pair_mask_full is not None and grp_is_pos.any():
                    from .model import _synapse_ranking_loss
                    grp_global_pos = grp_pos_order[grp_is_pos]
                    grp_rank_mask = rank_pair_mask_full[grp_global_pos]
                    max_rank_pairs = int(getattr(cfg, "synapse_ranking_train_max_pairs", 0))
                    grp_rank_mask = _subsample_mask(grp_rank_mask, max_rank_pairs)
                    if grp_rank_mask.any():
                        grp_global_pos_cpu = grp_global_pos.detach().cpu()
                        grp_rank_mask_cpu = grp_rank_mask.detach().cpu()
                        rank_result = self.model.cross_scorer.score_pairs_with_marginals(
                            h_grp, m_grp,
                            grp_pos_src[grp_rank_mask],
                            grp_pos_tgt[grp_rank_mask],
                            return_selection=True,
                        )
                        _, pre_marg, post_marg = rank_result[:3]
                        src_sel_idx = rank_result[3]
                        tgt_sel_idx = rank_result[4]
                        src_sel_mask = rank_result[5]
                        tgt_sel_mask = rank_result[6]

                        grp_rank_pre = rank_pre_labels[grp_global_pos_cpu][grp_rank_mask_cpu].to(device)
                        grp_rank_post = rank_post_labels[grp_global_pos_cpu][grp_rank_mask_cpu].to(device)
                        grp_rank_pre, grp_rank_pre_mask = self.model.cross_scorer._gather_label_tokens(
                            grp_rank_pre, src_sel_idx, src_sel_mask)
                        grp_rank_post, grp_rank_post_mask = self.model.cross_scorer._gather_label_tokens(
                            grp_rank_post, tgt_sel_idx, tgt_sel_mask)

                        k_pre = min(pre_marg.shape[1], grp_rank_pre.shape[1])
                        pre_out = _synapse_ranking_loss(
                            pre_marg[:, :k_pre],
                            grp_rank_pre[:, :k_pre],
                            grp_rank_pre_mask[:, :k_pre] if grp_rank_pre_mask is not None
                            else torch.ones_like(grp_rank_pre[:, :k_pre], dtype=torch.bool),
                            margin=cfg.synapse_ranking_margin,
                        )
                        k_post = min(post_marg.shape[1], grp_rank_post.shape[1])
                        post_out = _synapse_ranking_loss(
                            post_marg[:, :k_post],
                            grp_rank_post[:, :k_post],
                            grp_rank_post_mask[:, :k_post] if grp_rank_post_mask is not None
                            else torch.ones_like(grp_rank_post[:, :k_post], dtype=torch.bool),
                            margin=cfg.synapse_ranking_margin,
                        )
                        pre_w = float(getattr(cfg, "synapse_ranking_pre_weight", 1.0))
                        post_w = float(getattr(cfg, "synapse_ranking_post_weight", 1.0))
                        rank_group = (
                            pre_out * pre_w + post_out * post_w
                        ) / max(pre_w + post_w, 1e-8)
                        grp_rank_pairs = float(grp_rank_mask.sum().item())

            pair_frac = float((end - start) / total_pairs)
            group_total = cfg.conn_weight * conn_group * pair_frac
            conn_loss_accum += float(conn_group.detach().item() * (end - start))

            if cfg.synapse_node_weight > 0 and syn_pair_mask_full is not None and grp_is_pos.any():
                grp_global_pos = grp_pos_order[grp_is_pos]
                grp_label_idx = grp_global_pos[syn_pair_mask_full[grp_global_pos]]
                if len(grp_label_idx) > 0 and total_syn_denom > 0:
                    if pair_weighted_syn:
                        grp_syn_denom = float(len(grp_label_idx) * 2)
                    else:
                        grp_src_counts = subset_lengths[pos_src_l[grp_label_idx]]
                        grp_tgt_counts = subset_lengths[pos_tgt_l[grp_label_idx]]
                        if score_k is not None:
                            grp_src_counts = torch.minimum(
                                grp_src_counts, torch.full_like(grp_src_counts, score_k))
                            grp_tgt_counts = torch.minimum(
                                grp_tgt_counts, torch.full_like(grp_tgt_counts, score_k))
                        grp_syn_denom = float((grp_src_counts + grp_tgt_counts).sum().item())
                    if grp_syn_denom > 0:
                        group_total = group_total + cfg.synapse_node_weight * syn_group * (grp_syn_denom / total_syn_denom)
                        syn_loss_numer_accum += float(syn_group.detach().item() * grp_syn_denom)

            if grp_rank_pairs > 0 and total_rank_pairs > 0:
                group_total = group_total + cfg.synapse_ranking_weight * rank_group * (grp_rank_pairs / total_rank_pairs)
                rank_loss_numer_accum += float(rank_group.detach().item() * grp_rank_pairs)

            if self.use_amp:
                self.scaler.scale(group_total).backward()
            else:
                group_total.backward()

        conn_loss_value = conn_loss_accum / total_pairs
        syn_loss_value = (syn_loss_numer_accum / total_syn_denom) if total_syn_denom > 0 else 0.0
        rank_loss_value = (rank_loss_numer_accum / total_rank_pairs) if total_rank_pairs > 0 else 0.0
        return (
            torch.tensor(conn_loss_value, device=device),
            torch.tensor(syn_loss_value, device=device),
            torch.tensor(rank_loss_value, device=device),
        )

    def _encode_hidden_subset(
        self,
        indices: torch.Tensor,
        token_budget: Optional[int] = None,
        require_grad: bool = True,
    ) -> tuple:
        """Encode a neuron subset to hidden states and node masks."""
        s = len(indices)
        if s == 0:
            empty_hidden = torch.empty(
                0, 0, self.cfg.d_model, device=self.device)
            empty_mask = torch.empty(0, 0, dtype=torch.bool, device=self.device)
            return empty_hidden, empty_mask

        base_chunk_size = min(self.cfg.batch_size, s)
        base_token_budget = (
            self._varlen_chunk_token_budget(base_chunk_size)
            if token_budget is None or token_budget <= 0
            else int(token_budget)
        )

        lengths = None
        if getattr(self.dataset, "seq_lengths", None) is not None:
            lengths = self.dataset.seq_lengths[indices.cpu()].to(self.device)
        elif getattr(self.dataset, "node_mask", None) is not None:
            lengths = self.dataset.node_mask[indices.cpu()].sum(dim=1).to(
                self.device)
        chunk_size = base_chunk_size
        token_budget = base_token_budget
        retry_count = 0
        max_oom_retries = 2

        while True:
            try:
                single_chunk_ok = s <= chunk_size
                if lengths is not None:
                    sorted_lengths = lengths.sort().values
                    single_bounds = _build_adaptive_chunk_bounds(
                        sorted_lengths,
                        chunk_size,
                        max_tokens=token_budget,
                    )
                    single_chunk_ok = len(single_bounds) == 1

                grad_ctx = nullcontext() if require_grad else torch.no_grad()
                amp_ctx = torch.amp.autocast("cuda") if self.use_amp else nullcontext()

                if single_chunk_ok:
                    batch = _build_batch(self.dataset, indices, self.device)
                    batch = self._trim_chunk_batch(batch)
                    with grad_ctx, amp_ctx:
                        return self.model.encode_hidden(batch)

                if lengths is None:
                    chunk_bounds = [
                        (start, min(start + chunk_size, s))
                        for start in range(0, s, chunk_size)
                    ]
                    sort_perm = None
                    sorted_indices = indices
                else:
                    sort_perm = lengths.argsort()
                    sorted_indices = indices[sort_perm]
                    sorted_lengths = lengths[sort_perm]
                    chunk_bounds = _build_adaptive_chunk_bounds(
                        sorted_lengths,
                        chunk_size,
                        max_tokens=token_budget,
                    )

                all_hidden = []
                all_masks = []

                with grad_ctx, amp_ctx:
                    for start, end in chunk_bounds:
                        chunk_idx = sorted_indices[start:end]
                        chunk_batch = _build_batch(self.dataset, chunk_idx, self.device)
                        chunk_batch = self._trim_chunk_batch(chunk_batch)
                        h_chunk, m_chunk = self.model.encode_hidden(chunk_batch)
                        all_hidden.append(h_chunk)
                        all_masks.append(m_chunk)

                if sort_perm is None:
                    unsort_perm = torch.arange(s, device=self.device)
                else:
                    unsort_perm = torch.empty_like(sort_perm)
                    unsort_perm[sort_perm] = torch.arange(s, device=sort_perm.device)

                hidden = self._pad_and_unsort_seq_parts(all_hidden, unsort_perm, pad_value=0)
                node_mask = self._pad_and_unsort_seq_parts(
                    all_masks, unsort_perm, pad_value=False)
                return hidden, node_mask
            except RuntimeError as exc:
                can_retry = (
                    self.device.type == "cuda"
                    and self._is_cuda_oom(exc)
                    and retry_count < max_oom_retries
                    and (token_budget > 512 or chunk_size > 1)
                )
                if not can_retry:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                retry_count += 1
                token_budget = max(512, token_budget // 2)
                chunk_size = max(1, chunk_size // 2)

    def _encode_hidden_conn_subset(
        self,
        indices: torch.Tensor,
        token_budget: Optional[int] = None,
        require_grad: bool = True,
    ) -> tuple:
        """Encode a neuron subset to hidden states and connectivity repr."""
        s = len(indices)
        if s == 0:
            empty_hidden = torch.empty(
                0, 0, self.cfg.d_model, device=self.device)
            empty_mask = torch.empty(0, 0, dtype=torch.bool, device=self.device)
            if self.cfg.learned_summary_slots > 0:
                empty_repr = torch.empty(
                    0, self.cfg.learned_summary_slots, self.cfg.d_model,
                    device=self.device,
                )
            else:
                empty_repr = torch.empty(
                    0, self.cfg.embedding_dim, device=self.device)
            return empty_hidden, empty_mask, empty_repr

        base_chunk_size = min(self.cfg.batch_size, s)
        base_token_budget = (
            self._varlen_chunk_token_budget(base_chunk_size)
            if token_budget is None or token_budget <= 0
            else int(token_budget)
        )

        lengths = None
        if getattr(self.dataset, "seq_lengths", None) is not None:
            lengths = self.dataset.seq_lengths[indices.cpu()].to(self.device)
        elif getattr(self.dataset, "node_mask", None) is not None:
            lengths = self.dataset.node_mask[indices.cpu()].sum(dim=1).to(
                self.device)
        chunk_size = base_chunk_size
        token_budget = base_token_budget
        retry_count = 0
        max_oom_retries = 2

        while True:
            try:
                single_chunk_ok = s <= chunk_size
                if lengths is not None:
                    sorted_lengths = lengths.sort().values
                    single_bounds = _build_adaptive_chunk_bounds(
                        sorted_lengths,
                        chunk_size,
                        max_tokens=token_budget,
                    )
                    single_chunk_ok = len(single_bounds) == 1

                grad_ctx = nullcontext() if require_grad else torch.no_grad()
                amp_ctx = torch.amp.autocast("cuda") if self.use_amp else nullcontext()

                if single_chunk_ok:
                    batch = _build_batch(self.dataset, indices, self.device)
                    batch = self._trim_chunk_batch(batch)
                    with grad_ctx, amp_ctx:
                        return self.model.encode_hidden_with_conn_repr(batch)

                if lengths is None:
                    chunk_bounds = [
                        (start, min(start + chunk_size, s))
                        for start in range(0, s, chunk_size)
                    ]
                    sort_perm = None
                    sorted_indices = indices
                else:
                    sort_perm = lengths.argsort()
                    sorted_indices = indices[sort_perm]
                    sorted_lengths = lengths[sort_perm]
                    chunk_bounds = _build_adaptive_chunk_bounds(
                        sorted_lengths,
                        chunk_size,
                        max_tokens=token_budget,
                    )

                all_hidden = []
                all_masks = []
                all_repr = []

                with grad_ctx, amp_ctx:
                    for start, end in chunk_bounds:
                        chunk_idx = sorted_indices[start:end]
                        chunk_batch = _build_batch(self.dataset, chunk_idx, self.device)
                        chunk_batch = self._trim_chunk_batch(chunk_batch)
                        h_chunk, m_chunk, c_chunk = self.model.encode_hidden_with_conn_repr(
                            chunk_batch)
                        all_hidden.append(h_chunk)
                        all_masks.append(m_chunk)
                        all_repr.append(c_chunk)

                if sort_perm is None:
                    unsort_perm = torch.arange(s, device=self.device)
                else:
                    unsort_perm = torch.empty_like(sort_perm)
                    unsort_perm[sort_perm] = torch.arange(s, device=sort_perm.device)

                hidden = self._pad_and_unsort_seq_parts(
                    all_hidden, unsort_perm, pad_value=0)
                node_mask = self._pad_and_unsort_seq_parts(
                    all_masks, unsort_perm, pad_value=False)
                conn_repr = torch.cat(all_repr, dim=0)[unsort_perm]
                return hidden, node_mask, conn_repr
            except RuntimeError as exc:
                can_retry = (
                    self.device.type == "cuda"
                    and self._is_cuda_oom(exc)
                    and retry_count < max_oom_retries
                    and (token_budget > 512 or chunk_size > 1)
                )
                if not can_retry:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                retry_count += 1
                token_budget = max(512, token_budget // 2)
                chunk_size = max(1, chunk_size // 2)

    def _encode_subset(
        self,
        indices: torch.Tensor,
        need_hidden: Optional[bool] = None,
        token_budget: Optional[int] = None,
    ) -> dict:
        """Encode a subset of neurons WITH gradient.

        When the subset is larger than batch_size, encodes in chunks to bound
        peak activation memory.

        For variable-length datasets, sorts indices by sequence length so each
        chunk has minimal padding overhead.

        Args:
            indices: (S,) long tensor of neuron indices.

        Returns:
            dict with embeddings (S, E), hidden states, and batch data.
        """
        S = len(indices)
        chunk_size = self.cfg.batch_size
        chunk_token_budget = (
            self._varlen_chunk_token_budget(chunk_size)
            if token_budget is None or token_budget <= 0
            else int(token_budget)
        )
        lengths = None
        single_chunk_ok = S <= chunk_size
        chunk_stats = {
            "n_chunks": 1 if S > 0 else 0,
            "max_chunk_size": int(S),
            "max_chunk_len": 0,
            "max_chunk_tokens": 0,
        }
        if self.dataset.is_varlen and S > 0:
            lengths = self.dataset.seq_lengths[indices.cpu()].to(self.device)
            sorted_lengths = lengths.sort().values
            _single_bounds = _build_adaptive_chunk_bounds(
                sorted_lengths,
                chunk_size,
                max_tokens=chunk_token_budget,
            )
            chunk_stats = _summarize_chunk_stats(sorted_lengths, _single_bounds)
            single_chunk_ok = (len(_single_bounds) == 1)
        elif S > 0:
            chunk_stats["max_chunk_len"] = 0
            chunk_stats["max_chunk_tokens"] = int(S)

        # --- Fast path: small subset ---
        if single_chunk_ok:
            batch = _build_batch(self.dataset, indices, self.device)
            out = self.model(batch)
            if need_hidden is False:
                out["hidden_states"] = None
            out["batch"] = batch
            out["_chunk_stats"] = chunk_stats
            return out

        # --- Length-sorted chunked encoding ---
        # Sort indices by sequence length so each chunk has similar lengths
        # and minimal padding. Unsort outputs to match original index order.
        sort_perm = None
        sorted_indices = indices
        chunk_bounds = None
        if self.dataset.is_varlen:
            if lengths is None:
                lengths = self.dataset.seq_lengths[indices.cpu()].to(self.device)
            sort_perm = lengths.argsort()
            sorted_indices = indices[sort_perm]
            sorted_lengths = lengths[sort_perm]
            chunk_bounds = _build_adaptive_chunk_bounds(
                sorted_lengths,
                chunk_size,
                max_tokens=chunk_token_budget,
            )
            chunk_stats = _summarize_chunk_stats(sorted_lengths, chunk_bounds)
        else:
            chunk_bounds = [
                (start, min(start + chunk_size, S))
                for start in range(0, S, chunk_size)
            ]
            if S > 0:
                chunk_stats = {
                    "n_chunks": len(chunk_bounds),
                    "max_chunk_size": min(chunk_size, S),
                    "max_chunk_len": 0,
                    "max_chunk_tokens": min(chunk_size, S),
                }

        # Chunked encoding: build per-chunk batches with tight padding.
        # Synapse node head re-encodes its pairs on demand (see _train_step),
        # so it does NOT require full hidden state accumulation here.
        needs_hidden = (self.cfg.cross_attention_scorer
                        or self.cfg.hybrid_cross_scorer)
        if need_hidden is not None:
            needs_hidden = bool(need_hidden)
        all_embeddings = []
        all_conn_repr = []
        all_hidden = []
        all_node_mask = []
        # Only materialize the merged padded batch fields that downstream code
        # will actually read. During the chunked training (gradient) pass,
        # rebuilding a full (S, K_max, ...) node_features tensor is wasted
        # work and can OOM on long varlen subsets.
        training_pass = torch.is_grad_enabled() and self.model.training
        if training_pass:
            merged_batch_keys = ["node_mask"] if needs_hidden else []
        else:
            merged_batch_keys = [
                "node_features",
                "node_mask",
                "parent_token_idx",
            ]
        merged_batch_parts = {key: [] for key in merged_batch_keys}

        for start, end in chunk_bounds:
            chunk_idx = sorted_indices[start:end]
            chunk_batch = _build_batch(self.dataset, chunk_idx, self.device)

            chunk_out = self.model(chunk_batch)
            all_embeddings.append(chunk_out["embeddings"])
            if chunk_out.get("conn_repr") is not None:
                all_conn_repr.append(chunk_out["conn_repr"])
            if needs_hidden:
                all_hidden.append(chunk_out["hidden_states"])
                all_node_mask.append(chunk_batch["node_mask"])
            for key in merged_batch_parts:
                if key in chunk_out["batch"]:
                    merged_batch_parts[key].append(chunk_out["batch"][key])

        # Unsort everything to match original index order.
        if sort_perm is not None:
            unsort = torch.empty_like(sort_perm)
            unsort[sort_perm] = torch.arange(S, device=self.device)
        else:
            unsort = None

        def _maybe_unsort(t):
            if t is None or unsort is None:
                return t
            return t[unsort]

        # Pad+cat for per-chunk tensors (variable K across chunks).
        def _pad_and_cat(tensors):
            if not tensors:
                return None
            max_k = max(t.shape[1] for t in tensors)
            if all(t.shape[1] == max_k for t in tensors):
                return torch.cat(tensors, dim=0)
            padded = []
            for t in tensors:
                if t.shape[1] < max_k:
                    pad_shape = list(t.shape)
                    pad_shape[1] = max_k - t.shape[1]
                    t = torch.cat([t, t.new_zeros(pad_shape)], dim=1)
                padded.append(t)
            return torch.cat(padded, dim=0)

        # Build a small merged batch for fallback losses and syn-node scoring.
        merged_batch = {}
        for key, parts in merged_batch_parts.items():
            merged = _pad_and_cat(parts)
            if merged is not None:
                merged_batch[key] = _maybe_unsort(merged)

        result = {
            "embeddings": _maybe_unsort(torch.cat(all_embeddings, dim=0)),
            "conn_repr": _maybe_unsort(_pad_and_cat(all_conn_repr)) if all_conn_repr else None,
            "hidden_states": _maybe_unsort(
                _pad_and_cat(all_hidden) if needs_hidden else None),
            "batch": merged_batch,
            "_chunk_stats": chunk_stats,
        }

        return result

    def _fast_eval_every(self) -> int:
        """Fast eval cadence, falling back to legacy eval_every."""
        fast_every = getattr(self.cfg, "fast_eval_every", 0)
        return max(1, fast_every if fast_every > 0 else self.cfg.eval_every)

    def _full_eval_every(self) -> int:
        """Full eval cadence, falling back to legacy eval_every."""
        full_every = getattr(self.cfg, "full_eval_every", 0)
        return max(1, full_every if full_every > 0 else self.cfg.eval_every)

    def _should_run_fast_eval(self, epoch: int) -> bool:
        """Whether to run fast connectivity eval on this epoch."""
        epoch_num = epoch + 1
        return epoch_num == self.cfg.epochs or epoch_num % self._fast_eval_every() == 0

    def _should_run_full_eval(self, epoch: int) -> bool:
        """Whether to run full morphology/AR/synapse eval on this epoch."""
        epoch_num = epoch + 1
        return epoch_num == self.cfg.epochs or epoch_num % self._full_eval_every() == 0

    def _train_step(self, epoch: int) -> dict:
        """One training epoch.

        1. Sample a random subset of neurons.
        2. Filter train pairs to those within the subset (vectorized).
        3. Encode subset with gradient.
        4. Connectivity + auxiliary losses.

        Returns:
            dict of loss values.
        """
        cfg = self.cfg
        M = len(self.dataset)
        self._syn_node_oom_skipped_pairs = 0
        self._last_stream_stats = {}
        t_step_start = time.time()

        # Process-start diagnostic: log active flags once, including resume.
        if not getattr(self, '_logged_flags', False):
            self._logged_flags = True
            has_cross = self.model.cross_scorer is not None
            has_syn_cache = self._synapse_node_cache is not None
            has_positions = (cfg.include_segment_positions
                             and cfg.use_branch_tokens
                             and cfg.branch_feat_dim >= 18)
            print("  === Training Flags ===")
            print(f"    cross_attention_scorer: {cfg.cross_attention_scorer} (model has scorer: {has_cross})")
            print(f"    conn_weight: {cfg.conn_weight}")
            print(f"    synapse_node_weight: {cfg.synapse_node_weight}")
            print(f"    synapse cache loaded: {has_syn_cache}")
            print(f"    segment positions available: {has_positions}")
            if has_cross:
                print(f"    cross_attn_proximity_sampling: {cfg.cross_attn_proximity_sampling}")
                print(f"    score_k: {self.model.cross_scorer.score_k}")
                print(f"    proximity_mode: {self.model.cross_scorer.proximity_mode}")
                print(f"    chunk_size: {self.model.cross_scorer.chunk_size}")
            print(f"    conn_subset_size: {cfg.conn_subset_size}")
            print(f"    n_pos_pairs: {cfg.n_pos_pairs}")
            print(f"    n_neg_pairs: {cfg.n_neg_pairs}")
            print(f"    lr: {cfg.lr}")
            print(f"    epochs: {cfg.epochs}")
            print(f"    dense_subset_training: {cfg.dense_subset_training}")
            print(f"    dense_subset_anchor_frac: {cfg.dense_subset_anchor_frac}")
            print(f"    dense_subset_uniform_fill_frac: {cfg.dense_subset_uniform_fill_frac}")
            print(f"    synapse_ranking_train_max_pairs: {cfg.synapse_ranking_train_max_pairs}")
            print(f"    stream_cross_attn_training flag: {cfg.stream_cross_attn_training}")
            print(f"    streaming: {self._cross_attn_should_stream_training(cfg.conn_weight)}")
            print(f"  ======================")

        # --- Pair sampling ---
        # Standard mode samples global pairs first and then caps the neuron
        # subset. Dense-subset mode flips this: sample a memory-safe neuron
        # subset first, then mine many positives/negatives *within* that
        # induced subgraph. This dramatically increases pair budget per
        # encoder step without changing model/scorer semantics.
        self.optimizer.zero_grad()
        syn_counts = None
        if cfg.dense_subset_training:
            allowed_indices = None
            if (cfg.varlen_max_k > 0
                    and hasattr(self.dataset, 'seq_lengths')
                    and self.dataset.seq_lengths is not None):
                allowed_indices = np.flatnonzero(
                    (self.dataset.seq_lengths.cpu().numpy() <= cfg.varlen_max_k))

            anchor_frac = float(np.clip(
                getattr(cfg, "dense_subset_anchor_frac", 0.0), 0.0, 1.0))
            if anchor_frac > 0:
                anchor_n_pos = min(
                    cfg.n_pos_pairs,
                    max(1, int(round(cfg.n_pos_pairs * anchor_frac))),
                ) if cfg.n_pos_pairs > 0 else 0
                anchor_n_neg = min(
                    cfg.n_neg_pairs,
                    max(1, int(round(cfg.n_neg_pairs * anchor_frac))),
                ) if cfg.n_neg_pairs > 0 else 0

                pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g = self.conn_target.sample_batch(
                    anchor_n_pos, anchor_n_neg, device=self.device, split="train",
                )

                all_neuron_ids = torch.cat([pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g])
                subset_idx = torch.unique(all_neuron_ids)

                if cfg.varlen_max_k > 0 and hasattr(self.dataset, 'seq_lengths') and self.dataset.seq_lengths is not None:
                    valid_mask = (self.dataset.seq_lengths[subset_idx.cpu()].to(self.device)
                                  <= cfg.varlen_max_k)
                    if not valid_mask.all():
                        excluded = set(subset_idx[~valid_mask].cpu().tolist())
                        pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, syn_counts = (
                            filter_pairs_by_excluded_neurons(
                                pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g,
                                excluded, syn_counts=syn_counts,
                            )
                        )
                        subset_idx = subset_idx[valid_mask]

                S_max = min(cfg.conn_subset_size, M)
                if len(subset_idx) > S_max:
                    pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, syn_counts, subset_idx = (
                        cap_sampled_pairs_to_neuron_budget(
                            pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, S_max,
                            syn_counts=syn_counts,
                        )
                    )

                seed_nodes = subset_idx.detach().cpu().numpy()
                subset_idx = self.conn_target.sample_dense_neuron_subset(
                    max_neurons=S_max,
                    split="train",
                    allowed_indices=allowed_indices,
                    seed_nodes=seed_nodes,
                    uniform_fill_frac=cfg.dense_subset_uniform_fill_frac,
                ).to(self.device)

                rem_pos = max(0, cfg.n_pos_pairs - len(pos_src_g))
                rem_neg = max(0, cfg.n_neg_pairs - len(neg_src_g))
                exclude_pairs = set()
                exclude_pairs.update(
                    zip(pos_src_g.detach().cpu().tolist(), pos_tgt_g.detach().cpu().tolist()))
                exclude_pairs.update(
                    zip(neg_src_g.detach().cpu().tolist(), neg_tgt_g.detach().cpu().tolist()))

                if rem_pos > 0 or rem_neg > 0:
                    extra_pos_src, extra_pos_tgt, extra_neg_src, extra_neg_tgt = (
                        self.conn_target.sample_pairs_within_subset(
                            subset_idx,
                            n_pos=rem_pos,
                            n_neg=rem_neg,
                            device=self.device,
                            split="train",
                            exclude_pairs=exclude_pairs,
                        )
                    )

                    pos_src_g = torch.cat([pos_src_g, extra_pos_src], dim=0)
                    pos_tgt_g = torch.cat([pos_tgt_g, extra_pos_tgt], dim=0)
                    neg_src_g = torch.cat([neg_src_g, extra_neg_src], dim=0)
                    neg_tgt_g = torch.cat([neg_tgt_g, extra_neg_tgt], dim=0)
            else:
                subset_idx = self.conn_target.sample_dense_neuron_subset(
                    max_neurons=min(cfg.conn_subset_size, M),
                    split="train",
                    allowed_indices=allowed_indices,
                    uniform_fill_frac=cfg.dense_subset_uniform_fill_frac,
                ).to(self.device)

                pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g = (
                    self.conn_target.sample_pairs_within_subset(
                        subset_idx,
                        n_pos=cfg.n_pos_pairs,
                        n_neg=cfg.n_neg_pairs,
                        device=self.device,
                        split="train",
                    )
                )

            if len(pos_src_g) == 0 and len(neg_src_g) == 0:
                pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g = self.conn_target.sample_batch(
                    cfg.n_pos_pairs, cfg.n_neg_pairs, device=self.device, split="train",
                )
                all_neuron_ids = torch.cat([pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g])
                subset_idx = torch.unique(all_neuron_ids)
        else:
            # Use conn_target.sample_batch() for ALL models — same pair
            # distribution including hard negatives (50% from soma KNN). The
            # Transformer can't encode all 138K neurons with gradient, so we
            # build the encoding subset from the unique neurons in the sampled
            # pairs, capped at conn_subset_size.
            pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g = self.conn_target.sample_batch(
                cfg.n_pos_pairs, cfg.n_neg_pairs, device=self.device, split="train",
            )

            # Build neuron subset from unique neurons in sampled pairs.
            all_neuron_ids = torch.cat([pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g])
            subset_idx = torch.unique(all_neuron_ids)

            # Exclude outlier neurons (varlen_max_k).
            if cfg.varlen_max_k > 0 and hasattr(self.dataset, 'seq_lengths') and self.dataset.seq_lengths is not None:
                valid_mask = (self.dataset.seq_lengths[subset_idx.cpu()].to(self.device)
                              <= cfg.varlen_max_k)
                if not valid_mask.all():
                    excluded = set(subset_idx[~valid_mask].cpu().tolist())
                    pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, syn_counts = (
                        filter_pairs_by_excluded_neurons(
                            pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g,
                            excluded, syn_counts=syn_counts,
                        )
                    )
                    subset_idx = subset_idx[valid_mask]

            # Cap subset size for memory — interleave positive and negative
            # pairs so both get fair budget allocation.
            S_max = min(cfg.conn_subset_size, M)
            if len(subset_idx) > S_max:
                pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, syn_counts, subset_idx = (
                    cap_sampled_pairs_to_neuron_budget(
                        pos_src_g, pos_tgt_g, neg_src_g, neg_tgt_g, S_max,
                        syn_counts=syn_counts,
                    )
                )

        S = len(subset_idx)

        # Build global→local index mapping on device.
        global_to_local = torch.full((M,), -1, dtype=torch.long, device=self.device)
        global_to_local[subset_idx] = torch.arange(S, device=self.device)
        pos_src_l = global_to_local[pos_src_g]
        pos_tgt_l = global_to_local[pos_tgt_g]
        neg_src_l = global_to_local[neg_src_g]
        neg_tgt_l = global_to_local[neg_tgt_g]
        t_pair_sampling_end = time.time()

        # Effective connectivity weight (zero before conn_onset or when disabled).
        eff_conn_weight = cfg.conn_weight if epoch >= cfg.conn_onset else 0.0
        stream_cross_conn = self._cross_attn_should_stream_training(
            eff_conn_weight)
        need_main_encode = not stream_cross_conn
        main_subset_idx = subset_idx
        main_need_hidden = None
        main_token_budget = None
        if stream_cross_conn:
            main_need_hidden = False
        # Positives are unweighted (the scorer APIs still accept per-positive
        # weights, but no training configuration supplies them).
        pos_weights = None

        # --- Forward + losses ---
        t_encode_start = time.time()
        amp_ctx = torch.amp.autocast("cuda") if self.use_amp else nullcontext()
        out = None
        with amp_ctx:
            # Encode subset with gradient.
            if need_main_encode:
                out = self._encode_subset(
                    main_subset_idx,
                    need_hidden=main_need_hidden,
                    token_budget=main_token_budget,
                )
                embeddings = out["embeddings"]  # (S, E)
                conn_repr = out.get("conn_repr", embeddings)
            else:
                embeddings = None
                conn_repr = None
            t_encode_end = time.time()

            # Set node positions for non-streamed cross-attention scoring.
            # Streamed scoring re-encodes each pair group into its own local
            # row order, so it attaches group-local positions inside the
            # streaming loop instead.
            if self._cross_attn_needs_positions() and not stream_cross_conn:
                K_hidden = (
                    out["hidden_states"].shape[1]
                    if out is not None and out.get("hidden_states") is not None
                    else None
                )
                self._set_cross_attn_positions_for_indices(
                    main_subset_idx, max_tokens=K_hidden)
                if epoch == 0 and not getattr(self, '_logged_spatial', False):
                    self._logged_spatial = True
                    has_pos = self.model.cross_scorer._node_positions is not None
                    if has_pos:
                        pos_shape = self.model.cross_scorer._node_positions.shape
                        print(
                            "    Cross-attn positions: LOADED "
                            f"(shape={pos_shape}; proximity_sampling=ON)"
                        )
                    else:
                        print("    Cross-attn positions: UNAVAILABLE (no segment positions)")

            # Connectivity + synapse loss block. Runs when either conn_weight > 0
            # or synapse_node_weight > 0 (synapse-only mode).
            syn_node_loss = torch.tensor(0.0, device=self.device)
            has_conn_or_syn = (eff_conn_weight > 0 or cfg.synapse_node_weight > 0)
            if has_conn_or_syn and len(pos_src_l) > 0 and not stream_cross_conn:
                if cfg.cross_attention_scorer:
                    syn_pair_mask = None
                    syn_pre_labels = None
                    syn_post_labels = None
                    if (cfg.synapse_node_weight > 0
                            and self._synapse_node_cache is not None):
                        min_syn = int(getattr(cfg, "synapse_node_min_syn", 5))
                        syn_lookup = self._lookup_synapse_node_labels_for_pairs(
                            subset_idx[pos_src_l],
                            subset_idx[pos_tgt_l],
                            min_syn=min_syn,
                            max_pairs=cfg.synapse_node_train_max_pairs,
                        )
                        syn_pair_mask, syn_pre_labels, syn_post_labels = (
                            syn_lookup.selected_labels(self.device)
                        )

                    arbor_pos_t = None
                    arbor_neg_t = None
                    if cfg.concat_arbor_overlap:
                        arbor_pos_t = self._arbor_overlap_for_pairs(
                            pos_src_g, pos_tgt_g)
                        arbor_neg_t = self._arbor_overlap_for_pairs(
                            neg_src_g, neg_tgt_g)

                    pair_losses = self._compute_cross_pair_losses(
                        _PairScoringBatch(
                            pos_src=pos_src_l,
                            pos_tgt=pos_tgt_l,
                            neg_src=neg_src_l,
                            neg_tgt=neg_tgt_l,
                            pos_weights=pos_weights,
                            syn_pair_mask=syn_pair_mask,
                            pre_labels=syn_pre_labels,
                            post_labels=syn_post_labels,
                            arbor_overlap_pos=arbor_pos_t,
                            arbor_overlap_neg=arbor_neg_t,
                        ),
                        hidden_states=out["hidden_states"],
                        node_mask=out["batch"]["node_mask"],
                        conn_repr=conn_repr if cfg.hybrid_cross_scorer else None,
                    )
                    conn_loss = pair_losses.conn_loss
                    syn_node_loss = pair_losses.syn_node_loss

                else:
                    conn_loss = self.model.conn_scorer.loss(
                        conn_repr, pos_src_l, pos_tgt_l, neg_src_l, neg_tgt_l,
                        pos_weights=pos_weights,
                    )
            else:
                conn_loss = torch.tensor(0.0, device=self.device)

            # Concurrent synapse ranking loss (if enabled).
            # Uses score_pairs_with_marginals (respects score_k) to avoid
            # the OOM from full-K cross-attention.
            syn_ranking_loss = torch.tensor(0.0, device=self.device)
            if (not stream_cross_conn
                    and out is not None
                    and cfg.synapse_ranking_weight > 0
                    and self.model.cross_scorer is not None
                    and self._synapse_node_cache is not None
                    and len(pos_src_l) > 0):
                from .synapse_node_labels import lookup_pair_node_labels
                from .model import _synapse_ranking_loss
                K_label = cfg.varlen_max_k if cfg.varlen_max_k > 0 else cfg.max_branch_segments
                syn_src_idx = self._map_synapse_node_query_indices(
                    subset_idx[pos_src_l])
                syn_tgt_idx = self._map_synapse_node_query_indices(
                    subset_idx[pos_tgt_l])
                rank_pre_labels, rank_post_labels, rank_has_data = \
                    lookup_pair_node_labels(
                        self._synapse_node_cache, syn_src_idx, syn_tgt_idx,
                        K=K_label)
                rank_mask = rank_has_data.to(self.device)
                max_rank_pairs = int(getattr(cfg, "synapse_ranking_train_max_pairs", 0))
                rank_mask = _subsample_mask(rank_mask, max_rank_pairs)
                if rank_mask.any():
                    # Get marginals from score_pairs_with_marginals (uses score_k).
                    rank_result = self.model.cross_scorer.score_pairs_with_marginals(
                        out["hidden_states"], out["batch"]["node_mask"],
                        pos_src_l[rank_mask], pos_tgt_l[rank_mask],
                        return_selection=True)
                    _, pre_marg, post_marg = rank_result[:3]
                    src_sel_idx = rank_result[3]
                    tgt_sel_idx = rank_result[4]
                    src_sel_mask = rank_result[5]
                    tgt_sel_mask = rank_result[6]

                    # Gather labels to match scorer-selected tokens.
                    rank_pre_lab = rank_pre_labels[rank_mask.cpu()].to(self.device)
                    rank_post_lab = rank_post_labels[rank_mask.cpu()].to(self.device)
                    rank_pre_lab, rank_pre_mask = self.model.cross_scorer._gather_label_tokens(
                        rank_pre_lab, src_sel_idx, src_sel_mask)
                    rank_post_lab, rank_post_mask = self.model.cross_scorer._gather_label_tokens(
                        rank_post_lab, tgt_sel_idx, tgt_sel_mask)

                    # Align K.
                    K_m = min(pre_marg.shape[1], rank_pre_lab.shape[1])
                    pre_rank_loss = _synapse_ranking_loss(
                        pre_marg[:, :K_m], rank_pre_lab[:, :K_m],
                        rank_pre_mask[:, :K_m] if rank_pre_mask is not None
                        else torch.ones_like(rank_pre_lab[:, :K_m], dtype=torch.bool),
                        margin=cfg.synapse_ranking_margin)
                    K_m2 = min(post_marg.shape[1], rank_post_lab.shape[1])
                    post_rank_loss = _synapse_ranking_loss(
                        post_marg[:, :K_m2], rank_post_lab[:, :K_m2],
                        rank_post_mask[:, :K_m2] if rank_post_mask is not None
                        else torch.ones_like(rank_post_lab[:, :K_m2], dtype=torch.bool),
                        margin=cfg.synapse_ranking_margin)
                    pre_w = float(getattr(cfg, "synapse_ranking_pre_weight", 1.0))
                    post_w = float(getattr(cfg, "synapse_ranking_post_weight", 1.0))
                    syn_ranking_loss = (
                        pre_rank_loss * pre_w + post_rank_loss * post_w
                    ) / max(pre_w + post_w, 1e-8)

            total = (eff_conn_weight * conn_loss
                     + cfg.synapse_node_weight * syn_node_loss
                     + cfg.synapse_ranking_weight * syn_ranking_loss)
        t_loss_end = time.time()

        # Backward.
        t_backward_start = time.time()
        if stream_cross_conn:
            if total.requires_grad:
                if self.use_amp:
                    self.scaler.scale(total).backward()
                else:
                    total.backward()

            (conn_loss, syn_node_loss,
             syn_ranking_loss) = self._stream_cross_attention_conn_backward(
                subset_idx,
                pos_src_l, pos_tgt_l,
                neg_src_l, neg_tgt_l,
                pos_weights=pos_weights,
            )

            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            total = (total.detach()
                     + eff_conn_weight * conn_loss
                     + cfg.synapse_node_weight * syn_node_loss
                     + cfg.synapse_ranking_weight * syn_ranking_loss)
        elif self.use_amp:
            self.scaler.scale(total).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total.backward()
            self.optimizer.step()
        t_backward_end = time.time()

        self.scheduler.step()
        t_scheduler_end = time.time()

        # Gradient health diagnostics (every 25 epochs).
        grad_norm = 0.0
        grad_nan_count = 0
        grad_inf_count = 0
        if epoch % 25 == 0:
            for p in self.model.parameters():
                if p.grad is not None:
                    g = p.grad.data
                    grad_norm += g.norm(2).item() ** 2
                    grad_nan_count += g.isnan().sum().item()
                    grad_inf_count += g.isinf().sum().item()
            grad_norm = grad_norm ** 0.5
            if grad_nan_count > 0 or grad_inf_count > 0:
                print(f"  *** GRADIENT HEALTH WARNING epoch {epoch}: "
                      f"NaN={grad_nan_count} Inf={grad_inf_count} "
                      f"norm={grad_norm:.4f} ***")

        # Single GPU→CPU sync instead of 14 separate .item() calls.
        coverage_stats = self._record_coverage(subset_idx, pos_src_g, pos_tgt_g)
        loss_stack = torch.stack([total, conn_loss, syn_node_loss])
        loss_vals = loss_stack.detach().cpu().numpy()

        # Loss health check — detect NaN/Inf immediately.
        if np.any(np.isnan(loss_vals)) or np.any(np.isinf(loss_vals)):
            loss_names = ["total", "conn", "syn_node"]
            bad = [f"{loss_names[i]}={loss_vals[i]:.4f}"
                   for i in range(len(loss_vals))
                   if np.isnan(loss_vals[i]) or np.isinf(loss_vals[i])]
            print(f"  *** LOSS NaN/Inf WARNING epoch {epoch}: {', '.join(bad)} ***")
        chunk_stats = out.get("_chunk_stats", {}) if out is not None else {}
        stream_stats = getattr(self, "_last_stream_stats", {})
        return {
            "total_loss": float(loss_vals[0]),
            "conn_loss": float(loss_vals[1]),
            "syn_node_loss": float(loss_vals[2]),
            "grad_norm": grad_norm,
            "grad_nan_count": grad_nan_count,
            "amp_scale": float(self.scaler.get_scale()) if self.scaler is not None else 0.0,
            "chunk_n_chunks": int(chunk_stats.get("n_chunks", 0)),
            "chunk_max_size": int(chunk_stats.get("max_chunk_size", 0)),
            "chunk_max_len": int(chunk_stats.get("max_chunk_len", 0)),
            "chunk_max_tokens": int(chunk_stats.get("max_chunk_tokens", 0)),
            "n_pos_used": len(pos_src_l),
            "n_neg_used": len(neg_src_l),
            "subset_unique_neurons": coverage_stats["subset_unique_neurons"],
            "rolling_neuron_coverage": coverage_stats["rolling_neuron_coverage"],
            "rolling_pos_pair_coverage": coverage_stats["rolling_pos_pair_coverage"],
            "coverage_window_epochs": coverage_stats["coverage_window_epochs"],
            "syn_node_oom_skipped_pairs": int(self._syn_node_oom_skipped_pairs),
            "pair_sampling_time_s": t_pair_sampling_end - t_step_start,
            "encode_time_s": t_encode_end - t_encode_start,
            "loss_time_s": t_loss_end - t_encode_end,
            "backward_step_time_s": t_backward_end - t_backward_start,
            "scheduler_time_s": t_scheduler_end - t_backward_end,
            "stream_n_groups": int(stream_stats.get("n_groups", 0)),
            "stream_pairs_per_group_mean": float(stream_stats.get("mean_pairs_per_group", 0.0)),
            "stream_pairs_per_group_max": float(stream_stats.get("max_pairs_per_group", 0.0)),
            "stream_unique_neurons_per_group_mean": float(stream_stats.get("mean_unique_neurons_per_group", 0.0)),
            "stream_unique_neurons_per_group_max": float(stream_stats.get("max_unique_neurons_per_group", 0.0)),
            "stream_encoded_neuron_reuse": float(stream_stats.get("encoded_neuron_reuse", 0.0)),
            "stream_pairs_per_encoded_neuron": float(stream_stats.get("pairs_per_encoded_neuron", 0.0)),
            "stream_grouping_endpoint": float(stream_stats.get("mode_endpoint", 0.0)),
        }

    @torch.no_grad()
    def _evaluate(
        self,
        split: str = "test",
        encoded=None,
        n_pos: Optional[int] = None,
        n_neg: Optional[int] = None,
        offset: int = 0,
        hard_negative_frac: Optional[float] = None,
        exclude_weak_neg: bool = False,
    ) -> dict:
        """Evaluate connectivity AUROC and AP on a split.

        Args:
            split: "train" or "test".
            encoded: pre-computed from _encode_all() to avoid redundant encoding.

        Returns:
            dict with 'auroc', 'ap', and 'loss'.
        """
        if encoded is None:
            encoded = self._encode_all()
        cfg = self.cfg

        pos_src, pos_tgt, neg_src, neg_tgt = self._sample_eval_pairs(
            split,
            n_pos=n_pos,
            n_neg=n_neg,
            offset=offset,
            hard_negative_frac=hard_negative_frac,
            exclude_weak_neg=exclude_weak_neg,
        )

        if len(pos_src) == 0 or len(neg_src) == 0:
            return {"auroc": 0.5, "ap": 0.0, "loss": 0.0}

        if cfg.cross_attention_scorer:
            if self._cross_attn_eval_needs_on_the_fly():
                pos_scores = torch.from_numpy(
                    self._score_pairs(encoded, pos_src, pos_tgt))
                neg_scores = torch.from_numpy(
                    self._score_pairs(encoded, neg_src, neg_tgt))
                result = _compute_eval_metrics(pos_scores, neg_scores)
                if cfg.hybrid_cross_scorer:
                    result["alpha"] = torch.sigmoid(
                        self.model.hybrid_cross.alpha_logit.detach()).item()
                return result
            # Cross-attention scorer runs its forward pass at eval time
            # (unlike pooled scorer which uses precomputed embeddings).
            # Must be in eval mode to disable dropout in cross-attention.
            # Clear training-subset positions — eval uses full-M hidden states
            # so the (S, K, 3) training positions would cause index OOB.
            if self.model.cross_scorer is not None:
                self.model.cross_scorer._node_positions = None
            self.model.eval()
            arbor_pos = (
                self._arbor_overlap_for_pairs(pos_src, pos_tgt)
                if cfg.concat_arbor_overlap else None
            )
            arbor_neg = (
                self._arbor_overlap_for_pairs(neg_src, neg_tgt)
                if cfg.concat_arbor_overlap else None
            )
            if cfg.hybrid_cross_scorer:
                all_emb, all_hidden, all_mask = encoded
                result = self.model.hybrid_cross.evaluate(
                    all_emb, all_hidden, all_mask,
                    pos_src, pos_tgt, neg_src, neg_tgt,
                    arbor_overlap_pos=arbor_pos,
                    arbor_overlap_neg=arbor_neg,
                )
            else:
                all_hidden, all_mask = encoded
                result = self.model.cross_scorer.evaluate(
                    all_hidden, all_mask,
                    pos_src, pos_tgt, neg_src, neg_tgt,
                    arbor_overlap_pos=arbor_pos,
                    arbor_overlap_neg=arbor_neg,
                )
            self.model.train()
            return result
        else:
            return self.model.conn_scorer.evaluate(
                encoded, pos_src, pos_tgt, neg_src, neg_tgt,
            )

    @torch.no_grad()
    def _evaluate_train_diagnostics(self, encoded) -> dict:
        """Auxiliary train metrics to separate capacity from eval hardness."""
        cfg = self.cfg
        diag = {}

        train_easy = self._evaluate(
            "train", encoded=encoded,
            hard_negative_frac=0.0, offset=101,
        )
        diag["train_easy_neg_auroc"] = train_easy["auroc"]
        diag["train_easy_neg_ap"] = train_easy["ap"]

        train_no_weak = self._evaluate(
            "train", encoded=encoded,
            hard_negative_frac=0.0,
            exclude_weak_neg=True,
            offset=202,
        )
        diag["train_no_weak_neg_auroc"] = train_no_weak["auroc"]
        diag["train_no_weak_neg_ap"] = train_no_weak["ap"]

        large_n_pos = max(cfg.eval_n_pos * 4, 8192)
        large_n_neg = max(cfg.eval_n_neg * 4, 8192)
        train_large = self._evaluate(
            "train", encoded=encoded,
            n_pos=large_n_pos, n_neg=large_n_neg,
            offset=303,
        )
        diag["train_large_auroc"] = train_large["auroc"]
        diag["train_large_ap"] = train_large["ap"]
        return diag

    def _cross_attn_eval_needs_on_the_fly(self) -> bool:
        """Whether eval scoring must re-encode local pair chunks.

        Pair-conditioned proximity scoring cannot be recovered from
        the all-neuron eval cache after hidden states have been pre-truncated
        to ``score_k``. Re-encoding local chunks keeps hidden states, masks,
        and positions in the same local row order used by the scorer.
        """
        return bool(self.cfg.cross_attention_scorer and self._cross_attn_needs_positions())

    @torch.no_grad()
    def _score_pairs_cross_attn_on_the_fly(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        arbor_override: Optional[float] = None,
    ) -> np.ndarray:
        """Score cross-attention pairs with local positions for proximity eval."""
        if len(src) == 0:
            return np.zeros(0, dtype=np.float32)

        cfg = self.cfg
        src = src.to(self.device, dtype=torch.long)
        tgt = tgt.to(self.device, dtype=torch.long)
        was_training = self.model.training
        self.model.eval()
        scores_out = []
        pair_chunk = max(
            1,
            int(getattr(self.model.cross_scorer, "chunk_size", 64)),
        )

        try:
            with self._eval_compile_guard():
                for start in range(0, len(src), pair_chunk):
                    end = min(start + pair_chunk, len(src))
                    s = src[start:end]
                    t = tgt[start:end]
                    unique = torch.unique(torch.cat([s, t], dim=0))
                    local_map = torch.full(
                        (len(self.dataset),), -1, dtype=torch.long,
                        device=self.device,
                    )
                    local_map[unique] = torch.arange(
                        len(unique), dtype=torch.long, device=self.device)
                    local_src = local_map[s]
                    local_tgt = local_map[t]

                    token_budget = self._varlen_chunk_token_budget(
                        min(self.cfg.batch_size, max(len(unique), 1)))
                    if cfg.hybrid_cross_scorer:
                        h_chunk, m_chunk, conn_chunk = self._encode_hidden_conn_subset(
                            unique,
                            token_budget=token_budget,
                            require_grad=False,
                        )
                    else:
                        h_chunk, m_chunk = self._encode_hidden_subset(
                            unique,
                            token_budget=token_budget,
                            require_grad=False,
                        )
                        conn_chunk = None

                    self._set_cross_attn_positions_for_indices(
                        unique, max_tokens=h_chunk.shape[1])

                    if cfg.hybrid_cross_scorer:
                        param_device = self.model.hybrid_cross.alpha_logit.device
                        param_dtype = next(
                            self.model.hybrid_cross.conn_scorer.parameters()
                        ).dtype
                        conn_chunk = conn_chunk.to(
                            param_device, dtype=param_dtype, non_blocking=True)
                        src_emb, tgt_emb = self.model.hybrid_cross.conn_scorer(conn_chunk)
                        pooled = self.model.hybrid_cross.conn_scorer.score(
                            src_emb[local_src], tgt_emb[local_tgt])
                        cross = self.model.hybrid_cross.cross_scorer.score_pairs(
                            h_chunk, m_chunk, local_src, local_tgt)
                        if arbor_override is None:
                            arbor_eval = self._arbor_overlap_for_pairs(s, t)
                        else:
                            arbor_eval = torch.full(
                                (len(s),), float(arbor_override),
                                dtype=torch.float32)
                        scores = self.model.hybrid_cross._fuse(
                            pooled, cross, local_src, local_tgt,
                            arbor_overlap=arbor_eval)
                    else:
                        if not cfg.concat_arbor_overlap:
                            arbor_eval = None
                        elif arbor_override is None:
                            arbor_eval = self._arbor_overlap_for_pairs(s, t)
                        else:
                            arbor_eval = torch.full(
                                (len(s),), float(arbor_override),
                                dtype=torch.float32)
                        scores = self.model.cross_scorer.score_pairs(
                            h_chunk, m_chunk, local_src, local_tgt,
                            arbor_overlap=arbor_eval)
                    scores_out.append(scores.detach().cpu())
        finally:
            if self.model.cross_scorer is not None:
                self.model.cross_scorer._node_positions = None
            if was_training:
                self.model.train()

        return torch.cat(scores_out, dim=0).numpy()

    @torch.no_grad()
    def _score_pairs(
        self,
        encoded,
        src: torch.Tensor,
        tgt: torch.Tensor,
        arbor_override: Optional[float] = None,
    ) -> np.ndarray:
        """Score arbitrary pair indices using pre-computed encoded data.

        Abstracts over pooled / cross-attention / hybrid-cross scorer modes.

        Args:
            encoded: output from _encode_all().
            src: (P,) long tensor of source neuron indices.
            tgt: (P,) long tensor of target neuron indices.

        Returns:
            (P,) numpy array of logit scores.
        """
        cfg = self.cfg
        if cfg.cross_attention_scorer:
            if self._cross_attn_eval_needs_on_the_fly():
                return self._score_pairs_cross_attn_on_the_fly(
                    src, tgt, arbor_override=arbor_override)
            # Clear training-subset positions (size S) — eval uses full M.
            if self.model.cross_scorer is not None:
                self.model.cross_scorer._node_positions = None
            self.model.eval()
            if cfg.hybrid_cross_scorer:
                all_emb, all_hidden, all_mask = encoded
                pooled_parts = []
                param_device = self.model.hybrid_cross.alpha_logit.device
                param_dtype = next(self.model.hybrid_cross.conn_scorer.parameters()).dtype
                pair_chunk = max(
                    1, int(getattr(self.model.hybrid_cross.cross_scorer, "chunk_size", 64)))
                for start in range(0, len(src), pair_chunk):
                    end = min(start + pair_chunk, len(src))
                    s = src[start:end]
                    t = tgt[start:end]
                    unique = torch.unique(torch.cat([s, t], dim=0))
                    local_map = torch.full(
                        (all_emb.shape[0],), -1, dtype=torch.long, device=s.device,
                    )
                    local_map[unique] = torch.arange(len(unique), device=s.device)
                    emb_chunk = all_emb[unique.cpu()].to(
                        param_device, dtype=param_dtype, non_blocking=True,
                    )
                    src_emb, tgt_emb = self.model.hybrid_cross.conn_scorer(emb_chunk)
                    pooled_parts.append(self.model.hybrid_cross.conn_scorer.score(
                        src_emb[local_map[s]], tgt_emb[local_map[t]],
                    ))
                pooled = torch.cat(pooled_parts, dim=0)
                cross = self.model.hybrid_cross.cross_scorer.score_pairs(
                    all_hidden, all_mask, src, tgt)
                # Route through _fuse so arbor-overlap fusion is honored
                # at eval time too. src/tgt here are GLOBAL neuron
                # indices (sample_batch returns global indices into
                # neuron_ids), so arbor lookup gets the right cells.
                if arbor_override is None:
                    arbor_eval = self._arbor_overlap_for_pairs(src, tgt)
                else:
                    arbor_eval = torch.full(
                        (len(src),), float(arbor_override),
                        dtype=torch.float32)
                scores = self.model.hybrid_cross._fuse(
                    pooled, cross, src, tgt, arbor_overlap=arbor_eval)
            else:
                all_hidden, all_mask = encoded
                if not cfg.concat_arbor_overlap:
                    arbor_eval = None
                elif arbor_override is None:
                    arbor_eval = self._arbor_overlap_for_pairs(src, tgt)
                else:
                    arbor_eval = torch.full(
                        (len(src),), float(arbor_override),
                        dtype=torch.float32)
                scores = self.model.cross_scorer.score_pairs(
                    all_hidden, all_mask, src, tgt,
                    arbor_overlap=arbor_eval)
            self.model.train()
        else:
            src_emb, tgt_emb = self.model.conn_scorer(encoded)
            scores = self.model.conn_scorer.score(
                src_emb[src], tgt_emb[tgt])
        return scores.cpu().numpy()

    def _ensure_weak_pairs_loaded(self):
        """Lazy-load weak connections for stratified eval."""
        if self._weak_pairs_loaded:
            return
        self._weak_pairs_loaded = True

        conn = self.conn_target
        if not (hasattr(conn, 'neuron_ids') and len(conn.neuron_ids) > 1000):
            return

        try:
            from connectoformer.loaders import (
                get_startup_cache_paths,
                load_weak_connection_cache,
                load_weak_connections,
            )

            cache_path = get_startup_cache_paths(self.cfg.cache_dir)["weak_connections"]
            cache = load_weak_connection_cache(str(cache_path))
            if cache is not None:
                cache_rids = cache["neuron_ids"].cpu().numpy()
                pre_idx = cache["pre_idx"].cpu().numpy().astype(np.int64, copy=False)
                post_idx = cache["post_idx"].cpu().numpy().astype(np.int64, copy=False)
                current_rids = np.asarray(conn.neuron_ids, dtype=np.int64)

                if not np.array_equal(current_rids, cache_rids):
                    base_to_current = np.full(len(cache_rids), -1, dtype=np.int64)
                    pos = np.searchsorted(cache_rids, current_rids)
                    pos_safe = np.clip(pos, 0, len(cache_rids) - 1)
                    valid = (
                        (pos < len(cache_rids))
                        & (cache_rids[pos_safe] == current_rids)
                    )
                    base_to_current[pos[valid]] = np.arange(len(current_rids))[valid]
                    pre_idx = base_to_current[pre_idx]
                    post_idx = base_to_current[post_idx]
                    keep = (pre_idx >= 0) & (post_idx >= 0) & (pre_idx != post_idx)
                    pre_idx = pre_idx[keep]
                    post_idx = post_idx[keep]

                if len(pre_idx) > 0:
                    lo = np.minimum(pre_idx, post_idx)
                    hi = np.maximum(pre_idx, post_idx)
                    keys = lo * self._undirected_pos_keys_M + hi
                    pos_keys = self._undirected_pos_keys_sorted.detach().cpu().numpy()
                    insert_pos = np.searchsorted(pos_keys, keys)
                    insert_pos = np.clip(insert_pos, 0, max(len(pos_keys) - 1, 0))
                    not_pos = (
                        np.ones(len(keys), dtype=bool)
                        if len(pos_keys) == 0
                        else pos_keys[insert_pos] != keys
                    )
                    pre_idx = pre_idx[not_pos]
                    post_idx = post_idx[not_pos]

                if len(pre_idx) > 0:
                    self._weak_pairs = np.stack([pre_idx, post_idx], axis=1)
                    print(f"  Weak connections for eval: {len(self._weak_pairs):,} pairs "
                          f"(1-4 synapses, excluding strong positives)")
                return

            weak_rids = load_weak_connections(neuron_ids=set(conn.neuron_ids))
            rid_to_idx = {rid: i for i, rid in enumerate(conn.neuron_ids)}
            pos_set = conn._pos_set
            weak_idx_pairs = []
            for pre_rid, post_rid in weak_rids:
                i, j = rid_to_idx.get(pre_rid), rid_to_idx.get(post_rid)
                if i is not None and j is not None and i != j:
                    pair = (min(i, j), max(i, j))
                    if pair not in pos_set:
                        weak_idx_pairs.append((i, j))
            if weak_idx_pairs:
                self._weak_pairs = np.asarray(weak_idx_pairs, dtype=np.int64)
                print(f"  Weak connections for eval: {len(self._weak_pairs):,} pairs "
                      f"(1-4 synapses, excluding strong positives)")
        except Exception as e:
            print(f"  NOTE: Weak connections not loaded ({e})")

    def _load_metadata_for_eval(self):
        """Lazy-load cell type, connectivity tag, and flow metadata for eval-only metrics."""
        if self._metadata_loaded:
            return
        self._metadata_loaded = True

        conn = self.conn_target
        if not (hasattr(conn, 'neuron_ids') and len(conn.neuron_ids) > 1000):
            return

        try:
            from connectoformer.loaders import (
                get_startup_cache_paths,
                load_eval_metadata_cache,
            )

            cache_path = get_startup_cache_paths(self.cfg.cache_dir)["eval_metadata"]
            cache = load_eval_metadata_cache(str(cache_path))
            if cache is not None:
                cache_rids = cache["neuron_ids"].cpu().numpy()
                current_rids = np.asarray(conn.neuron_ids, dtype=np.int64)
                pos = np.searchsorted(cache_rids, current_rids)
                pos_safe = np.clip(pos, 0, len(cache_rids) - 1)
                valid = (
                    (pos < len(cache_rids))
                    & (cache_rids[pos_safe] == current_rids)
                )
                M = len(current_rids)

                cell_type_ids = np.full(M, -1, dtype=np.int64)
                cell_type_cache = cache["cell_type_ids"].cpu().numpy().astype(np.int64)
                cell_type_ids[valid] = cell_type_cache[pos[valid]]
                n_known = int((cell_type_ids >= 0).sum())
                if n_known > 0:
                    type_names = list(cache.get("cell_type_names", []))
                    self._cell_type_ids = cell_type_ids
                    self._cell_type_names = {i: name for i, name in enumerate(type_names)}
                    print(f"  Cell types for eval: {n_known:,} neurons, "
                          f"{len(type_names):,} types")

                tag_matrix = np.zeros((M, 0), dtype=bool)
                tag_names = list(cache.get("tag_names", []))
                if tag_names:
                    tag_cache = cache["tag_matrix"].cpu().numpy().astype(bool)
                    tag_matrix = np.zeros((M, len(tag_names)), dtype=bool)
                    tag_matrix[valid] = tag_cache[pos[valid]]
                    n_tagged = int(tag_matrix.any(axis=1).sum())
                    if n_tagged > 0:
                        self._tag_matrix = tag_matrix
                        self._tag_names = tag_names
                        print(f"  Connectivity tags for eval: {n_tagged:,} neurons with tags")

                flow_labels = np.full(M, -1, dtype=np.int64)
                flow_cache = cache["flow_labels"].cpu().numpy().astype(np.int64)
                flow_labels[valid] = flow_cache[pos[valid]]
                n_known = int((flow_labels >= 0).sum())
                if n_known > 0:
                    self._flow_labels = flow_labels
                    print(f"  Flow labels for eval: {n_known:,} neurons "
                          f"(intrinsic={int((flow_labels==0).sum()):,}, "
                          f"afferent={int((flow_labels==1).sum()):,}, "
                          f"efferent={int((flow_labels==2).sum()):,})")
                return
        except Exception as e:
            print(f"  NOTE: Cached eval metadata not loaded ({e})")

        try:
            import pandas as pd
            from connectoformer.paths import FLYWIRE_FILES
        except ImportError:
            return

        rid_to_idx = {rid: i for i, rid in enumerate(conn.neuron_ids)}
        M = len(conn.neuron_ids)

        try:
            ct_df = pd.read_csv(FLYWIRE_FILES["cell_types"])
            type_to_id = {}
            cell_type_ids = np.full(M, -1, dtype=np.int64)
            for _, row in ct_df.iterrows():
                rid = row["root_id"]
                idx = rid_to_idx.get(rid)
                if idx is None:
                    continue
                ptype = row.get("primary_type")
                if pd.isna(ptype) or str(ptype).strip() == "":
                    continue
                ptype = str(ptype).strip()
                if ptype not in type_to_id:
                    type_to_id[ptype] = len(type_to_id)
                cell_type_ids[idx] = type_to_id[ptype]
            n_known = int((cell_type_ids >= 0).sum())
            if n_known > 0:
                self._cell_type_ids = cell_type_ids
                self._cell_type_names = {v: k for k, v in type_to_id.items()}
                print(f"  Cell types for eval: {n_known:,} neurons, "
                      f"{len(type_to_id):,} types")
        except Exception as e:
            print(f"  NOTE: Cell types not loaded ({e})")

        tag_names = ["reciprocal", "feedforward_loop_participant",
                     "rich_club", "3_cycle_participant"]
        try:
            tag_df = pd.read_csv(FLYWIRE_FILES["connectivity_tags"])
            tag_matrix = np.zeros((M, len(tag_names)), dtype=bool)
            for _, row in tag_df.iterrows():
                rid = row["root_id"]
                idx = rid_to_idx.get(rid)
                if idx is None:
                    continue
                tag_str = row.get("connectivity_tag", "")
                if pd.isna(tag_str):
                    continue
                tags = {t.strip() for t in str(tag_str).replace('"', '').split(",")}
                for j, name in enumerate(tag_names):
                    if name in tags:
                        tag_matrix[idx, j] = True
            n_tagged = int(tag_matrix.any(axis=1).sum())
            if n_tagged > 0:
                self._tag_matrix = tag_matrix
                self._tag_names = tag_names
                print(f"  Connectivity tags for eval: {n_tagged:,} neurons with tags")
        except Exception as e:
            print(f"  NOTE: Connectivity tags not loaded ({e})")

        flow_map = {"intrinsic": 0, "afferent": 1, "efferent": 2}
        try:
            cls_df = pd.read_csv(FLYWIRE_FILES["classification"])
            flow_labels = np.full(M, -1, dtype=np.int64)
            for _, row in cls_df.iterrows():
                rid = row["root_id"]
                idx = rid_to_idx.get(rid)
                if idx is None:
                    continue
                flow = row.get("flow")
                if pd.isna(flow):
                    continue
                flow_int = flow_map.get(str(flow).strip())
                if flow_int is not None:
                    flow_labels[idx] = flow_int
            n_known = int((flow_labels >= 0).sum())
            if n_known > 0:
                self._flow_labels = flow_labels
                print(f"  Flow labels for eval: {n_known:,} neurons "
                      f"(intrinsic={int((flow_labels==0).sum()):,}, "
                      f"afferent={int((flow_labels==1).sum()):,}, "
                      f"efferent={int((flow_labels==2).sum()):,})")
        except Exception as e:
            print(f"  NOTE: Flow labels not loaded ({e})")

    def _ensure_arbor_overlap_loaded(self):
        """Lazy-load arbor-overlap scorer for overlap-hard-negative eval."""
        if self._arbor_overlap_loaded:
            return
        self._arbor_overlap_loaded = True

        conn = self.conn_target
        if not (
            self._soma_positions_raw is not None
            and hasattr(conn, "neuron_ids")
            and len(conn.neuron_ids) > 1000
        ):
            return

        try:
            from connectoformer.paths import FLYWIRE_DATA_DIR
            from .baselines import (
                load_or_build_arbor_overlap_csr,
                make_arbor_overlap_scorer,
            )

            swc_dir = self.cfg.swc_dir or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
            cache_dir = self.cfg.cache_dir or str(FLYWIRE_DATA_DIR)
            R = int(
                getattr(
                    self.cfg,
                    "concat_arbor_overlap_resolution",
                    getattr(self.cfg, "arbor_overlap_resolution", 128),
                )
                if getattr(self.cfg, "concat_arbor_overlap", False)
                else getattr(self.cfg, "arbor_overlap_resolution", 128)
            )
            cache_path = os.path.join(cache_dir, f"arbor_overlap_R{R}.pt")

            csr_matrix = load_or_build_arbor_overlap_csr(
                neuron_ids=list(conn.neuron_ids),
                swc_dir=swc_dir,
                soma_positions_raw=self._soma_positions_raw,
                grid_resolution=R,
                cache_path=cache_path,
                n_workers=4,
            )
            self._arbor_overlap_scorer_fn = make_arbor_overlap_scorer(csr_matrix)
        except Exception as e:
            print(f"  NOTE: Arbor-overlap scorer not loaded ({e})")

    def _evaluate_metadata(self, encoded) -> dict:
        """Compute metadata-based eval metrics from pooled embeddings.

        Args:
            encoded: pre-computed from _encode_all().

        Returns:
            dict with all metadata metrics (may be empty).
        """
        self._load_metadata_for_eval()

        def _conn_repr_to_metadata_embedding(conn_repr: torch.Tensor) -> np.ndarray:
            """Convert connectivity representations to 2D embeddings for probes.

            Standard pooled scorers expose ``(M, E)`` tensors. Learned-summary
            scorers expose ``(M, S, D)`` summary slots; for metadata probes we
            collapse them to a single neuron embedding by averaging across slots.
            """
            if conn_repr.dim() == 3:
                conn_repr = conn_repr.mean(dim=1)
            elif conn_repr.dim() != 2:
                raise ValueError(
                    f"Expected 2D or 3D connectivity representation for metadata eval, "
                    f"got shape {tuple(conn_repr.shape)}"
                )
            return conn_repr.cpu().numpy()

        # Extract pooled embeddings (M, E) from encoded.
        cfg = self.cfg
        if cfg.cross_attention_scorer:
            if cfg.hybrid_cross_scorer:
                embeddings = _conn_repr_to_metadata_embedding(encoded[0])
            else:
                # Mean-pool hidden states over valid nodes.
                all_hidden, all_mask = encoded  # (M,K,D), (M,K)
                mask_f = all_mask.float().unsqueeze(-1)  # (M, K, 1)
                pooled = (all_hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)
                embeddings = pooled.cpu().numpy()
        else:
            embeddings = _conn_repr_to_metadata_embedding(encoded)

        train_mask = self._morpho_train_mask.cpu().numpy()
        results = {}

        if self._cell_type_ids is not None:
            results.update(cell_type_retrieval(embeddings, self._cell_type_ids))

        if self._tag_matrix is not None:
            results.update(connectivity_tag_probe(
                embeddings, self._tag_matrix, self._tag_names, train_mask))

        if self._flow_labels is not None:
            results.update(flow_classification_probe(
                embeddings, self._flow_labels, train_mask))

        return results

    @torch.no_grad()
    def _arbor_overlap_for_pairs(self, src_global, tgt_global):
        """Return a (P,) torch tensor of arbor overlap for the given
        GLOBAL neuron indices. Returns None when arbor fusion is not
        configured. The result lives on CPU (caller moves to device
        as needed).
        """
        if getattr(self, "_arbor_lookup_global", None) is None:
            return None
        return self._arbor_lookup_global(src_global, tgt_global)

    def _evaluate_stratified(self, split: str, encoded) -> dict:
        """Compute stratified evaluation metrics on a split.

        Delegates to the shared ``evaluate_all_stratified()`` function.

        Args:
            split: "train" or "test".
            encoded: pre-computed from _encode_all().

        Returns:
            dict with all computed stratified metrics.
        """
        self._ensure_weak_pairs_loaded()
        self._ensure_arbor_overlap_loaded()
        scorer_fn = lambda s, t: self._score_pairs(encoded, s, t)
        eval_seed = self._eval_seed(split)
        metrics = evaluate_all_stratified(
            scorer_fn,
            self.conn_target,
            self.dataset.soma_positions.cpu().numpy(),
            self.dataset.neuroblast_ids.cpu().numpy(),
            self.device,
            self.cfg.eval_n_pos,
            self.cfg.eval_n_neg,
            weak_pairs=self._weak_pairs,
            split=split,
            arbor_overlap_scorer_fn=self._arbor_overlap_scorer_fn,
            eval_seed=eval_seed,
        )
        if (split == "test"
                and getattr(self.cfg, "concat_arbor_overlap", False)
                and getattr(self.cfg, "cross_attention_scorer", False)):
            diag_keys = (
                "auroc", "ap", "uniform_auroc", "uniform_ap",
                "hard_neg_auroc", "hard_neg_ap",
                "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
                "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
                "skeleton_hard_neg_auroc", "skeleton_hard_neg_ap",
                "cross_nb_auroc", "cross_nb_ap",
            )

            no_arbor_scorer = lambda s, t: self._score_pairs(
                encoded, s, t, arbor_override=0.0)
            no_arbor_metrics = evaluate_all_stratified(
                no_arbor_scorer,
                self.conn_target,
                self.dataset.soma_positions.cpu().numpy(),
                self.dataset.neuroblast_ids.cpu().numpy(),
                self.device,
                self.cfg.eval_n_pos,
                self.cfg.eval_n_neg,
                weak_pairs=self._weak_pairs,
                split=split,
                arbor_overlap_scorer_fn=self._arbor_overlap_scorer_fn,
                eval_seed=eval_seed,
            )
            for key in diag_keys:
                if key in no_arbor_metrics:
                    metrics[f"no_arbor_{key}"] = no_arbor_metrics[key]

            if self._arbor_overlap_scorer_fn is not None:
                arbor_only_scorer = lambda s, t: np.asarray(
                    self._arbor_overlap_scorer_fn(s, t), dtype=np.float32)
                arbor_only_metrics = evaluate_all_stratified(
                    arbor_only_scorer,
                    self.conn_target,
                    self.dataset.soma_positions.cpu().numpy(),
                    self.dataset.neuroblast_ids.cpu().numpy(),
                    self.device,
                    self.cfg.eval_n_pos,
                    self.cfg.eval_n_neg,
                    weak_pairs=self._weak_pairs,
                    split=split,
                    arbor_overlap_scorer_fn=self._arbor_overlap_scorer_fn,
                    eval_seed=eval_seed,
                )
                for key in diag_keys:
                    if key in arbor_only_metrics:
                        metrics[f"arbor_only_{key}"] = arbor_only_metrics[key]
        return metrics

    @torch.no_grad()
    def _evaluate_synapse_node(self, encoded) -> dict:
        """Evaluate per-node synapse location prediction.

        For test positive pairs with synapse data, predicts per-node
        synapse scores and computes AUROC, precision@K, recall@K.

        Args:
            encoded: pre-computed from _encode_all().

        Returns:
            dict with syn_node_auroc, syn_node_pre_auroc, syn_node_post_auroc,
            syn_node_precision_at_10, syn_node_recall_at_10, syn_node_n_pairs.
        """
        self._ensure_synapse_node_cache()
        if (self._synapse_node_cache is None
                or self.model.cross_scorer is None
                or not self.cfg.cross_attention_scorer):
            return {}

        cfg = self.cfg
        conn_target = self.conn_target

        # Get hidden states and mask.
        if cfg.cross_attention_scorer:
            if cfg.hybrid_cross_scorer:
                _, hidden_states, node_mask = encoded
            else:
                hidden_states, node_mask = encoded
        else:
            # Pooled scorer: need to re-encode with hidden states.
            # Re-encode all neurons to get hidden states.
            hidden_states = None

        # Sample test positive pairs first, then encode only the neurons we need.
        from .synapse_node_labels import lookup_pair_node_labels

        pos_src, pos_tgt = self._sample_eval_pairs("test")[:2]

        # For pooled scorer, _encode_all doesn't return hidden states.
        # Encode pairs on-the-fly in small chunks to avoid varlen OOM.
        from .synapse_node_labels import lookup_pair_node_labels

        pos_src_global = pos_src
        pos_tgt_global = pos_tgt

        # Look up labels with a K large enough to capture most synapses.
        # For varlen, use varlen_max_k (or max_branch_segments if no cap).
        if cfg.variable_length_branches:
            K_label = cfg.varlen_max_k if cfg.varlen_max_k > 0 else cfg.max_branch_segments
        else:
            K_label = cfg.k_branches if cfg.use_branch_tokens else cfg.k_nodes
        pos_src_lookup = self._map_synapse_node_query_indices(pos_src_global)
        pos_tgt_lookup = self._map_synapse_node_query_indices(pos_tgt_global)
        pre_labels, post_labels, has_data = lookup_pair_node_labels(
            self._synapse_node_cache, pos_src_lookup, pos_tgt_lookup,
            K=K_label)

        # Filter to pairs with enough synapses for meaningful eval
        # (matches training filter).
        if has_data.any():
            min_syn = int(getattr(cfg, "synapse_node_min_syn", 5))
            syn_count = (pre_labels.sum(dim=1) + post_labels.sum(dim=1))
            has_data = has_data & (syn_count >= min_syn).cpu()

        if not has_data.any():
            return {}

        valid_idx = has_data.nonzero(as_tuple=True)[0]
        n_eval = min(128, len(valid_idx))
        if n_eval < len(valid_idx):
            valid_idx = self._select_deterministic_subset(
                valid_idx, n_eval, self._eval_seed("test", offset=302),
            )

        src_eval_global = pos_src_global[valid_idx]
        tgt_eval_global = pos_tgt_global[valid_idx]
        pre_lab = pre_labels[valid_idx]
        post_lab = post_labels[valid_idx]

        # Encode + predict per-pair in small chunks (avoids holding all hidden states).
        chunk_size = 64
        all_pre_scores = []
        all_post_scores = []
        all_pre_masks = []
        all_post_masks = []
        all_pre_labels = []
        all_post_labels = []
        all_pre_positions = []
        all_post_positions = []
        pre_survival = []
        post_survival = []
        pre_lost_all = []
        post_lost_all = []
        pre_full_counts = []
        post_full_counts = []
        pre_selected_counts = []
        post_selected_counts = []

        self.model.eval()
        # Clear training-subset positions — eval re-encodes per-chunk.
        if self.model.cross_scorer is not None:
            self.model.cross_scorer._node_positions = None
        with self._eval_compile_guard():
            for cs in range(0, n_eval, chunk_size):
                ce = min(cs + chunk_size, n_eval)
                # Get unique neurons in this chunk.
                chunk_src = src_eval_global[cs:ce]
                chunk_tgt = tgt_eval_global[cs:ce]
                chunk_unique = torch.unique(torch.cat([chunk_src, chunk_tgt]))

                # Encode just these neurons under the syn-node token budget.
                h_chunk, chunk_mask = self._encode_hidden_subset(
                    chunk_unique,
                    token_budget=self._varlen_chunk_token_budget(self.cfg.batch_size),
                    require_grad=False,
                )
                if self._cross_attn_needs_positions():
                    self._set_cross_attn_positions_for_indices(
                        chunk_unique, max_tokens=h_chunk.shape[1])

                # Build local index map for this chunk.
                local_map = torch.full((len(self.dataset),), -1, dtype=torch.long,
                                       device=self.device)
                local_map[chunk_unique] = torch.arange(len(chunk_unique), device=self.device)

                local_src = local_map[chunk_src]
                local_tgt = local_map[chunk_tgt]

                # Predict scores for this chunk of neuron pairs.
                with torch.no_grad():
                    result = self.model.cross_scorer.score_pairs_with_marginals(
                        h_chunk.float(), chunk_mask, local_src, local_tgt,
                        return_selection=True)
                    _, pre_sc, post_sc = result[:3]
                    src_sel_idx = result[3]  # (C, K_sel) selected token indices
                    tgt_sel_idx = result[4]
                    sel_src_mask = result[5]  # scorer-selected mask (K=score_k)
                    sel_tgt_mask = result[6]
                all_pre_scores.append(pre_sc.cpu())
                all_post_scores.append(post_sc.cpu())
                # Use scorer-selected masks (K=score_k), not raw varlen masks.
                src_mask = sel_src_mask.cpu() if sel_src_mask is not None else chunk_mask[local_src].cpu()
                tgt_mask = sel_tgt_mask.cpu() if sel_tgt_mask is not None else chunk_mask[local_tgt].cpu()
                all_pre_masks.append(src_mask)
                all_post_masks.append(tgt_mask)

                # Remap labels to match scorer-selected token order.
                chunk_pre_lab = pre_lab[cs:ce]
                chunk_post_lab = post_lab[cs:ce]
                gathered_pre, _ = self.model.cross_scorer._gather_label_tokens(
                    chunk_pre_lab, src_sel_idx, sel_src_mask)
                gathered_post, _ = self.model.cross_scorer._gather_label_tokens(
                    chunk_post_lab, tgt_sel_idx, sel_tgt_mask)
                all_pre_labels.append(gathered_pre.cpu())
                all_post_labels.append(gathered_post.cpu())

                # Diagnostics: how much synapse supervision survives scorer-side
                # token selection? This directly tests whether post-side
                # localization is disadvantaged by score_k subsampling.
                full_src_mask = chunk_mask[local_src].detach().cpu()
                full_tgt_mask = chunk_mask[local_tgt].detach().cpu()
                pre_full_k = min(chunk_pre_lab.shape[1], full_src_mask.shape[1])
                post_full_k = min(chunk_post_lab.shape[1], full_tgt_mask.shape[1])
                pre_full = (
                    chunk_pre_lab[:, :pre_full_k].float()
                    * full_src_mask[:, :pre_full_k].float()
                ).sum(dim=1)
                post_full = (
                    chunk_post_lab[:, :post_full_k].float()
                    * full_tgt_mask[:, :post_full_k].float()
                ).sum(dim=1)
                pre_sel = gathered_pre.float().sum(dim=1)
                post_sel = gathered_post.float().sum(dim=1)
                pre_has = pre_full > 0
                post_has = post_full > 0
                if pre_has.any():
                    pre_survival.extend((pre_sel[pre_has] / pre_full[pre_has].clamp(min=1)).tolist())
                    pre_lost_all.extend((pre_sel[pre_has] <= 0).float().tolist())
                    pre_full_counts.extend(pre_full[pre_has].tolist())
                    pre_selected_counts.extend(pre_sel[pre_has].tolist())
                if post_has.any():
                    post_survival.extend((post_sel[post_has] / post_full[post_has].clamp(min=1)).tolist())
                    post_lost_all.extend((post_sel[post_has] <= 0).float().tolist())
                    post_full_counts.extend(post_full[post_has].tolist())
                    post_selected_counts.extend(post_sel[post_has].tolist())

                pos_local = getattr(self.model.cross_scorer, "_node_positions", None)
                if pos_local is not None:
                    pre_pos, _ = self.model.cross_scorer._gather_selected_positions(
                        local_src, src_sel_idx, sel_src_mask,
                        torch.device("cpu"), torch.float32)
                    post_pos, _ = self.model.cross_scorer._gather_selected_positions(
                        local_tgt, tgt_sel_idx, sel_tgt_mask,
                        torch.device("cpu"), torch.float32)
                    if pre_pos is not None and post_pos is not None:
                        all_pre_positions.append(pre_pos.cpu())
                        all_post_positions.append(post_pos.cpu())

                del h_chunk  # free memory

        # Pad scores, masks, and labels to common K for metric computation.
        max_k_score = max(s.shape[1] for s in all_pre_scores)
        def _pad_scores(scores_list):
            padded = []
            for s in scores_list:
                if s.shape[1] < max_k_score:
                    s = torch.cat([s, s.new_full((s.shape[0], max_k_score - s.shape[1]), -1e8)], dim=1)
                padded.append(s)
            return torch.cat(padded, dim=0)

        pre_scores = _pad_scores(all_pre_scores)
        post_scores = _pad_scores(all_post_scores)

        def _pad_masks(mask_list):
            padded = []
            for m in mask_list:
                if m.shape[1] < max_k_score:
                    pad = m.new_zeros((m.shape[0], max_k_score - m.shape[1]))
                    m = torch.cat([m, pad], dim=1)
                padded.append(m)
            return torch.cat(padded, dim=0)

        pre_valid_mask = _pad_masks(all_pre_masks)
        post_valid_mask = _pad_masks(all_post_masks)

        # Labels already gathered to scorer-selected order; pad to common K.
        def _pad_labels(label_list):
            padded = []
            for lb in label_list:
                if lb.shape[1] < max_k_score:
                    lb = torch.cat([lb, lb.new_zeros(lb.shape[0], max_k_score - lb.shape[1])], dim=1)
                padded.append(lb)
            return torch.cat(padded, dim=0)

        pre_lab = _pad_labels(all_pre_labels)
        post_lab = _pad_labels(all_post_labels)

        def _pad_positions(pos_list):
            if not pos_list:
                return None
            padded = []
            for p in pos_list:
                if p.shape[1] < max_k_score:
                    pad = p.new_zeros((p.shape[0], max_k_score - p.shape[1], 3))
                    p = torch.cat([p, pad], dim=1)
                padded.append(p)
            return torch.cat(padded, dim=0)

        pre_pos = _pad_positions(all_pre_positions)
        post_pos = _pad_positions(all_post_positions)

        # Compute metrics per pair, then average.
        from sklearn.metrics import roc_auc_score

        pre_aurocs = []
        post_aurocs = []
        pre_p10 = []
        post_p10 = []
        pre_r10 = []
        post_r10 = []

        src_mask = pre_valid_mask.numpy()
        tgt_mask = post_valid_mask.numpy()
        pre_scores_np = pre_scores.numpy()
        post_scores_np = post_scores.numpy()
        pre_lab_np = pre_lab.numpy()
        post_lab_np = post_lab.numpy()
        pre_pos_np = pre_pos.numpy() if pre_pos is not None else None
        post_pos_np = post_pos.numpy() if post_pos is not None else None

        def _stable_logsumexp(values: np.ndarray) -> float:
            if values.size == 0:
                return float("-inf")
            vmax = float(values.max())
            return vmax + float(np.log(np.exp(values - vmax).sum()))

        for i in range(n_eval):
            # Pre-synaptic side.
            m = src_mask[i]
            if m.sum() > 0 and pre_lab_np[i, m].sum() > 0 and pre_lab_np[i, m].sum() < m.sum():
                try:
                    pre_aurocs.append(roc_auc_score(pre_lab_np[i, m], pre_scores_np[i, m]))
                except ValueError:
                    pass
                # Precision/recall @10.
                topk = min(10, int(m.sum()))
                top_idx = pre_scores_np[i, m].argsort()[-topk:]
                n_pos_in_top = pre_lab_np[i, m][top_idx].sum()
                pre_p10.append(n_pos_in_top / topk)
                total_pos = pre_lab_np[i, m].sum()
                pre_r10.append(n_pos_in_top / max(total_pos, 1))

            # Post-synaptic side.
            m = tgt_mask[i]
            if m.sum() > 0 and post_lab_np[i, m].sum() > 0 and post_lab_np[i, m].sum() < m.sum():
                try:
                    post_aurocs.append(roc_auc_score(post_lab_np[i, m], post_scores_np[i, m]))
                except ValueError:
                    pass
                topk = min(10, int(m.sum()))
                top_idx = post_scores_np[i, m].argsort()[-topk:]
                n_pos_in_top = post_lab_np[i, m][top_idx].sum()
                post_p10.append(n_pos_in_top / topk)
                total_pos = post_lab_np[i, m].sum()
                post_r10.append(n_pos_in_top / max(total_pos, 1))

        # Soft recall: for each synapse, is ANY of the top-K scored nodes
        # within `soft_radius` hops in the token sequence? (BFS-adjacent tokens
        # are spatially nearby, so index proximity ≈ spatial proximity.)
        soft_radius = 3  # tokens within ±3 positions of the labeled node
        pre_soft_r10 = []
        post_soft_r10 = []
        pre_phys_soft_r10 = []
        post_phys_soft_r10 = []
        phys_radius = float(getattr(cfg, "synapse_node_eval_phys_radius", 0.05))
        for i in range(n_eval):
            for side_mask, side_lab, side_scores, soft_list in [
                (src_mask[i], pre_lab_np[i], pre_scores_np[i], pre_soft_r10),
                (tgt_mask[i], post_lab_np[i], post_scores_np[i], post_soft_r10),
            ]:
                m = side_mask
                if m.sum() == 0 or side_lab[m].sum() == 0:
                    continue
                valid_idx = np.where(m)[0]
                topk = min(10, len(valid_idx))
                top_positions = valid_idx[side_scores[m].argsort()[-topk:]]
                syn_positions = valid_idx[side_lab[m] > 0]
                # For each synapse, check if any top-K node is within soft_radius.
                hits = 0
                for sp in syn_positions:
                    if np.any(np.abs(top_positions.astype(int) - int(sp)) <= soft_radius):
                        hits += 1
                soft_list.append(hits / max(len(syn_positions), 1))

            if phys_radius > 0 and pre_pos_np is not None and post_pos_np is not None:
                for side_mask, side_lab, side_scores, side_pos, soft_list in [
                    (src_mask[i], pre_lab_np[i], pre_scores_np[i], pre_pos_np[i],
                     pre_phys_soft_r10),
                    (tgt_mask[i], post_lab_np[i], post_scores_np[i], post_pos_np[i],
                     post_phys_soft_r10),
                ]:
                    m = side_mask
                    if m.sum() == 0 or side_lab[m].sum() == 0:
                        continue
                    valid_idx = np.where(m)[0]
                    topk = min(10, len(valid_idx))
                    top_positions = valid_idx[side_scores[m].argsort()[-topk:]]
                    syn_positions = valid_idx[side_lab[m] > 0]
                    top_xyz = side_pos[top_positions]
                    syn_xyz = side_pos[syn_positions]
                    if len(top_xyz) == 0 or len(syn_xyz) == 0:
                        continue
                    dist = np.linalg.norm(
                        syn_xyz[:, None, :] - top_xyz[None, :, :],
                        axis=-1,
                    )
                    soft_list.append(float((dist.min(axis=1) <= phys_radius).mean()))

        results = {"syn_node_n_pairs": n_eval}
        if pre_survival:
            results["syn_node_pre_label_survival"] = float(np.mean(pre_survival))
            results["syn_node_pre_label_lost_all_frac"] = float(np.mean(pre_lost_all))
            results["syn_node_pre_full_label_count"] = float(np.mean(pre_full_counts))
            results["syn_node_pre_selected_label_count"] = float(np.mean(pre_selected_counts))
        if post_survival:
            results["syn_node_post_label_survival"] = float(np.mean(post_survival))
            results["syn_node_post_label_lost_all_frac"] = float(np.mean(post_lost_all))
            results["syn_node_post_full_label_count"] = float(np.mean(post_full_counts))
            results["syn_node_post_selected_label_count"] = float(np.mean(post_selected_counts))
        if pre_aurocs:
            results["syn_node_pre_auroc"] = float(np.mean(pre_aurocs))
        if post_aurocs:
            results["syn_node_post_auroc"] = float(np.mean(post_aurocs))
        if pre_aurocs and post_aurocs:
            results["syn_node_auroc"] = float(
                (np.mean(pre_aurocs) + np.mean(post_aurocs)) / 2)
        if pre_p10:
            results["syn_node_pre_p10"] = float(np.mean(pre_p10))
        if post_p10:
            results["syn_node_post_p10"] = float(np.mean(post_p10))
        if pre_r10:
            results["syn_node_pre_r10"] = float(np.mean(pre_r10))
        if post_r10:
            results["syn_node_post_r10"] = float(np.mean(post_r10))
        if pre_soft_r10:
            results["syn_node_pre_soft_r10"] = float(np.mean(pre_soft_r10))
        if post_soft_r10:
            results["syn_node_post_soft_r10"] = float(np.mean(post_soft_r10))
        if pre_soft_r10 and post_soft_r10:
            results["syn_node_soft_r10"] = float(
                (np.mean(pre_soft_r10) + np.mean(post_soft_r10)) / 2)
        if pre_phys_soft_r10:
            results["syn_node_pre_phys_soft_r10"] = float(np.mean(pre_phys_soft_r10))
        if post_phys_soft_r10:
            results["syn_node_post_phys_soft_r10"] = float(np.mean(post_phys_soft_r10))
        if pre_phys_soft_r10 and post_phys_soft_r10:
            results["syn_node_phys_soft_r10"] = float(
                (np.mean(pre_phys_soft_r10) + np.mean(post_phys_soft_r10)) / 2)

        # Pair-level connectivity from synapse scores: can the synapse head
        # discriminate connected from unconnected pairs at the neuron level?
        # Aggregate per-node scores to pair-level via logsumexp.
        try:
            # Positive pair scores (from valid synapse pairs above).
            pos_pair_scores = []
            for i in range(n_eval):
                m_pre = src_mask[i]
                m_post = tgt_mask[i]
                if m_pre.sum() > 0 and m_post.sum() > 0:
                    pre_lse = _stable_logsumexp(pre_scores_np[i, m_pre])
                    post_lse = _stable_logsumexp(post_scores_np[i, m_post])
                    pos_pair_scores.append(pre_lse + post_lse)

            # Negative pair scores: sample random non-connected pairs.
            # Encode each chunk independently (no pre-computed hidden_states needed).
            if pos_pair_scores:
                n_neg = min(len(pos_pair_scores), 512)
                _, _, neg_src_global, neg_tgt_global = self._sample_eval_pairs(
                    "test", n_pos=0, n_neg=n_neg, offset=303,
                )
                neg_pair_scores = []
                for cs in range(0, n_neg, chunk_size):
                    ce = min(cs + chunk_size, n_neg)
                    chunk_neg_src = neg_src_global[cs:ce]
                    chunk_neg_tgt = neg_tgt_global[cs:ce]
                    chunk_unique = torch.unique(torch.cat([chunk_neg_src, chunk_neg_tgt]))
                    h_neg, neg_mask = self._encode_hidden_subset(
                        chunk_unique,
                        token_budget=self._varlen_chunk_token_budget(self.cfg.batch_size),
                        require_grad=False,
                    )
                    local_map = torch.full((len(self.dataset),), -1,
                                           dtype=torch.long, device=self.device)
                    local_map[chunk_unique] = torch.arange(len(chunk_unique),
                                                            device=self.device)
                    local_neg_src = local_map[chunk_neg_src]
                    local_neg_tgt = local_map[chunk_neg_tgt]
                    with torch.no_grad():
                        _, neg_pre, neg_post = self.model.cross_scorer.score_pairs_with_marginals(
                            h_neg.float(), neg_mask, local_neg_src, local_neg_tgt)
                    neg_pre_np = neg_pre.cpu().numpy()
                    neg_post_np = neg_post.cpu().numpy()
                    neg_mask_src = neg_mask[local_neg_src].cpu().numpy()
                    neg_mask_tgt = neg_mask[local_neg_tgt].cpu().numpy()
                    for i in range(neg_pre_np.shape[0]):
                        ms = neg_mask_src[i]
                        mt = neg_mask_tgt[i]
                        if ms.sum() > 0 and mt.sum() > 0:
                            pre_lse = _stable_logsumexp(neg_pre_np[i, ms])
                            post_lse = _stable_logsumexp(neg_post_np[i, mt])
                            neg_pair_scores.append(pre_lse + post_lse)
                    del h_neg

                if pos_pair_scores and neg_pair_scores:
                    from sklearn.metrics import roc_auc_score as _roc_auc
                    labels = np.concatenate([np.ones(len(pos_pair_scores)),
                                             np.zeros(len(neg_pair_scores))])
                    scores = np.concatenate([pos_pair_scores, neg_pair_scores])
                    try:
                        results["syn_node_pair_auroc"] = float(_roc_auc(labels, scores))
                    except ValueError:
                        pass
        except Exception:
            pass  # don't crash eval if pair scoring fails

        return results

    def train(self, start_epoch: int = 0) -> dict:
        """Main training loop.

        Args:
            start_epoch: epoch to start from (for checkpoint resumption).

        Returns:
            dict with final metrics.
        """
        # Lazy-load synapse node cache (deferred from __init__ for fast restarts).
        self._ensure_synapse_node_cache()

        cfg = self.cfg
        M = len(self.dataset)
        n_params = self.model.param_count()

        print(f"\n{'='*60}")
        print(f"Morphology Encoder Training")
        print(f"  Neurons: {M:,}")
        print(f"  Parameters: {n_params:,}")
        print(f"  Epochs: {cfg.epochs}" + (f" (resuming from {start_epoch})" if start_epoch > 0 else ""))
        print(f"  Subset size: {min(cfg.conn_subset_size, M)}")
        if cfg.conn_onset > 0:
            print(f"  Connectivity onset: epoch {cfg.conn_onset}")
        print(f"  Device: {self.device}")
        print(f"  AMP: {self.use_amp}")
        print(f"{'='*60}\n")

        # Best-checkpoint selection metric.
        # When val_frac > 0 we select on val_auroc (unbiased w.r.t. test);
        # otherwise legacy behavior selects on test_auroc.
        # Track this as `best_auroc` so existing wandb / log keys keep their
        # names; the *source* of the metric is what changed.
        use_val_selection = (
            cfg.val_frac > 0 and self.conn_target is not None
            and getattr(self.conn_target, "val_pairs", None)
        )
        best_metric_key = "val_auroc" if use_val_selection else "test_auroc"
        best_auroc = 0.0
        epochs_since_improve = 0
        if start_epoch > 0 and best_metric_key in self.history \
                and self.history[best_metric_key]:
            history_vals = list(self.history[best_metric_key])
            best_auroc = max(history_vals)
            # epochs_since_improve = number of eval cycles after the first
            # entry equal to best_auroc. Reconstructs the counter from
            # history so early stopping resumes correctly.
            # Selection uses strict improvement, so ties do not reset patience.
            last_best_idx = next(i for i, v in enumerate(history_vals)
                                 if v == best_auroc)
            epochs_since_improve = len(history_vals) - 1 - last_best_idx
            print(f"  Restored best_{best_metric_key}={best_auroc:.4f} "
                  f"from history (epochs_since_improve={epochs_since_improve})")
        if cfg.early_stop_patience > 0 and not use_val_selection:
            # config.py validation already prevents patience>0 with val_frac=0,
            # but val_pairs can be empty at synthetic scales — refuse to early-
            # stop in that case rather than silently selecting on test.
            print("  WARN: early_stop_patience>0 but no val_pairs available; "
                  "early stopping disabled for this run.")
        t_start = time.time()
        _conn_onset_logged = cfg.conn_onset == 0
        recent_epoch_times = []

        for epoch in range(start_epoch, cfg.epochs):
            t_epoch = time.time()

            if not _conn_onset_logged and epoch == cfg.conn_onset:
                print(f"\n  >>> Connectivity loss activated at epoch {epoch} <<<\n")
                _conn_onset_logged = True

            # Train step (retry with cache clear on OOM — full eval can
            # leave GPU memory fragmented).
            try:
                losses = self._train_step(epoch)
            except torch.cuda.OutOfMemoryError:
                print(f"  WARNING: OOM in _train_step (epoch {epoch}), "
                      f"clearing cache and retrying...")
                gc.collect()
                torch.cuda.empty_cache()
                losses = self._train_step(epoch)

            # Log.
            for k, v in losses.items():
                if k in self.history:
                    self.history[k].append(v)
            self.history["lr"].append(self.scheduler.get_last_lr()[0])
            epoch_time_s = time.time() - t_epoch
            recent_epoch_times.append(epoch_time_s)

            # Print.
            if (epoch + 1) % cfg.log_every == 0:
                dt = epoch_time_s
                window = recent_epoch_times[-cfg.log_every:]
                avg_dt = sum(window) / max(len(window), 1)
                window_dt = sum(window)
                parts = [
                    f"[{epoch+1:4d}/{cfg.epochs}]",
                    f"loss={losses['total_loss']:.4f}",
                    f"conn={losses['conn_loss']:.4f}",
                ]
                if losses.get("chunk_max_tokens", 0) > 0:
                    parts.append(
                        "chunk="
                        f"{losses['chunk_max_size']}x{losses['chunk_max_len']}"
                        f"({losses['chunk_max_tokens']})/{losses['chunk_n_chunks']}"
                    )
                if losses.get("syn_node_oom_skipped_pairs", 0) > 0:
                    parts.append(
                        f"syn_skip={losses['syn_node_oom_skipped_pairs']}"
                    )
                parts.extend([
                    ("t=data/enc/loss/bw="
                     f"{losses['pair_sampling_time_s']:.1f}/"
                     f"{losses['encode_time_s']:.1f}/"
                     f"{losses['loss_time_s']:.1f}/"
                     f"{losses['backward_step_time_s']:.1f}s"),
                    f"pairs={losses['n_pos_used']}/{losses['n_neg_used']}",
                    (f"cov{losses['coverage_window_epochs']}="
                     f"neurons:{losses['rolling_neuron_coverage']:.3f}"
                     f" pos:{losses['rolling_pos_pair_coverage']:.3f}"
                     f" uniq:{losses['subset_unique_neurons']}"),
                    f"time={dt:.1f}s",
                    f"avg{len(window)}={avg_dt:.1f}s",
                    f"window={window_dt:.1f}s",
                ])
                print(" ".join(parts))

            # W&B: log every-epoch training losses.
            if self._wandb_run:
                log_dict = {
                    "epoch": epoch + 1,
                    "train/conn_loss": losses["conn_loss"],
                    "train/syn_node_loss": losses["syn_node_loss"],
                    "train/chunk_n_chunks": losses["chunk_n_chunks"],
                    "train/chunk_max_size": losses["chunk_max_size"],
                    "train/chunk_max_len": losses["chunk_max_len"],
                    "train/chunk_max_tokens": losses["chunk_max_tokens"],
                    "train/grad_norm": losses["grad_norm"],
                    "train/grad_nan_count": losses["grad_nan_count"],
                    "train/amp_scale": losses["amp_scale"],
                    "train/total_loss": losses["total_loss"],
                    "train/n_pos_pairs": losses["n_pos_used"],
                    "train/n_neg_pairs": losses["n_neg_used"],
                    "train/subset_unique_neurons": losses["subset_unique_neurons"],
                    "train/rolling_neuron_coverage": losses["rolling_neuron_coverage"],
                    "train/rolling_pos_pair_coverage": losses["rolling_pos_pair_coverage"],
                    "train/syn_node_oom_skipped_pairs": losses["syn_node_oom_skipped_pairs"],
                    "train/pair_sampling_time_s": losses["pair_sampling_time_s"],
                    "train/encode_time_s": losses["encode_time_s"],
                    "train/loss_time_s": losses["loss_time_s"],
                    "train/backward_step_time_s": losses["backward_step_time_s"],
                    "train/scheduler_time_s": losses["scheduler_time_s"],
                    "train/stream_n_groups": losses.get("stream_n_groups", 0),
                    "train/stream_pairs_per_group_mean": losses.get("stream_pairs_per_group_mean", 0.0),
                    "train/stream_pairs_per_group_max": losses.get("stream_pairs_per_group_max", 0.0),
                    "train/stream_unique_neurons_per_group_mean": losses.get("stream_unique_neurons_per_group_mean", 0.0),
                    "train/stream_unique_neurons_per_group_max": losses.get("stream_unique_neurons_per_group_max", 0.0),
                    "train/stream_encoded_neuron_reuse": losses.get("stream_encoded_neuron_reuse", 0.0),
                    "train/stream_pairs_per_encoded_neuron": losses.get("stream_pairs_per_encoded_neuron", 0.0),
                    "train/stream_grouping_endpoint": losses.get("stream_grouping_endpoint", 0.0),
                    "train/epoch_time_s": epoch_time_s,
                    "lr": self.history["lr"][-1],
                }
                # Log scorer temperature and hybrid-cross alpha.
                if self.model.cross_scorer is not None:
                    log_dict["train/cross_attn_temperature"] = self.model.cross_scorer.log_temperature.exp().item()
                if self.model.hybrid_cross is not None:
                    log_dict["train/hybrid_cross_alpha"] = torch.sigmoid(
                        self.model.hybrid_cross.alpha_logit).item()
                wandb.log(log_dict)

            # Evaluate.
            run_full_eval = self._should_run_full_eval(epoch)
            run_fast_eval = self._should_run_fast_eval(epoch) or run_full_eval
            if run_fast_eval:
                t_eval_start = time.time()
                # Encode all neurons once and reuse for both splits.
                encoded = self._encode_all()
                t_encode_all = time.time() - t_eval_start
                t_conn_eval_start = time.time()
                train_metrics = self._evaluate("train", encoded=encoded)
                test_metrics = self._evaluate("test", encoded=encoded)
                # Val eval (used for unbiased best-ckpt selection / early stop).
                val_metrics = None
                if use_val_selection:
                    val_metrics = self._evaluate("val", encoded=encoded)
                train_diag_metrics = self._evaluate_train_diagnostics(encoded)
                t_conn_eval = time.time() - t_conn_eval_start
                self.history["train_auroc"].append(train_metrics["auroc"])
                self.history["test_auroc"].append(test_metrics["auroc"])
                self.history["train_easy_neg_auroc"].append(
                    train_diag_metrics["train_easy_neg_auroc"])
                self.history["train_no_weak_neg_auroc"].append(
                    train_diag_metrics["train_no_weak_neg_auroc"])
                self.history["train_large_auroc"].append(
                    train_diag_metrics["train_large_auroc"])
                self.history.setdefault("train_ap", []).append(train_metrics["ap"])
                self.history.setdefault("test_ap", []).append(test_metrics["ap"])
                if val_metrics is not None:
                    self.history.setdefault("val_auroc", []).append(
                        val_metrics["auroc"])
                    self.history.setdefault("val_ap", []).append(
                        val_metrics["ap"])

                strat_metrics = {}
                syn_node_metrics = {}
                meta_metrics = {}
                t_strat_eval = 0.0
                t_syn_node_eval = 0.0
                t_meta_eval = 0.0

                eval_parts = [
                    f"  EVAL: conn_train={train_metrics['auroc']:.4f}",
                    f"conn_test={test_metrics['auroc']:.4f}",
                ]
                if val_metrics is not None:
                    eval_parts.append(f"conn_val={val_metrics['auroc']:.4f}")
                eval_parts.extend([
                    f"train_easy={train_diag_metrics['train_easy_neg_auroc']:.4f}",
                    f"train_noweak={train_diag_metrics['train_no_weak_neg_auroc']:.4f}",
                    f"train_large={train_diag_metrics['train_large_auroc']:.4f}",
                    f"ap_train={train_metrics['ap']:.4f}",
                    f"ap_test={test_metrics['ap']:.4f}",
                    f"mode={'full' if run_full_eval else 'fast'}",
                ])
                print(" ".join(eval_parts))

                # Per-node synapse location evaluation (fast — re-encodes small chunks).
                # Runs on every eval (fast + full) to track localization progress.
                syn_node_metrics = {}
                if (self.model.cross_scorer is None
                        or not self.cfg.cross_attention_scorer):
                    syn_node_metrics = {
                        "skipped": 1.0,
                        "skip_no_cross_scorer": 1.0,
                    }
                else:
                    try:
                        self._ensure_synapse_node_cache()
                        if self._synapse_node_cache is None:
                            syn_node_metrics = {
                                "skipped": 1.0,
                                "skip_no_cache": 1.0,
                            }
                            print("  SYN_NODE: skipped (no compatible cache)")
                        else:
                            syn_node_metrics = self._evaluate_synapse_node(encoded)
                            if syn_node_metrics:
                                syn_node_metrics.setdefault("skipped", 0.0)
                            else:
                                syn_node_metrics = {
                                    "skipped": 1.0,
                                    "skip_no_eval_pairs": 1.0,
                                }
                                print("  SYN_NODE: skipped (no eligible eval pairs)")
                        if "syn_node_auroc" in syn_node_metrics:
                            parts = [f"  SYN_NODE: auroc={syn_node_metrics['syn_node_auroc']:.3f}"]
                            if "syn_node_pre_p10" in syn_node_metrics:
                                parts.append(f"pre_p@10={syn_node_metrics['syn_node_pre_p10']:.3f}")
                            if "syn_node_soft_r10" in syn_node_metrics:
                                parts.append(f"soft_r@10={syn_node_metrics['syn_node_soft_r10']:.3f}")
                            print(" ".join(parts))
                    except torch.cuda.OutOfMemoryError:
                        syn_node_metrics = {
                            "skipped": 1.0,
                            "skip_oom": 1.0,
                        }
                        print("  SYN_NODE: skipped (CUDA OOM)")
                    except Exception as e:
                        syn_node_metrics = {
                            "skipped": 1.0,
                            "skip_exception": 1.0,
                        }
                        print(f"  SYN_NODE: skipped ({e})")

                if run_full_eval:
                    # Stratified evaluation.
                    t_strat_eval_start = time.time()
                    strat_metrics = self._evaluate_stratified("test", encoded)
                    t_strat_eval = time.time() - t_strat_eval_start
                    self._last_strat_metrics = strat_metrics
                    if strat_metrics:
                        strat_parts = ["  STRAT:"]
                        for k in ["dist_q1_auroc", "dist_q2_auroc",
                                  "dist_q3_auroc", "dist_q4_auroc"]:
                            if k in strat_metrics:
                                strat_parts.append(f"{k}={strat_metrics[k]:.3f}")
                        if "cross_nb_auroc" in strat_metrics:
                            strat_parts.append(
                                f"cross_nb={strat_metrics['cross_nb_auroc']:.3f}")
                        if "hard_neg_auroc" in strat_metrics:
                            strat_parts.append(
                                f"hard_neg={strat_metrics['hard_neg_auroc']:.3f}")
                        if "uniform_auroc" in strat_metrics:
                            strat_parts.append(
                                f"uniform={strat_metrics['uniform_auroc']:.3f}")
                        if "overlap_hard_neg_auroc" in strat_metrics:
                            strat_parts.append(
                                f"ovlp_hard={strat_metrics['overlap_hard_neg_auroc']:.3f}")
                        if "cross_nb_ap" in strat_metrics:
                            strat_parts.append(
                                f"cross_nb_ap={strat_metrics['cross_nb_ap']:.3f}")
                        if "hard_neg_ap" in strat_metrics:
                            strat_parts.append(
                                f"hard_neg_ap={strat_metrics['hard_neg_ap']:.3f}")
                        if "overlap_hard_neg_ap" in strat_metrics:
                            strat_parts.append(
                                f"ovlp_hard_ap={strat_metrics['overlap_hard_neg_ap']:.3f}")
                        if "syn_count_spearman" in strat_metrics and strat_metrics.get("syn_count_n", 0) > 0:
                            strat_parts.append(
                                f"syn_rho={strat_metrics['syn_count_spearman']:.3f}")
                        if "weak_conn_auroc" in strat_metrics:
                            strat_parts.append(
                                f"weak_conn={strat_metrics['weak_conn_auroc']:.3f}")
                        if "directed_auroc" in strat_metrics:
                            strat_parts.append(
                                f"directed={strat_metrics['directed_auroc']:.3f}")
                        print(" ".join(strat_parts))

                    # Metadata evaluation — only on final epoch (expensive CPU ops).
                    is_final_eval = (epoch + 1 == cfg.epochs)
                    if is_final_eval:
                        t_meta_eval_start = time.time()
                        meta_metrics = self._evaluate_metadata(encoded)
                        t_meta_eval = time.time() - t_meta_eval_start
                    self._last_meta_metrics = meta_metrics
                    if meta_metrics:
                        meta_parts = ["  META:"]
                        if "type_p@1" in meta_metrics:
                            meta_parts.append(f"type_p@1={meta_metrics['type_p@1']:.3f}")
                        if "type_p@5" in meta_metrics:
                            meta_parts.append(f"type_p@5={meta_metrics['type_p@5']:.3f}")
                        if "type_p@10" in meta_metrics:
                            meta_parts.append(f"type_p@10={meta_metrics['type_p@10']:.3f}")
                        if "tag_mean_auroc" in meta_metrics:
                            meta_parts.append(f"tag_mean={meta_metrics['tag_mean_auroc']:.3f}")
                        if "flow_accuracy" in meta_metrics:
                            meta_parts.append(f"flow_acc={meta_metrics['flow_accuracy']:.3f}")
                        print(" ".join(meta_parts))

                del encoded
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Best-checkpoint selection: val_auroc when available (unbiased),
                # else test_auroc (legacy behavior).
                selection_metric = (
                    val_metrics["auroc"] if val_metrics is not None
                    else test_metrics["auroc"]
                )
                if selection_metric > best_auroc:
                    best_auroc = selection_metric
                    epochs_since_improve = 0
                    self._save_checkpoint("best.pt", epoch=epoch)
                else:
                    epochs_since_improve += 1

                # Save latest checkpoint for resumption.
                self._save_checkpoint("latest.pt", epoch=epoch)

                # Early stopping (requires val_frac > 0; gated by use_val_selection).
                if (use_val_selection and cfg.early_stop_patience > 0
                        and epochs_since_improve >= cfg.early_stop_patience
                        and epoch >= cfg.conn_onset):
                    print(
                        f"\n  Early stopping at epoch {epoch}: "
                        f"{epochs_since_improve} eval cycles without "
                        f"{best_metric_key} improvement (patience="
                        f"{cfg.early_stop_patience}). "
                        f"Best {best_metric_key}={best_auroc:.4f}.\n"
                    )
                    break

                if self._wandb_run:
                    eval_log = {
                        "epoch": epoch + 1,
                        "eval/train_auroc": train_metrics["auroc"],
                        "eval/train_easy_neg_auroc": train_diag_metrics["train_easy_neg_auroc"],
                        "eval/train_no_weak_neg_auroc": train_diag_metrics["train_no_weak_neg_auroc"],
                        "eval/train_large_auroc": train_diag_metrics["train_large_auroc"],
                        "eval/test_auroc": test_metrics["auroc"],
                        "eval/train_ap": train_metrics["ap"],
                        "eval/train_easy_neg_ap": train_diag_metrics["train_easy_neg_ap"],
                        "eval/train_no_weak_neg_ap": train_diag_metrics["train_no_weak_neg_ap"],
                        "eval/train_large_ap": train_diag_metrics["train_large_ap"],
                        "eval/test_ap": test_metrics["ap"],
                        "eval/train_conn_loss": train_metrics["loss"],
                        "eval/test_conn_loss": test_metrics["loss"],
                        "eval/is_full": float(run_full_eval),
                        "eval/best_metric": best_auroc,
                        "eval/epochs_since_improve": epochs_since_improve,
                    }
                    if val_metrics is not None:
                        eval_log["eval/val_auroc"] = val_metrics["auroc"]
                        eval_log["eval/val_ap"] = val_metrics["ap"]
                        eval_log["eval/val_conn_loss"] = val_metrics["loss"]
                    # Synapse node metrics (computed on fast + full eval).
                    for k, v in syn_node_metrics.items():
                        eval_log[f"eval/syn_node/{k}"] = v
                    # Log only aggregate stratified metrics (not per-neuropil).
                    _NP_SUMMARY_KEYS = {
                        "dist_q1_auroc", "dist_q2_auroc",
                        "dist_q3_auroc", "dist_q4_auroc",
                        "dist_q1_ap", "dist_q2_ap",
                        "dist_q3_ap", "dist_q4_ap",
                        "cross_nb_auroc", "cross_nb_ap",
                        "hard_neg_auroc", "hard_neg_ap",
                        "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
                        "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
                        # Uniform AUROC: same positives, pure-uniform
                        # negatives (hard_negative_frac=0). Free metric
                        # so we can populate Table 2's headline AUROC
                        # column at any hard-neg fraction without a
                        # separate post-hoc eval pass.
                        "uniform_auroc", "uniform_ap",
                        "syn_count_spearman", "weak_conn_auroc",
                        "directed_auroc",
                        # Synapse count binned AUROC.
                        "syn_bin_1_1_auroc", "syn_bin_2_4_auroc",
                        "syn_bin_5_9_auroc", "syn_bin_10_19_auroc",
                        "syn_bin_20_inf_auroc",
                        # Top-K retrieval precision.
                        "retrieval_p@10_syn1", "retrieval_p@10_syn5",
                        "retrieval_p@10_syn10",
                        "retrieval_p@50_syn1", "retrieval_p@50_syn5",
                        "retrieval_p@50_syn10",
                        # Calibration.
                        "brier_score", "ece",
                        # Synapse count regression.
                        "syn_count_r2",
                        # Connectivity type.
                        "reciprocal_auroc",
                    }
                    _ARBOR_DIAG_BASE_KEYS = {
                        "auroc", "ap", "uniform_auroc", "uniform_ap",
                        "hard_neg_auroc", "hard_neg_ap",
                        "overlap_hard_neg_auroc", "overlap_hard_neg_ap",
                        "in_type_hard_neg_auroc", "in_type_hard_neg_ap",
                        "skeleton_hard_neg_auroc", "skeleton_hard_neg_ap",
                        "cross_nb_auroc", "cross_nb_ap",
                    }
                    for _prefix in ("no_arbor_", "arbor_only_"):
                        _NP_SUMMARY_KEYS.update(
                            f"{_prefix}{k}" for k in _ARBOR_DIAG_BASE_KEYS)
                    for k, v in strat_metrics.items():
                        if k in _NP_SUMMARY_KEYS:
                            eval_log[f"eval/stratified/{k}"] = v
                    # Compute and log mean neuropil AUROC.
                    np_aurocs = [v for k, v in strat_metrics.items()
                                 if k.startswith("np_") and k.endswith("_auroc")]
                    if np_aurocs:
                        eval_log["eval/stratified/np_mean_auroc"] = float(
                            np.mean(np_aurocs))
                    # Log only summary metadata metrics.
                    _META_SUMMARY_KEYS = {
                        "type_p@1", "type_p@5", "type_p@10",
                        "tag_mean_auroc", "flow_accuracy", "flow_macro_f1",
                    }
                    for k, v in meta_metrics.items():
                        if k in _META_SUMMARY_KEYS:
                            eval_log[f"eval/metadata/{k}"] = v
                    wandb.log(eval_log)

                t_eval_total = time.time() - t_eval_start
                print(
                    "  EVAL TIME: "
                    f"{t_eval_total:.1f}s "
                    f"(mode={'full' if run_full_eval else 'fast'} "
                    f"encode_all={t_encode_all:.1f}s "
                    f"conn={t_conn_eval:.1f}s "
                    f"strat={t_strat_eval:.1f}s "
                    f"syn={t_syn_node_eval:.1f}s)"
                )


        # Last eval metrics stored during loop (for end-of-training figures).

        elapsed = time.time() - t_start
        print(f"\nTraining complete in {elapsed:.0f}s ({elapsed/60:.1f} min)")
        print(f"Best test AUROC: {best_auroc:.4f}")

        self._save_checkpoint("final.pt", epoch=cfg.epochs - 1)

        # Probe phase: freeze encoder, train only connectivity scorer.
        if cfg.probe_epochs > 0:
            probe_auroc = self._run_probe_phase(best_auroc)
            best_auroc = max(best_auroc, probe_auroc)

        if self._wandb_run:
            wandb.finish()

        return {
            # Always present; name kept for back-compat. When val_frac>0,
            # the value is best val_auroc, not best test_auroc — check
            # `best_metric_source` to disambiguate.
            "best_test_auroc": best_auroc,
            "best_metric_source": best_metric_key,
            "final_conn_loss": self.history["conn_loss"][-1] if self.history["conn_loss"] else 0.0,
            "elapsed_s": elapsed,
        }

    def _run_probe_phase(self, best_auroc: float) -> float:
        """Freeze encoder and train only the connectivity scorer.

        Linear-probe style check of whether the learned encoder
        representations carry connectivity signal.

        Args:
            best_auroc: best AUROC from main training phase.

        Returns:
            Best test AUROC achieved during probe phase.
        """
        cfg = self.cfg
        print(f"\n{'='*60}")
        print(f"PROBE PHASE: {cfg.probe_epochs} epochs (encoder frozen)")
        print(f"{'='*60}\n")

        # Freeze everything except connectivity scorer.
        scorer_name = "conn_scorer"
        for name, param in self.model.named_parameters():
            if scorer_name not in name:
                param.requires_grad = False

        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in self.model.parameters() if not p.requires_grad)
        print(f"  Trainable: {n_trainable:,} (scorer only)")
        print(f"  Frozen: {n_frozen:,} (encoder + heads)")

        # Fresh optimizer and scheduler for probe phase.
        probe_optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
        probe_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            probe_optimizer, T_max=cfg.probe_epochs,
        )

        # Swap in probe optimizer.
        orig_optimizer = self.optimizer
        orig_scheduler = self.scheduler
        self.optimizer = probe_optimizer
        self.scheduler = probe_scheduler

        # Force connectivity-only training during probe.
        orig_conn_weight = cfg.conn_weight
        cfg.conn_weight = 1.0

        probe_best = best_auroc
        for epoch in range(cfg.probe_epochs):
            losses = self._train_step(epoch)

            if (epoch + 1) % cfg.log_every == 0:
                print(
                    f"  [probe {epoch+1:4d}/{cfg.probe_epochs}] "
                    f"conn={losses['conn_loss']:.4f} "
                    f"pairs={losses['n_pos_used']}/{losses['n_neg_used']}"
                )

            probe_fast_eval_every = self._fast_eval_every()
            if ((epoch + 1) == cfg.probe_epochs
                    or (epoch + 1) % probe_fast_eval_every == 0):
                encoded = self._encode_all()
                train_metrics = self._evaluate("train", encoded=encoded)
                test_metrics = self._evaluate("test", encoded=encoded)

                print(
                    f"  PROBE EVAL: conn_train={train_metrics['auroc']:.4f} "
                    f"conn_test={test_metrics['auroc']:.4f}"
                )

                if test_metrics["auroc"] > probe_best:
                    probe_best = test_metrics["auroc"]
                    self._save_checkpoint("best_probe.pt")

                if self._wandb_run:
                    wandb.log({
                        "epoch": cfg.epochs + epoch + 1,
                        "eval/train_auroc": train_metrics["auroc"],
                        "eval/test_auroc": test_metrics["auroc"],
                        "eval/train_conn_loss": train_metrics["loss"],
                        "eval/test_conn_loss": test_metrics["loss"],
                        "probe": True,
                    })

        print(f"\nProbe phase complete. Best test AUROC: {probe_best:.4f}")

        # Restore state.
        self.optimizer = orig_optimizer
        self.scheduler = orig_scheduler
        cfg.conn_weight = orig_conn_weight

        # Unfreeze all parameters.
        for param in self.model.parameters():
            param.requires_grad = True

        return probe_best

    def _save_checkpoint(self, filename: str, epoch: int = -1):
        """Save model checkpoint."""
        path = os.path.join(self.output_dir, filename)
        rng_state = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None
            ),
            "conn_target": (
                self.conn_target.get_rng_state()
                if hasattr(self.conn_target, "get_rng_state") else None
            ),
        }
        model_state_dict = self._canonicalize_model_state_dict(
            self.model.state_dict()
        )
        torch.save({
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": vars(self.cfg),
            "file_config": self._run_file_config,
            "history": self.history,
            "epoch": epoch,
            "rng_state": rng_state,
        }, path)

    @staticmethod
    def _canonicalize_model_state_dict(state_dict: dict) -> dict:
        """Normalize compiled-module keys to canonical eager-module names."""
        normalized = {}
        for key, value in state_dict.items():
            new_key = key.replace("._orig_mod.", ".")
            normalized[new_key] = value
        return normalized

    @staticmethod
    def _align_model_state_dict_to_target(
        source_state_dict: dict,
        target_state_dict: dict,
    ) -> dict:
        """Remap checkpoint keys to match the current model's key format.

        This makes resume robust to torch.compile wrapping changes by matching
        parameters via canonical eager-style names, then re-emitting the keys
        exactly as the live model expects them.
        """
        canonical_source = MorphoEncoderTrainer._canonicalize_model_state_dict(
            source_state_dict
        )
        canonical_target = {
            key.replace("._orig_mod.", "."): key
            for key in target_state_dict.keys()
        }

        missing = sorted(
            canon_key for canon_key in canonical_target.keys()
            if canon_key not in canonical_source
        )
        unexpected = sorted(
            canon_key for canon_key in canonical_source.keys()
            if canon_key not in canonical_target
        )
        if missing or unexpected:
            missing_msg = f"missing={missing[:5]}" if missing else "missing=[]"
            unexpected_msg = (
                f"unexpected={unexpected[:5]}" if unexpected else "unexpected=[]"
            )
            raise RuntimeError(
                "Checkpoint/model state mismatch after canonical key alignment: "
                f"{missing_msg}, {unexpected_msg}"
            )

        aligned = {}
        for canon_key, target_key in canonical_target.items():
            aligned[target_key] = canonical_source[canon_key]
        return aligned

    def resume_from_checkpoint(self, ckpt_path: str) -> int:
        """Resume training from a checkpoint. Returns the epoch to resume from."""
        from .legacy import strip_dropped_keys

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        # Pre-release checkpoints carry weights of modules that no longer exist.
        source_state_dict, dropped = strip_dropped_keys(ckpt["model_state_dict"])
        if dropped:
            print(f"  Dropped {len(dropped)} weights of removed modules "
                  f"from checkpoint: {sorted(dropped)[:5]}")
        model_state_dict = self._align_model_state_dict_to_target(
            source_state_dict,
            self.model.state_dict(),
        )
        self.model.load_state_dict(model_state_dict)
        try:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            optimizer_restored = True
        except (KeyError, ValueError, RuntimeError) as e:
            # Optimizer state is indexed by parameter position, so it cannot be
            # mapped onto a model whose parameter list changed (e.g. a
            # pre-release checkpoint whose removed modules were dropped above).
            optimizer_restored = False
            print("  WARNING: could not restore optimizer state "
                  f"({type(e).__name__}: {e}); resuming with model weights, "
                  "LR schedule and a fresh AdamW state (moments reset).")
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if not optimizer_restored:
                # A fresh optimizer holds the initial LR; continue the schedule
                # from the checkpoint's last LR instead.
                for group, lr in zip(self.optimizer.param_groups,
                                     self.scheduler.get_last_lr()):
                    group["lr"] = lr
        if "history" in ckpt:
            self.history = ckpt["history"]
            self.history.setdefault("subset_unique_neurons", [])
            self.history.setdefault("rolling_neuron_coverage", [])
            self.history.setdefault("rolling_pos_pair_coverage", [])
            self.history.setdefault("train_easy_neg_auroc", [])
            self.history.setdefault("train_no_weak_neg_auroc", [])
            self.history.setdefault("train_large_auroc", [])
        rng_state = ckpt.get("rng_state")
        if rng_state is not None:
            try:
                if "torch" in rng_state and rng_state["torch"] is not None:
                    torch.set_rng_state(rng_state["torch"])
                if "numpy" in rng_state and rng_state["numpy"] is not None:
                    np.random.set_state(rng_state["numpy"])
                if "python" in rng_state and rng_state["python"] is not None:
                    random.setstate(rng_state["python"])
                if (torch.cuda.is_available()
                        and "cuda" in rng_state
                        and rng_state["cuda"] is not None):
                    torch.cuda.set_rng_state_all(rng_state["cuda"])
                if hasattr(self.conn_target, "set_rng_state"):
                    self.conn_target.set_rng_state(rng_state.get("conn_target"))
            except (TypeError, ValueError) as e:
                print(f"  WARNING: Could not restore RNG state ({e}), continuing with fresh RNG")
        epoch = ckpt.get("epoch", -1)
        print(f"  Resumed from {ckpt_path} at epoch {epoch}")
        return epoch + 1  # next epoch to train
