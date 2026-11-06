"""Connectivity targets: train/test split + pair sampling.

Hosts FlyWireConnectivityTarget (real connectome) and
SyntheticConnectivityTarget (same interface, synthetic pairs for smoke tests).

These are pure-data classes:
  - own pos_pairs (positive connectivity edges as index tuples)
  - own train/val/test split via random / neuron_holdout / spatial / k-fold modes
  - sample_batch / sample_batch_seeded for training and eval
  - hard-negative samplers (soma-KNN, in-type, arbor-overlap)
"""

# Lazy annotation evaluation: lets PEP 604 `X | None` type hints
# parse on Python 3.9 (used by some CI / local dev environments).
# Pure runtime no-op.
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.spatial import cKDTree


class FlyWireConnectivityTarget:
    """FlyWire connectivity labels, splits and pair sampling.

    Loads connections from a pre-filtered DataFrame, maps root_ids to
    neuron indices, builds the train/val/test split, and samples positive
    and (uniform or soma-neighborhood) negative pairs.

    Supports hard negatives via KNN on soma positions: spatially close
    but unconnected pairs are harder to discriminate and improve training.

    Supports train/test split:
    - "random": deterministic shuffle + 80/20 split on edges (transductive).
    - "spatial": inductive split by super_class (train=optic, test=central+others).
    - "spatial_inverse": inverse of "spatial" --- train=central+others, test=optic.
                  Tests whether richer training data improves OOD transfer
                  (the standard "spatial" direction is asymmetric: narrow
                  homogeneous train, broad heterogeneous test).
    - "spatial_inverse_bridgeval": as "spatial_inverse", but val is the
                  optic/central bridge classes (visual_projection,
                  visual_centrifugal) instead of a random carve of train,
                  giving an out-of-region selection signal. Test is unchanged.
                  This is the paper's Region split.
    - "neuron_holdout": inductive split by random 20% neuron holdout across all regions.
    - "cv_4fold": inductive 4-fold CV partition (cv_fold selects 0..3); a true
                  k-fold partition where every neuron is in test exactly once
                  across the four folds (in contrast to neuron_holdout's
                  independent 80/20 samples that can overlap).
    - "spatial_ball": inductive 3D-ball partition. Random subset of somas are
                  picked as ball centers; train = somas within radius of any
                  center, test = the rest. Tests generalization to held-out
                  spatial neighborhoods rather than the fixed anatomy of the
                  spatial split.
    - "lineage_kfold" / "morphology_motif_kfold": inductive whole-group
                  partitions supplied through ``group_labels``. Every eligible
                  group is held out exactly once across folds; ineligible
                  neurons remain train-only.
    """

    def __init__(
        self,
        connections_df,
        neuron_ids: list,
        soma_positions: torch.Tensor,
        hard_negative_frac: float = 0.0,
        knn_k: int = 64,
        split_mode: str = "spatial",
        neuron_labels: dict = None,
        train_frac: float = 0.8,
        seed: int = 42,
        directed: bool = False,
        cv_fold: int = 0,
        spatial_ball_n_seeds: int = 20,
        spatial_ball_radius: float = 100_000.0,
        group_labels=None,
        eligible_group_ids=None,
        group_n_folds: int = 5,
        group_fold: int = 0,
        group_seed: int = 20260726,
        val_frac: float = 0.0,
    ):
        """
        Args:
            connections_df: DataFrame with [pre_root_id, post_root_id, ...].
                Must already be filtered to neurons in neuron_ids.
            neuron_ids: ordered list of root_ids (index i → root_id neuron_ids[i]).
            soma_positions: (M, 3) — physical coordinates for KNN hard negatives.
            hard_negative_frac: fraction of negative samples from KNN neighbors.
            knn_k: number of nearest neighbors for hard negative pool.
            split_mode: connectivity partition mode.
            neuron_labels: {neuron_index: super_class} for spatial split.
            group_labels: one integer group per neuron for group-kfold modes.
            eligible_group_ids: groups eligible for held-out folds. Neurons in
                other groups remain train-only.
            group_n_folds: number of whole-group folds.
            group_fold: held-out whole-group fold index.
            group_seed: seed used only to assign complete groups to folds.
            train_frac: fraction for training (random split only).
            seed: random seed for deterministic split.
            directed: if True, store (pre, post) ordered pairs instead of (lo, hi).
            val_frac: if > 0, carve this fraction of train neurons (after the
                train/test split is decided) into a disjoint val partition.
                val_frac=0.0 preserves legacy behavior (val_pairs == []).
        """
        self.neuron_ids = list(neuron_ids)
        self.M = len(neuron_ids)
        self.hard_negative_frac = hard_negative_frac
        self.split_mode = split_mode
        self.directed = directed
        self.val_frac = float(val_frac)
        if not (0.0 <= self.val_frac < 1.0):
            raise ValueError(
                f"val_frac must be in [0.0, 1.0); got {self.val_frac!r}")
        # Seed used by every val-carve call. Decorrelated from the train/test
        # draw so val and test aren't both shaped by the same permutation.
        self._split_seed = int(seed)
        self._rng = np.random.default_rng(seed)
        # Cache soma coordinates as numpy for split-mode use (spatial_ball
        # in particular needs them for the ball-radius query).
        self._soma_np = soma_positions.detach().cpu().numpy().astype(np.float64)

        # root_id → index mapping.
        rid_to_idx = {rid: i for i, rid in enumerate(neuron_ids)}

        # Build positive pairs as index pairs (vectorized).
        pre_mapped = connections_df["pre_root_id"].map(rid_to_idx)
        post_mapped = connections_df["post_root_id"].map(rid_to_idx)
        valid = pre_mapped.notna() & post_mapped.notna()
        pre_arr = pre_mapped[valid].astype(int).values
        post_arr = post_mapped[valid].astype(int).values
        diff_mask = pre_arr != post_arr
        lo = np.minimum(pre_arr[diff_mask], post_arr[diff_mask])
        hi = np.maximum(pre_arr[diff_mask], post_arr[diff_mask])

        if directed:
            # Store ordered (pre, post) pairs. Multiple edges between same
            # pair are deduplicated but direction is preserved.
            directed_pairs = set(zip(
                pre_arr[diff_mask].tolist(), post_arr[diff_mask].tolist()))
            self.pos_pairs = sorted(directed_pairs)
            self._pos_set_directed = directed_pairs
            # For negative rejection, check undirected connectivity:
            # a pair (i,j) is negative only if neither (i,j) nor (j,i) is connected.
            self._pos_set = set(zip(lo.tolist(), hi.tolist()))
        else:
            pos_set = set(zip(lo.tolist(), hi.tolist()))
            self.pos_pairs = sorted(pos_set)
            self._pos_set = pos_set
            self._pos_set_directed = pos_set

        # Per-pair synapse count: aggregate syn_count for each (lo, hi) pair.
        self._pair_syn_count = {}
        if "syn_count" in connections_df.columns:
            syn_counts = connections_df.loc[valid, "syn_count"].values[diff_mask]
            for l, h, sc in zip(lo.tolist(), hi.tolist(), syn_counts.tolist()):
                pair = (l, h)
                self._pair_syn_count[pair] = (
                    self._pair_syn_count.get(pair, 0) + int(sc)
                )
        else:
            # Fallback: uniform weight.
            self._pair_syn_count = {pair: 1 for pair in self.pos_pairs}

        # Per-pair neuropil: first occurrence for each (lo, hi) pair.
        self._pair_neuropil = {}
        if "neuropil" in connections_df.columns:
            neuropils = connections_df.loc[valid, "neuropil"].values[diff_mask]
            for l, h, np_name in zip(lo.tolist(), hi.tolist(), neuropils.tolist()):
                pair = (l, h)
                if pair not in self._pair_neuropil and isinstance(np_name, str):
                    self._pair_neuropil[pair] = np_name

        # --- Train/test split ---
        if split_mode == "random":
            self._split_random(train_frac, seed)
        elif split_mode in ("spatial", "spatial_inverse"):
            if neuron_labels is None:
                raise ValueError(
                    f"neuron_labels required for {split_mode} split. "
                    "Pass {neuron_index: super_class} dict."
                )
            self._split_spatial(neuron_labels,
                                inverse=(split_mode == "spatial_inverse"))
        elif split_mode == "spatial_inverse_bridgeval":
            if neuron_labels is None:
                raise ValueError(
                    f"neuron_labels required for {split_mode} split. "
                    "Pass {neuron_index: super_class} dict."
                )
            self._split_spatial(neuron_labels, inverse=True, bridge_val=True)
        elif split_mode == "neuron_holdout":
            self._split_neuron_holdout(train_frac, seed)
        elif split_mode == "cv_4fold":
            self._split_cv_kfold(cv_fold, seed, n_folds=4)
        elif split_mode == "spatial_ball":
            self._split_spatial_ball(spatial_ball_n_seeds,
                                     spatial_ball_radius, seed)
        elif split_mode in ("lineage_kfold", "morphology_motif_kfold"):
            if group_labels is None:
                raise ValueError(
                    f"group_labels required for {split_mode} split")
            self._split_group_kfold(
                group_labels=group_labels,
                eligible_group_ids=eligible_group_ids,
                fold=group_fold,
                n_folds=group_n_folds,
                seed=group_seed,
                label=split_mode,
            )
        else:
            raise ValueError(f"Unknown split_mode: {split_mode!r}")

        # CSR adjacency + array views for fast subset-first training.
        self._init_pair_sampling_indices()

        # KNN for hard negatives (soma-based).
        self._knn_indices = None
        if hard_negative_frac > 0 and self.M > 1:
            coords_np = soma_positions.detach().cpu().numpy().astype(np.float64)
            tree = cKDTree(coords_np)
            k = min(knn_k + 1, self.M)
            _, knn_idx = tree.query(coords_np, k=k, workers=-1)
            # Exclude self (column 0).
            self._knn_indices = knn_idx[:, 1:]  # (M, knn_k)

        print(f"  {type(self).__name__}: {self.M:,} neurons, "
              f"{len(self.pos_pairs):,} {'directed ' if directed else ''}positive pairs, "
              f"hard_neg_frac={hard_negative_frac}")
        val_str = (f", val={len(self.val_pairs):,}"
                   if getattr(self, "val_pairs", None) else "")
        cross_str = (f", cross={self._n_cross_pairs:,}"
                     if hasattr(self, "_n_cross_pairs") else "")
        print(f"  Split: {split_mode} — "
              f"train={len(self.train_pairs):,}"
              f"{val_str}, test={len(self.test_pairs):,}{cross_str}")

    # ----- Val-split helpers (used by every _split_* method) ----------------

    def _carve_val_from_train(
        self,
        train_neurons: set,
        val_seed: int,
    ) -> tuple[set, set]:
        """Carve ``val_frac`` of ``train_neurons`` into a held-out val set.

        Returns ``(new_train_neurons, val_neurons)`` — both python sets,
        with new_train ∩ val = ∅ and new_train ∪ val = train_neurons.

        When ``self.val_frac <= 0`` returns ``(train_neurons, set())``
        unchanged so legacy callers see exact byte-equality.
        """
        if self.val_frac <= 0.0 or not train_neurons:
            return train_neurons, set()
        train_list = sorted(train_neurons)
        rng = np.random.RandomState(val_seed)
        perm = rng.permutation(len(train_list))
        n_val = int(len(train_list) * self.val_frac)
        val_set = {train_list[i] for i in perm[:n_val]}
        new_train_set = {train_list[i] for i in perm[n_val:]}
        return new_train_set, val_set

    def _partition_pairs_three_way(
        self,
        train_set: set,
        val_set: set,
        test_set: set,
    ):
        """Assign each pos pair to train/val/test by endpoint membership.

        Pairs whose endpoints straddle two partitions (or touch a neuron
        in none of the three) are discarded — same cross-pair convention
        as the legacy train/test split, just extended to a third partition.
        Returns ``(train_pairs, val_pairs, test_pairs, n_cross)``.
        """
        train_pairs: list[tuple[int, int]] = []
        val_pairs: list[tuple[int, int]] = []
        test_pairs: list[tuple[int, int]] = []
        n_cross = 0
        for i, j in self.pos_pairs:
            if i in train_set and j in train_set:
                train_pairs.append((i, j))
            elif val_set and i in val_set and j in val_set:
                val_pairs.append((i, j))
            elif i in test_set and j in test_set:
                test_pairs.append((i, j))
            else:
                n_cross += 1
        return train_pairs, val_pairs, test_pairs, n_cross

    def _finalize_split(
        self,
        train_neurons: set,
        test_neurons: set,
        val_seed_extra: int = 0,
        val_neurons: set | None = None,
    ) -> None:
        """Carve val, partition pairs, store all three sets + their indices.

        Every ``_split_*`` method should call this after computing its
        train/test neuron sets. ``val_seed_extra`` decorrelates the val
        draw across folds (so each cv_4fold fold gets a distinct val set
        even though they share ``self._split_seed``). A caller that defines
        its own val partition passes ``val_neurons`` and skips the carve.
        """
        if val_neurons is None:
            val_seed = self._split_seed + 9_973 + val_seed_extra * 31
            train_neurons, val_neurons = self._carve_val_from_train(
                train_neurons, val_seed,
            )

        self._train_neuron_indices = (
            np.array(sorted(train_neurons), dtype=np.int64)
            if train_neurons else np.empty(0, dtype=np.int64)
        )
        self._test_neuron_indices = (
            np.array(sorted(test_neurons), dtype=np.int64)
            if test_neurons else np.empty(0, dtype=np.int64)
        )
        self._val_neuron_indices = (
            np.array(sorted(val_neurons), dtype=np.int64)
            if val_neurons else None
        )

        (self.train_pairs,
         self.val_pairs,
         self.test_pairs,
         n_cross) = self._partition_pairs_three_way(
            train_neurons, val_neurons, test_neurons,
        )
        self._n_cross_pairs = n_cross

    def _split_random(self, train_frac: float, seed: int):
        """Deterministic random edge split (transductive — no neuron carve)."""
        split_rng = np.random.RandomState(seed)
        perm = split_rng.permutation(len(self.pos_pairs))
        n_train = int(len(self.pos_pairs) * train_frac)
        self.train_pairs = [self.pos_pairs[i] for i in perm[:n_train]]
        self.test_pairs = [self.pos_pairs[i] for i in perm[n_train:]]
        self.val_pairs = []
        if self.val_frac > 0 and self.train_pairs:
            val_rng = np.random.RandomState(self._split_seed + 9_973)
            perm_v = val_rng.permutation(len(self.train_pairs))
            n_val = int(len(self.train_pairs) * self.val_frac)
            val_idx_set = set(perm_v[:n_val].tolist())
            self.val_pairs = [p for k, p in enumerate(self.train_pairs)
                              if k in val_idx_set]
            self.train_pairs = [p for k, p in enumerate(self.train_pairs)
                                if k not in val_idx_set]
        # For random split, negatives sample from all neurons.
        self._train_neuron_indices = None
        self._test_neuron_indices = None
        self._val_neuron_indices = None

    def _split_spatial(self, neuron_labels: dict, inverse: bool = False,
                       bridge_val: bool = False):
        """Inductive spatial split by super_class using SUPERCLASS_SPLIT.

        Train: both endpoints in train super_classes (optic).
        Test: both endpoints in test super_classes (central, sensory, etc.).
        Cross (discarded): one endpoint from each partition.

        If ``inverse`` is True, the train/test class sets are swapped so the
        model trains on the diverse central+others region and is evaluated
        on optic-lobe held-out neurons. Tests whether richer training data
        improves OOD generalization (the standard direction is asymmetric:
        narrow train, broad test).

        If ``bridge_val`` is True (inverse only), the bridge classes
        (SUPERCLASS_SPLIT["val"]) become the val partition instead of being
        merged into the train side, and no random val carve is made.
        """
        from connectoformer.splitting import SUPERCLASS_SPLIT

        train_classes = set(SUPERCLASS_SPLIT["train"])
        test_classes = set(SUPERCLASS_SPLIT["test"])
        val_classes = set(SUPERCLASS_SPLIT.get("val", []))
        if bridge_val:
            # Bridge classes become the held-out val partition.
            if not inverse:
                raise ValueError("bridge_val is only defined for the inverse split")
        else:
            # Val classes from splitting.py are merged into the test side.
            test_classes = test_classes | val_classes
        if inverse:
            train_classes, test_classes = test_classes, train_classes

        # Classify each neuron.
        train_neurons = set()
        val_neurons = set()
        test_neurons = set()
        for idx in range(self.M):
            sc = neuron_labels.get(idx, "unknown")
            if bridge_val and sc in val_classes:
                val_neurons.add(idx)
            elif sc in train_classes:
                train_neurons.add(idx)
            elif sc in test_classes:
                test_neurons.add(idx)
            else:
                # Unknown super_class → train (conservative).
                train_neurons.add(idx)

        self._finalize_split(train_neurons, test_neurons,
                             val_neurons=val_neurons if bridge_val else None)

        print(f"  Spatial split neurons: "
              f"train={len(self._train_neuron_indices):,}"
              f"{', val=' + format(len(self._val_neuron_indices), ',') if self._val_neuron_indices is not None else ''}"
              f", test={len(test_neurons):,}")

    def _split_neuron_holdout(self, train_frac: float, seed: int):
        """Inductive split by random neuron holdout.

        Randomly assigns neurons to train/test partitions (uniform across
        all brain regions). Edges are assigned based on endpoint membership:
        - Train: both endpoints are train neurons.
        - Test: both endpoints are test neurons.
        - Cross (discarded): one endpoint from each partition.

        This tests generalization to unseen neurons without the confound
        of region-specific wiring differences (unlike spatial split).
        """
        rng = np.random.RandomState(seed)
        perm = rng.permutation(self.M)
        n_train_neurons = int(self.M * train_frac)

        train_neurons = set(perm[:n_train_neurons].tolist())
        test_neurons = set(perm[n_train_neurons:].tolist())

        self._finalize_split(train_neurons, test_neurons)

        val_str = (f", val={len(self._val_neuron_indices):,} neurons"
                   if self._val_neuron_indices is not None else "")
        print(f"  Neuron holdout split: "
              f"train={len(self._train_neuron_indices):,} neurons"
              f"{val_str}, test={len(test_neurons):,} neurons")

    def _split_cv_kfold(self, fold: int, seed: int, n_folds: int = 4):
        """Inductive k-fold cross-validation split (default k=4).

        Permutes neurons deterministically given ``seed``, then partitions
        into ``n_folds`` equal-size groups. Fold ``f`` uses group ``f`` as
        test and the union of the other groups as train. Across all folds
        every neuron sits in test exactly once -- a proper k-fold partition
        (in contrast to ``neuron_holdout``, which draws each split as an
        independent 80/20 sample so test sets across seeds overlap).

        Edges with one endpoint in each partition are cross-pairs and
        dropped from both train and test, matching the existing
        ``neuron_holdout`` convention.
        """
        if not (0 <= fold < n_folds):
            raise ValueError(
                f"cv_fold must be in [0, {n_folds}); got {fold}")
        rng = np.random.RandomState(seed)
        perm = rng.permutation(self.M)
        fold_size = self.M // n_folds
        # Last fold absorbs any remainder so all M neurons are used.
        test_start = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < n_folds - 1 else self.M

        test_neurons = set(perm[test_start:test_end].tolist())
        train_neurons = (set(perm[:test_start].tolist())
                         | set(perm[test_end:].tolist()))

        # Pass fold as val_seed_extra so each fold gets its own val draw
        # (different val neurons per fold, drawn from that fold's own
        # train_neurons set).
        self._finalize_split(train_neurons, test_neurons,
                             val_seed_extra=fold)

        val_str = (f", val={len(self._val_neuron_indices):,} neurons"
                   if self._val_neuron_indices is not None else "")
        print(f"  CV {n_folds}-fold split (fold {fold}/{n_folds}, "
              f"seed={seed}): "
              f"train={len(self._train_neuron_indices):,} neurons"
              f"{val_str}, test={len(test_neurons):,} neurons, "
              f"cross={self._n_cross_pairs:,} pairs discarded")

    def _split_group_kfold(
        self,
        *,
        group_labels,
        eligible_group_ids,
        fold: int,
        n_folds: int,
        seed: int,
        label: str,
    ):
        """Hold out complete independently defined groups."""
        from connectoformer.group_splits import balanced_group_folds

        labels = np.asarray(group_labels, dtype=np.int64)
        if labels.shape != (self.M,):
            raise ValueError(
                f"group_labels must have shape ({self.M},); got {labels.shape}")
        if not (0 <= fold < n_folds):
            raise ValueError(
                f"group_fold must be in [0, {n_folds}); got {fold}")

        assignment = balanced_group_folds(
            labels,
            n_folds=n_folds,
            seed=seed,
            eligible_group_ids=eligible_group_ids,
        )
        test_groups = {
            group_id for group_id, group_fold in assignment.items()
            if group_fold == fold
        }
        test_neurons = {
            idx for idx, group_id in enumerate(labels.tolist())
            if group_id in test_groups
        }
        train_neurons = set(range(self.M)) - test_neurons
        if not test_neurons:
            raise ValueError(f"{label} fold {fold} has no test neurons")

        self._group_fold_assignment = assignment
        self._heldout_group_ids = sorted(test_groups)
        self._eligible_group_ids = sorted(assignment)
        self._finalize_split(
            train_neurons,
            test_neurons,
            val_seed_extra=fold,
        )
        print(
            f"  {label} groups: eligible={len(assignment)}, "
            f"held_out={len(test_groups)}, fold={fold}/{n_folds - 1}; "
            f"neurons train={len(self._train_neuron_indices):,}, "
            f"val={len(self._val_neuron_indices) if self._val_neuron_indices is not None else 0:,}, "
            f"test={len(self._test_neuron_indices):,}"
        )

    def _split_spatial_ball(self, n_seeds: int, radius: float, seed: int):
        """Inductive split by spatial-ball mask.

        Picks ``n_seeds`` random somas as ball centers (deterministic
        given ``seed``), marks all somas within ``radius`` of any
        center as TRAIN, the rest as TEST. Tests generalization to
        held-out spatial neighborhoods --- a soft, stochastic
        complement to the anatomy-defined region split.

        ``radius`` is in the same units as ``soma_positions`` (typically
        nanometers for FlyWire data; e.g. 100000.0 = 100 micrometers).
        """
        if n_seeds <= 0:
            raise ValueError(
                f"spatial_ball_n_seeds must be >0; got {n_seeds}")
        if radius <= 0:
            raise ValueError(
                f"spatial_ball_radius must be >0; got {radius}")
        if n_seeds > self.M:
            raise ValueError(
                f"spatial_ball_n_seeds ({n_seeds}) exceeds M ({self.M})")

        rng = np.random.RandomState(seed)
        seed_indices = rng.choice(self.M, size=n_seeds, replace=False)

        tree = cKDTree(self._soma_np)
        train_set = set()
        for c_idx in seed_indices:
            center = self._soma_np[int(c_idx)]
            nearby = tree.query_ball_point(center, r=radius)
            train_set.update(nearby)

        train_neurons = sorted(train_set)
        test_neurons = sorted(set(range(self.M)) - train_set)

        if not train_neurons:
            raise ValueError(
                "spatial_ball split produced empty train set; "
                "increase radius or n_seeds")
        if not test_neurons:
            raise ValueError(
                "spatial_ball split produced empty test set; "
                "decrease radius or n_seeds")

        self._finalize_split(set(train_neurons), set(test_neurons))

        val_str = (f", val={len(self._val_neuron_indices):,} neurons"
                   if self._val_neuron_indices is not None else "")
        print(f"  Spatial-ball split (n_seeds={n_seeds}, "
              f"radius={radius:.0f}, seed={seed}): "
              f"train={len(self._train_neuron_indices):,} neurons"
              f"{val_str}, test={len(test_neurons):,} neurons, "
              f"cross={self._n_cross_pairs:,} pairs discarded")

    def _build_adjacency_csr(self, pairs: list[tuple[int, int]]):
        """Build CSR adjacency for fast within-subset positive mining."""
        offsets = np.zeros(self.M + 1, dtype=np.int64)
        if pairs:
            for i, j in pairs:
                offsets[i + 1] += 1
                if not self.directed:
                    offsets[j + 1] += 1
        np.cumsum(offsets, out=offsets)
        neighbors = np.empty(int(offsets[-1]), dtype=np.int32)
        fill = offsets[:-1].copy()
        for i, j in pairs:
            neighbors[fill[i]] = j
            fill[i] += 1
            if not self.directed:
                neighbors[fill[j]] = i
                fill[j] += 1
        return offsets, neighbors

    def _init_pair_sampling_indices(self):
        """Initialize array/CSR views used by dense subset training."""
        self._train_pairs_arr = (
            np.asarray(self.train_pairs, dtype=np.int64).reshape(-1, 2)
            if self.train_pairs else np.empty((0, 2), dtype=np.int64)
        )
        self._test_pairs_arr = (
            np.asarray(self.test_pairs, dtype=np.int64).reshape(-1, 2)
            if self.test_pairs else np.empty((0, 2), dtype=np.int64)
        )
        self._val_pairs_arr = (
            np.asarray(self.val_pairs, dtype=np.int64).reshape(-1, 2)
            if self.val_pairs else np.empty((0, 2), dtype=np.int64)
        )
        self._train_adj_offsets, self._train_adj_neighbors = self._build_adjacency_csr(
            self.train_pairs)
        self._test_adj_offsets, self._test_adj_neighbors = self._build_adjacency_csr(
            self.test_pairs)
        self._val_adj_offsets, self._val_adj_neighbors = self._build_adjacency_csr(
            self.val_pairs)

    def _split_structures(self, split: str | None):
        """Return pair arrays / adjacency / partition for a split."""
        if split == "train":
            pairs_arr = self._train_pairs_arr
            offsets = self._train_adj_offsets
            neighbors = self._train_adj_neighbors
            partition = self._train_neuron_indices
        elif split == "test":
            pairs_arr = self._test_pairs_arr
            offsets = self._test_adj_offsets
            neighbors = self._test_adj_neighbors
            partition = self._test_neuron_indices
        elif split == "val":
            pairs_arr = self._val_pairs_arr
            offsets = self._val_adj_offsets
            neighbors = self._val_adj_neighbors
            partition = self._val_neuron_indices
        else:
            pairs_arr = np.asarray(self.pos_pairs, dtype=np.int64).reshape(-1, 2)
            offsets, neighbors = self._build_adjacency_csr(self.pos_pairs)
            partition = None
        return pairs_arr, offsets, neighbors, partition

    def sample_dense_neuron_subset(
        self,
        max_neurons: int,
        split: str = "train",
        allowed_indices: np.ndarray | None = None,
        seed_nodes: np.ndarray | None = None,
        uniform_fill_frac: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> torch.Tensor:
        """Sample a neuron subset with high internal edge density.

        Strategy:
          1. optionally start from provided seed nodes;
          2. otherwise sample seed train edges and add their endpoints;
          3. expand over positive neighbors;
          4. optionally add KNN hard-negative neighbors;
          5. fill remaining slots uniformly from the valid partition.
        """
        rng = self._rng if rng is None else rng
        max_neurons = int(max_neurons)
        uniform_fill_frac = float(np.clip(uniform_fill_frac, 0.0, 1.0))
        if max_neurons <= 0:
            return torch.zeros(0, dtype=torch.long)

        pairs_arr, offsets, neighbors, partition = self._split_structures(split)

        allowed_mask = np.ones(self.M, dtype=bool)
        if partition is not None:
            allowed_mask[:] = False
            allowed_mask[partition] = True
        if allowed_indices is not None:
            mask = np.zeros(self.M, dtype=bool)
            mask[np.asarray(allowed_indices, dtype=np.int64)] = True
            allowed_mask &= mask

        allowed = np.flatnonzero(allowed_mask)
        if len(allowed) == 0:
            return torch.zeros(0, dtype=torch.long)
        if len(allowed) <= max_neurons:
            return torch.from_numpy(allowed.astype(np.int64))

        dense_target = max(1, int(round(max_neurons * (1.0 - uniform_fill_frac))))
        dense_target = min(dense_target, max_neurons)

        if len(pairs_arr) > 0:
            valid_edge_mask = allowed_mask[pairs_arr[:, 0]] & allowed_mask[pairs_arr[:, 1]]
            edge_idx = np.flatnonzero(valid_edge_mask)
        else:
            edge_idx = np.zeros(0, dtype=np.int64)

        selected = np.zeros(self.M, dtype=bool)
        frontier = []
        if seed_nodes is not None:
            seed_nodes = np.asarray(seed_nodes, dtype=np.int64).reshape(-1)
            seed_nodes = np.unique(seed_nodes)
            seed_nodes = seed_nodes[allowed_mask[seed_nodes]]
            if len(seed_nodes) > dense_target:
                seed_nodes = rng.choice(seed_nodes, size=dense_target, replace=False)
            if len(seed_nodes) > 0:
                selected[seed_nodes] = True
                frontier = np.asarray(seed_nodes, dtype=np.int64).tolist()

        target_seed_edges = max(1, min(len(edge_idx), max_neurons // 8, 128))
        if not frontier and len(edge_idx) > 0:
            chosen = rng.choice(edge_idx, size=target_seed_edges, replace=False)
            seeds = pairs_arr[chosen]
            edge_seed_nodes = np.unique(seeds.reshape(-1))
            edge_seed_nodes = edge_seed_nodes[allowed_mask[edge_seed_nodes]]
            selected[edge_seed_nodes] = True
            frontier = edge_seed_nodes.tolist()

        if not frontier:
            seed_nodes = rng.choice(allowed, size=min(max_neurons, 64), replace=False)
            selected[seed_nodes] = True
            frontier = seed_nodes.tolist()

        frontier_cursor = 0
        frontier_attempts = 0
        max_frontier_attempts = max_neurons * 4
        while selected.sum() < dense_target and frontier_cursor < len(frontier) \
                and frontier_attempts < max_frontier_attempts:
            center = frontier[frontier_cursor]
            frontier_cursor += 1
            nbr = neighbors[offsets[center]:offsets[center + 1]]
            nbr = nbr[allowed_mask[nbr]]
            nbr = nbr[~selected[nbr]]
            frontier_attempts += 1
            if len(nbr) == 0:
                continue
            take_n = min(dense_target - int(selected.sum()), len(nbr), 32)
            take = rng.choice(nbr, size=take_n, replace=False)
            selected[take] = True
            frontier.extend(np.asarray(take, dtype=np.int64).tolist())

        # Add hard-negative-relevant neighbors from soma-KNN when available.
        if selected.sum() < dense_target and self._knn_indices is not None:
            chosen_nodes = np.flatnonzero(selected)
            if len(chosen_nodes) > 0:
                knn_attempts = 0
                while selected.sum() < dense_target and knn_attempts < max_neurons * 4:
                    i = int(rng.choice(chosen_nodes))
                    nbr = self._knn_indices[i]
                    nbr = nbr[allowed_mask[nbr]]
                    nbr = nbr[~selected[nbr]]
                    knn_attempts += 1
                    if len(nbr) == 0:
                        continue
                    j = int(rng.choice(nbr))
                    selected[j] = True

        # Fill any remaining dense slack uniformly from the allowed partition.
        if selected.sum() < dense_target:
            remaining = allowed[~selected[allowed]]
            if len(remaining) > 0:
                take_n = min(dense_target - int(selected.sum()), len(remaining))
                take = rng.choice(remaining, size=take_n, replace=False)
                selected[take] = True

        # Finally, reserve some purely uniform slots for broader coverage.
        if selected.sum() < max_neurons:
            remaining = allowed[~selected[allowed]]
            if len(remaining) > 0:
                take_n = min(max_neurons - int(selected.sum()), len(remaining))
                take = rng.choice(remaining, size=take_n, replace=False)
                selected[take] = True

        subset = np.flatnonzero(selected)
        subset.sort()
        return torch.from_numpy(subset.astype(np.int64))

    def sample_pairs_within_subset(
        self,
        subset_idx: torch.Tensor,
        n_pos: int,
        n_neg: int,
        device: torch.device = torch.device("cpu"),
        split: str = "train",
        return_syn_counts: bool = False,
        exclude_pairs: set | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple:
        """Sample many positive/negative pairs from the induced subset graph."""
        rng = self._rng if rng is None else rng
        subset_np = np.asarray(subset_idx.detach().cpu(), dtype=np.int64)
        if len(subset_np) == 0:
            pos_src = torch.zeros(0, dtype=torch.long, device=device)
            pos_tgt = torch.zeros(0, dtype=torch.long, device=device)
            neg_src = torch.zeros(0, dtype=torch.long, device=device)
            neg_tgt = torch.zeros(0, dtype=torch.long, device=device)
            if return_syn_counts:
                return pos_src, pos_tgt, neg_src, neg_tgt, torch.zeros(
                    0, dtype=torch.float32, device=device)
            return pos_src, pos_tgt, neg_src, neg_tgt

        _, offsets, neighbors, _ = self._split_structures(split)
        in_subset = np.zeros(self.M, dtype=bool)
        in_subset[subset_np] = True
        exclude_pairs = exclude_pairs or set()

        pos_candidates = []
        for i in subset_np.tolist():
            nbr = neighbors[offsets[i]:offsets[i + 1]]
            nbr = nbr[in_subset[nbr]]
            if not self.directed:
                nbr = nbr[nbr > i]
            for j in nbr.tolist():
                pair = (i, int(j)) if self.directed else (min(i, int(j)), max(i, int(j)))
                if pair not in exclude_pairs:
                    pos_candidates.append(pair)

        if len(pos_candidates) == 0:
            pos_src = torch.zeros(0, dtype=torch.long, device=device)
            pos_tgt = torch.zeros(0, dtype=torch.long, device=device)
            pos = []
        else:
            pos_idx = rng.choice(
                len(pos_candidates),
                size=min(n_pos, len(pos_candidates)) if len(pos_candidates) < n_pos else n_pos,
                replace=len(pos_candidates) < n_pos,
            )
            pos = [pos_candidates[int(i)] for i in np.asarray(pos_idx).reshape(-1)]
            pos_src = torch.tensor([p[0] for p in pos], device=device)
            pos_tgt = torch.tensor([p[1] for p in pos], device=device)

        n_hard = 0
        if n_neg > 0 and self.hard_negative_frac > 0 and self._knn_indices is not None:
            n_hard = int(n_neg * self.hard_negative_frac)
        n_random = max(0, n_neg - n_hard)

        directed = getattr(self, 'directed', False)
        pos_lookup = self._pos_set_directed if directed else self._pos_set
        subset_list = subset_np.tolist()
        neg = []
        attempts = 0
        max_attempts = max(n_random * 10, 1000)
        while len(neg) < n_random and attempts < max_attempts:
            i = int(rng.choice(subset_list))
            j = int(rng.choice(subset_list))
            attempts += 1
            if i == j:
                continue
            check_pair = (i, j) if directed else (min(i, j), max(i, j))
            if check_pair not in pos_lookup and check_pair not in exclude_pairs:
                neg.append((i, j) if directed else check_pair)

        hard = []
        attempts = 0
        max_attempts = max(n_hard * 10, 1000)
        while len(hard) < n_hard and attempts < max_attempts and self._knn_indices is not None:
            i = int(rng.choice(subset_list))
            nbr = self._knn_indices[i]
            nbr = nbr[in_subset[nbr]]
            attempts += 1
            if len(nbr) == 0:
                continue
            j = int(rng.choice(nbr))
            if i == j:
                continue
            check_pair = (i, j) if directed else (min(i, j), max(i, j))
            if check_pair not in pos_lookup and check_pair not in exclude_pairs:
                hard.append((i, j) if directed else check_pair)

        neg.extend(hard)
        neg_src = torch.tensor([p[0] for p in neg], device=device) \
            if neg else torch.zeros(0, dtype=torch.long, device=device)
        neg_tgt = torch.tensor([p[1] for p in neg], device=device) \
            if neg else torch.zeros(0, dtype=torch.long, device=device)

        if return_syn_counts:
            syn_counts = torch.tensor(
                [self._pair_syn_count.get((min(p[0], p[1]), max(p[0], p[1])), 1)
                 for p in pos],
                dtype=torch.float32, device=device,
            )
            return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts

        return pos_src, pos_tgt, neg_src, neg_tgt

    def _rejection_sample_negatives(
        self, n_neg: int, rng: np.random.Generator,
        partition_indices: np.ndarray = None,
    ) -> list:
        """Sample negative pairs via rejection sampling.

        Args:
            n_neg: number of negatives to sample.
            rng: random generator.
            partition_indices: if set, sample both endpoints from this array
                (for spatial split partition-aware negatives).
        """
        directed = getattr(self, 'directed', False)
        pos_lookup = self._pos_set_directed if directed else self._pos_set
        neg = []
        max_attempts = n_neg * 10
        attempts = 0
        if partition_indices is not None:
            n_part = len(partition_indices)
            while len(neg) < n_neg and attempts < max_attempts:
                batch = max(n_neg - len(neg), 256)
                ii = rng.choice(partition_indices, size=batch)
                jj = rng.choice(partition_indices, size=batch)
                for k in range(batch):
                    i, j = int(ii[k]), int(jj[k])
                    if i == j:
                        continue
                    check_pair = (i, j) if directed else (min(i, j), max(i, j))
                    if check_pair not in pos_lookup:
                        neg.append((i, j) if directed else check_pair)
                        if len(neg) >= n_neg:
                            break
                attempts += batch
        else:
            M = self.M
            while len(neg) < n_neg and attempts < max_attempts:
                batch = max(n_neg - len(neg), 256)
                ii = rng.integers(0, M, size=batch)
                jj = rng.integers(0, M, size=batch)
                for k in range(batch):
                    i, j = int(ii[k]), int(jj[k])
                    if i == j:
                        continue
                    check_pair = (i, j) if directed else (min(i, j), max(i, j))
                    if check_pair not in pos_lookup:
                        neg.append((i, j) if directed else check_pair)
                        if len(neg) >= n_neg:
                            break
                attempts += batch
        return neg

    def _sample_hard_negatives(
        self, n_hard: int, rng: np.random.Generator,
        partition_indices_set: set = None,
    ) -> list:
        """Sample hard negatives: KNN neighbors that are NOT connected.

        Args:
            n_hard: number of hard negatives.
            rng: random generator.
            partition_indices_set: if set, only sample pairs where both
                endpoints are in this partition.
        """
        directed = getattr(self, 'directed', False)
        pos_lookup = self._pos_set_directed if directed else self._pos_set
        hard = []
        max_attempts = n_hard * 10
        attempts = 0
        M = self.M
        knn = self._knn_indices
        while len(hard) < n_hard and attempts < max_attempts:
            i = rng.integers(0, M)
            if partition_indices_set is not None and i not in partition_indices_set:
                attempts += 1
                continue
            j_pool = knn[i]
            j = int(rng.choice(j_pool))
            if partition_indices_set is not None and j not in partition_indices_set:
                attempts += 1
                continue
            check_pair = (i, j) if directed else (min(i, j), max(i, j))
            if check_pair not in pos_lookup:
                hard.append((i, j) if directed else check_pair)
            attempts += 1
        return hard

    def sample_batch(
        self,
        n_pos: int,
        n_neg: int,
        device: torch.device = torch.device("cpu"),
        split: str = None,
        return_syn_counts: bool = False,
    ) -> tuple:
        """Sample a batch using the target's mutable training RNG."""
        return self._sample_batch_with_rng(
            self._rng,
            n_pos=n_pos,
            n_neg=n_neg,
            device=device,
            split=split,
            return_syn_counts=return_syn_counts,
        )

    def sample_batch_seeded(
        self,
        seed: int,
        n_pos: int,
        n_neg: int,
        device: torch.device = torch.device("cpu"),
        split: str = None,
        return_syn_counts: bool = False,
    ) -> tuple:
        """Sample a deterministic batch without mutating training RNG state."""
        rng = np.random.default_rng(seed)
        return self._sample_batch_with_rng(
            rng,
            n_pos=n_pos,
            n_neg=n_neg,
            device=device,
            split=split,
            return_syn_counts=return_syn_counts,
        )

    def get_rng_state(self):
        """Return a deep copy of the mutable training RNG state."""
        return copy.deepcopy(self._rng.bit_generator.state)

    def set_rng_state(self, state) -> None:
        """Restore the mutable training RNG state."""
        if state is None:
            return
        self._rng.bit_generator.state = copy.deepcopy(state)

    def _sample_batch_with_rng(
        self,
        rng: np.random.Generator,
        n_pos: int,
        n_neg: int,
        device: torch.device = torch.device("cpu"),
        split: str = None,
        return_syn_counts: bool = False,
    ) -> tuple:
        """Sample a batch of positive and negative pairs.

        Args:
            n_pos: number of positive pairs to sample.
            n_neg: number of negative pairs to sample.
            device: target device for tensors.
            split: "train", "test", or None (all pairs).
            return_syn_counts: if True, return a 5th element with
                per-positive-pair syn_count tensor (P,).

        Returns:
            (pos_src, pos_tgt, neg_src, neg_tgt) — each (n,) long tensor.
            If return_syn_counts: 5-tuple with syn_counts (P,) as last.
        """
        # Select positive pair pool based on split.
        if split == "train":
            pool = self.train_pairs
        elif split == "test":
            pool = self.test_pairs
        elif split == "val":
            pool = self.val_pairs
        else:
            pool = self.pos_pairs

        # Positive pairs.
        n_pos = min(n_pos, len(pool)) if pool else 0
        if n_pos > 0:
            idx = rng.choice(len(pool), size=n_pos, replace=True)
            pos = [pool[i] for i in idx]
            pos_src = torch.tensor([p[0] for p in pos], device=device)
            pos_tgt = torch.tensor([p[1] for p in pos], device=device)
        else:
            pos = []
            pos_src = torch.zeros(0, dtype=torch.long, device=device)
            pos_tgt = torch.zeros(0, dtype=torch.long, device=device)

        # Determine partition for negative sampling (inductive splits).
        # Applies to any split mode that sets _{train,val,test}_neuron_indices
        # (spatial, neuron_holdout, cv_4fold, spatial_ball, and group-kfold),
        # ensuring negatives come from the same neuron partition as positives.
        partition_indices = None
        partition_indices_set = None
        if split is not None and self._train_neuron_indices is not None:
            if split == "train":
                partition_indices = self._train_neuron_indices
                partition_indices_set = set(partition_indices.tolist())
            elif split == "test" and self._test_neuron_indices is not None:
                partition_indices = self._test_neuron_indices
                partition_indices_set = set(partition_indices.tolist())
            elif split == "val" and self._val_neuron_indices is not None:
                partition_indices = self._val_neuron_indices
                partition_indices_set = set(partition_indices.tolist())

        # Negative pairs: mix of random + hard.
        if n_neg > 0:
            n_hard = 0
            if self.hard_negative_frac > 0 and self._knn_indices is not None:
                n_hard = int(n_neg * self.hard_negative_frac)
            n_random = n_neg - n_hard

            neg = []
            if n_random > 0:
                neg.extend(self._rejection_sample_negatives(
                    n_random, rng, partition_indices,
                ))
            if n_hard > 0:
                neg.extend(self._sample_hard_negatives(
                    n_hard, rng, partition_indices_set,
                ))

            neg_src = torch.tensor([p[0] for p in neg], device=device)
            neg_tgt = torch.tensor([p[1] for p in neg], device=device)
        else:
            neg_src = torch.zeros(0, dtype=torch.long, device=device)
            neg_tgt = torch.zeros(0, dtype=torch.long, device=device)

        if return_syn_counts:
            syn_counts = torch.tensor(
                [self._pair_syn_count.get(p, 1) for p in pos],
                dtype=torch.float32, device=device,
            )
            return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts

        return pos_src, pos_tgt, neg_src, neg_tgt

    def all_pairs(
        self,
        device: torch.device = torch.device("cpu"),
        split: str = None,
    ) -> tuple:
        """Not supported at FlyWire scale. Use sample_batch() instead."""
        raise RuntimeError(
            f"all_pairs() is not supported for M={self.M} (FlyWire scale). "
            f"Use sample_batch() instead."
        )


class SyntheticConnectivityTarget(FlyWireConnectivityTarget):
    """Synthetic connectivity ground truth for no-data smoke tests.

    Positive pairs come from a simple generative rule:
    - "clustered" (default): intra-lineage + spatial proximity -> connected.
    - "rendezvous": intra-lineage + paired neuroblast cross-lineage -> connected.
      Requires neuroblast_pairs specifying which neuroblasts are partners.

    The pairs are fed through :class:`FlyWireConnectivityTarget`, so the
    synthetic target has exactly the same interface as the real one (split
    modes, train/val/test neuron partitions, dense-subset sampling, hard
    negatives, ``partition_indices`` rejection sampling, ...). Each pair gets
    a random direction (for ``directed=True``) and a random synapse count.
    Lineage / morphology-motif group splits use the neuroblast ids as groups;
    the super-class ``spatial`` splits are not available.
    """

    def __init__(
        self,
        soma_positions: torch.Tensor,
        neuroblast_ids: torch.Tensor,
        proximity_threshold: float = 4.0,
        mode: str = "clustered",
        neuroblast_pairs: list = None,
        split_mode: str = "neuron_holdout",
        seed: int = 42,
        max_syn_count: int = 20,
        **kwargs,
    ):
        """
        Args:
            soma_positions:  (M, 3)
            neuroblast_ids:  (M,) — integer neuroblast assignment.
            proximity_threshold: max distance for inter-lineage connections (clustered mode).
            mode: "clustered" or "rendezvous".
            neuroblast_pairs: list of (nb_a, nb_b) tuples for rendezvous mode.
            split_mode / seed / **kwargs: forwarded to FlyWireConnectivityTarget
                (e.g. hard_negative_frac, directed, cv_fold, val_frac).
            max_syn_count: synapse counts are drawn uniformly from [1, max_syn_count].
        """
        import pandas as pd

        if mode == "clustered":
            pos_pairs = self._build_clustered_pairs(
                soma_positions, neuroblast_ids, proximity_threshold)
        elif mode == "rendezvous":
            if neuroblast_pairs is None:
                raise ValueError("neuroblast_pairs required for rendezvous mode")
            pos_pairs = self._build_rendezvous_pairs(
                neuroblast_ids, neuroblast_pairs)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")
        self.mode = mode

        rng = np.random.default_rng(seed + 7_919)
        pairs = np.asarray(pos_pairs, dtype=np.int64).reshape(-1, 2)
        flip = rng.random(len(pairs)) < 0.5
        pre = np.where(flip, pairs[:, 1], pairs[:, 0])
        post = np.where(flip, pairs[:, 0], pairs[:, 1])
        connections_df = pd.DataFrame({
            "pre_root_id": pre,
            "post_root_id": post,
            "syn_count": rng.integers(1, max_syn_count + 1, size=len(pairs)),
        })

        if split_mode in ("lineage_kfold", "morphology_motif_kfold"):
            kwargs.setdefault(
                "group_labels",
                np.asarray(neuroblast_ids.detach().cpu().numpy(), dtype=np.int64))

        super().__init__(
            connections_df,
            neuron_ids=list(range(int(soma_positions.shape[0]))),
            soma_positions=soma_positions,
            split_mode=split_mode,
            seed=seed,
            **kwargs,
        )

    @staticmethod
    def _build_clustered_pairs(soma_positions, neuroblast_ids, proximity_threshold):
        """Intra-lineage + spatial proximity -> positive pairs.

        Uses group-by for intra-lineage (O(M * max_neurons_per_NB)) and
        cKDTree.query_pairs for spatial proximity (O(M log M)).
        """
        M = soma_positions.shape[0]
        pos_set = set()

        # 1. Intra-lineage pairs: group neurons by neuroblast.
        nb_groups = {}
        for i in range(M):
            nb = neuroblast_ids[i].item() if hasattr(neuroblast_ids[i], 'item') else int(neuroblast_ids[i])
            nb_groups.setdefault(nb, []).append(i)

        for neurons in nb_groups.values():
            for a_idx in range(len(neurons)):
                for b_idx in range(a_idx + 1, len(neurons)):
                    i, j = neurons[a_idx], neurons[b_idx]
                    pos_set.add((min(i, j), max(i, j)))

        # 2. Spatial proximity pairs: cKDTree.query_pairs in O(M log M).
        coords_np = soma_positions.detach().cpu().numpy().astype(np.float64)
        tree = cKDTree(coords_np)
        close_pairs = tree.query_pairs(r=proximity_threshold, output_type='set')
        for (i, j) in close_pairs:
            pos_set.add((min(i, j), max(i, j)))

        return sorted(pos_set)

    @staticmethod
    def _build_rendezvous_pairs(neuroblast_ids, neuroblast_pairs):
        """Intra-lineage + paired neuroblast cross-lineage -> positive pairs.

        Uses group-by for both intra-lineage and cross-lineage pairs.
        """
        M = neuroblast_ids.shape[0]
        paired_set = set()
        for a, b in neuroblast_pairs:
            paired_set.add((min(a, b), max(a, b)))

        # Group neurons by neuroblast.
        nb_groups = {}
        for i in range(M):
            nb = neuroblast_ids[i].item() if hasattr(neuroblast_ids[i], 'item') else int(neuroblast_ids[i])
            nb_groups.setdefault(nb, []).append(i)

        pos_set = set()

        # Intra-lineage pairs.
        for neurons in nb_groups.values():
            for a_idx in range(len(neurons)):
                for b_idx in range(a_idx + 1, len(neurons)):
                    i, j = neurons[a_idx], neurons[b_idx]
                    pos_set.add((min(i, j), max(i, j)))

        # Cross-lineage pairs for paired neuroblasts.
        for (nb_a, nb_b) in paired_set:
            neurons_a = nb_groups.get(nb_a, [])
            neurons_b = nb_groups.get(nb_b, [])
            for i in neurons_a:
                for j in neurons_b:
                    pos_set.add((min(i, j), max(i, j)))

        return sorted(pos_set)
