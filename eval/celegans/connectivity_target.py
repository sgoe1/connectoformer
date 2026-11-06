"""C. elegans connectivity target for zero-shot cross-species evaluation.

Loads processed C. elegans connectivity data and provides exhaustive
positive/negative pair enumeration (302^2 is trivial — no sampling needed).
"""

import csv
from pathlib import Path

import numpy as np
import torch


class CelegansConnectivityTarget:
    """Exhaustive connectivity evaluation for C. elegans.

    Unlike FlyWireConnectivityTarget (which samples pairs from 138K neurons),
    C. elegans has ~300 neurons so we enumerate all pairs.
    """

    def __init__(self, data_dir: str = "data/celegans"):
        data_dir = Path(data_dir)
        conn_path = data_dir / "connections.csv"
        names_path = data_dir / "neuron_names.csv"

        # Load neuron names
        self.neuron_names = {}
        with open(names_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.neuron_names[int(row["id"])] = row["name"]

        self.n_neurons = len(self.neuron_names)

        # Load positive pairs (exclude self-connections)
        pos_pairs = set()
        self.syn_counts = {}
        n_self = 0
        with open(conn_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pre = int(row.get("pre_id") or row.get("pre_root_id"))
                post = int(row.get("post_id") or row.get("post_root_id"))
                syn_count = int(row["syn_count"])
                if pre == post:
                    n_self += 1
                    continue
                pos_pairs.add((pre, post))
                self.syn_counts[(pre, post)] = syn_count

        if n_self > 0:
            print(f"  Excluded {n_self} self-connections")

        self.pos_pairs = pos_pairs
        self.n_pos = len(pos_pairs)

        # Enumerate all negative pairs (directed: i→j where (i,j) not in pos)
        neg_pairs = []
        for i in range(self.n_neurons):
            for j in range(self.n_neurons):
                if i != j and (i, j) not in pos_pairs:
                    neg_pairs.append((i, j))

        self.neg_pairs = neg_pairs
        self.n_neg = len(neg_pairs)

        print(f"C. elegans connectivity: {self.n_neurons} neurons, "
              f"{self.n_pos} pos, {self.n_neg} neg pairs")

    def get_all_pairs(self) -> tuple:
        """Return all positive and negative pairs as tensors.

        Returns:
            (pos_src, pos_tgt, neg_src, neg_tgt) — all long tensors.
        """
        pos_list = sorted(self.pos_pairs)
        pos_src = torch.tensor([p[0] for p in pos_list], dtype=torch.long)
        pos_tgt = torch.tensor([p[1] for p in pos_list], dtype=torch.long)

        neg_src = torch.tensor([p[0] for p in self.neg_pairs], dtype=torch.long)
        neg_tgt = torch.tensor([p[1] for p in self.neg_pairs], dtype=torch.long)

        return pos_src, pos_tgt, neg_src, neg_tgt

    def get_hard_neg_mask(self, soma_positions, knn_k: int = 8,
                          symmetric: bool = True) -> np.ndarray:
        """Return a (n_neg,) boolean mask flagging soma-KNN hard negatives.

        For each non-connected pair (i, j) in ``self.neg_pairs``, the pair
        is "hard" if neuron $j$ is among neuron $i$'s ``knn_k`` nearest
        somas (or vice versa, when ``symmetric=True``). This mirrors the
        FlyWire Hard Neg construction but at C. elegans scale: with 302
        neurons, K=8 is roughly the same fraction (~3%) of the population
        that K=32 is on FlyWire (~0.02%). Use ``symmetric=False`` to
        require only one-direction nearness.

        Args:
            soma_positions: (n_neurons, 3) array of soma coordinates.
            knn_k: number of nearest soma neighbors to count as "near".
            symmetric: if True, hard if either endpoint flags the other.

        Returns:
            mask: (n_neg,) np.bool — True for the hard negatives.
        """
        from scipy.spatial import cKDTree
        soma = np.asarray(soma_positions, dtype=np.float64)
        if soma.shape[0] != self.n_neurons:
            raise ValueError(
                f"soma_positions has {soma.shape[0]} rows, "
                f"expected {self.n_neurons}")
        tree = cKDTree(soma)
        # Include self in the query so we can drop it deterministically.
        _, knn = tree.query(soma, k=min(knn_k + 1, self.n_neurons))
        # Drop the self-match (always in column 0 since dist 0).
        knn = knn[:, 1:]

        # Build a bool lookup table: nearest[i, j] = True iff j is in
        # i's KNN. Flat row indexing keeps this O(n_neg).
        nearest = np.zeros((self.n_neurons, self.n_neurons), dtype=bool)
        for i in range(self.n_neurons):
            nearest[i, knn[i]] = True

        neg_arr = np.asarray(self.neg_pairs, dtype=np.int64)
        i = neg_arr[:, 0]
        j = neg_arr[:, 1]
        mask = nearest[i, j]
        if symmetric:
            mask = mask | nearest[j, i]
        return mask
