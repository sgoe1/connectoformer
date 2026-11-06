"""Male-CNS connectivity target for zero-shot transfer evaluation.

Wraps the existing FlyWireConnectivityTarget — male-CNS data is already in
FlyWire-format columns (`pre_root_id`, `post_root_id`, `syn_count`,
`neuropil`) thanks to the renaming step in
`scripts/fetch_neuprint_dataset.py`. The only difference is layout
conventions (the SWC dir is `sk_lod1/` not `sk_lod1_783_healed/`, and
synapse-positions are an optional follow-on fetch).

Usage:
    from eval.malecns.connectivity_target import load_malecns_data

    data = load_malecns_data()  # defaults to paths.MALECNS_DATA_DIR
    # data.connections_df, data.neuron_ids, data.soma_positions,
    # data.neuron_labels, data.swc_dir
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from connectoformer.paths import MALECNS_DATA_DIR


@dataclass
class MaleCNSData:
    """Minimal view of the male-CNS dataset, ready for FlyWireConnectivityTarget."""
    connections_df: pd.DataFrame
    neuron_ids: list[int]                 # ordered list of bodyIds (== root_ids)
    soma_positions: torch.Tensor          # (M, 3) float, in nm
    neuron_labels: dict[int, str]         # neuron_idx -> super_class (best-effort)
    swc_dir: str
    cache_dir: str

    @property
    def M(self) -> int:
        return len(self.neuron_ids)


def _parse_position(value) -> Optional[tuple[float, float, float]]:
    """neuPrint stores soma positions as a string like '[x, y, z]' or '{x:..,y:..,z:..}'.

    The fetch script writes whatever `_coerce_position` returned, which in
    practice is a Python list/tuple coerced to its repr. We accept both list
    and dict shapes here.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return float(value[0]), float(value[1]), float(value[2])
    if isinstance(value, dict):
        return float(value["x"]), float(value["y"]), float(value["z"])
    if isinstance(value, str):
        s = value.strip()
        if not s or s in ("nan", "None", "[]", "{}"):
            return None
        # Two shapes seen in the wild:
        #   "[86080 25408 35776]"    (space-separated; what fetch_neuprint
        #                             _coerce_position writes -- the actual
        #                             malecns format)
        #   "[123.4, 567.8, 90.1]"   (comma-separated; pandas list repr)
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].replace(",", " ")
            parts = inner.split()
            if len(parts) >= 3:
                try:
                    return float(parts[0]), float(parts[1]), float(parts[2])
                except ValueError:
                    return None
        # neuPrint dict-string: "{'x': 123.4, 'y': 567.8, 'z': 90.1}"
        if s.startswith("{"):
            try:
                import ast
                d = ast.literal_eval(s)
                return float(d["x"]), float(d["y"]), float(d["z"])
            except Exception:
                return None
    return None


def load_malecns_data(
    data_dir: str = str(MALECNS_DATA_DIR),
    syn_threshold: int = 5,
) -> MaleCNSData:
    """Load male-CNS dataset into FlyWire-compatible structures.

    Returns a MaleCNSData with neuron_ids, connections, soma positions,
    super_class labels, and the SWC / cache directories. The kept neuron
    set is the triple intersection of (a) neurons with a soma coordinate,
    (b) neurons with a connections-csv edge surviving syn_threshold, and
    (c) neurons with an SWC file on disk.
    """
    data_dir = Path(data_dir)
    swc_dir = data_dir / "sk_lod1"
    cache_dir = data_dir

    print(f"Loading male-CNS dataset from {data_dir}")

    # 1. coordinates.csv → soma positions.
    coords = pd.read_csv(data_dir / "coordinates.csv")
    if "root_id" not in coords.columns:
        raise ValueError(
            f"expected `root_id` column in {data_dir/'coordinates.csv'}; "
            f"got {list(coords.columns)}")
    coords["root_id"] = coords["root_id"].astype(int)
    pos_col = "position" if "position" in coords.columns else None
    if pos_col is None:
        raise ValueError(
            f"expected `position` column in {data_dir/'coordinates.csv'}; "
            f"got {list(coords.columns)}")
    coords["xyz"] = coords[pos_col].apply(_parse_position)
    coords = coords.dropna(subset=["xyz"]).reset_index(drop=True)
    coord_rids = set(coords["root_id"].tolist())
    print(f"  {len(coords):,} neurons with soma coords")

    # 2. connections.csv → synapse-thresholded edges.
    conn = pd.read_csv(data_dir / "connections.csv")
    conn["pre_root_id"] = conn["pre_root_id"].astype(int)
    conn["post_root_id"] = conn["post_root_id"].astype(int)
    if "syn_count" in conn.columns and syn_threshold > 0:
        before = len(conn)
        conn = conn[conn["syn_count"] >= syn_threshold].reset_index(drop=True)
        print(f"  {len(conn):,}/{before:,} edges survive syn_count >= "
              f"{syn_threshold}")
    conn_rids = set(conn["pre_root_id"]) | set(conn["post_root_id"])

    # 3. SWC files on disk.
    if not swc_dir.is_dir():
        raise ValueError(f"SWC directory missing: {swc_dir}")
    swc_rids = {int(p.stem) for p in swc_dir.glob("*.swc")}
    print(f"  {len(swc_rids):,} SWC files in {swc_dir}")

    common = coord_rids & conn_rids & swc_rids
    neuron_ids = sorted(common)
    print(f"  triple intersection (coords ∩ conns ∩ swcs): {len(neuron_ids):,}")

    # 4. Soma positions, ordered by neuron_ids.
    coord_xyz = {int(r): xyz for r, xyz in zip(coords["root_id"], coords["xyz"])}
    soma_arr = np.array([coord_xyz[rid] for rid in neuron_ids], dtype=np.float64)
    soma_positions = torch.from_numpy(soma_arr).float()

    # 5. classification.csv → super_class labels (best-effort).
    neuron_labels: dict[int, str] = {}
    cls_path = data_dir / "classification.csv"
    if cls_path.exists():
        cls = pd.read_csv(cls_path)
        if "root_id" in cls.columns and "super_class" in cls.columns:
            cls["root_id"] = cls["root_id"].astype(int)
            rid_to_idx = {rid: i for i, rid in enumerate(neuron_ids)}
            for rid, sc in zip(cls["root_id"], cls["super_class"]):
                if rid in rid_to_idx and isinstance(sc, str) and sc:
                    neuron_labels[rid_to_idx[rid]] = sc
        print(f"  super_class labels: {len(neuron_labels):,} neurons annotated")
    else:
        print(f"  classification.csv missing — neuron_labels will be empty")

    # 6. Filter connections to keep only edges with both endpoints in the
    #    kept neuron set (FlyWireConnectivityTarget will redo this but we
    #    save it some work).
    kept = set(neuron_ids)
    before = len(conn)
    conn = conn[conn["pre_root_id"].isin(kept) & conn["post_root_id"].isin(kept)
                ].reset_index(drop=True)
    print(f"  {len(conn):,}/{before:,} edges have both endpoints kept")

    return MaleCNSData(
        connections_df=conn,
        neuron_ids=neuron_ids,
        soma_positions=soma_positions,
        neuron_labels=neuron_labels,
        swc_dir=str(swc_dir),
        cache_dir=str(cache_dir),
    )
