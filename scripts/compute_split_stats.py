#!/usr/bin/env python3
"""Split statistics for the camera-ready Random / Region / Ball splits (Table 1).

Rebuilds the train/val/test partition of every evaluation panel of the
camera-ready study with ``FlyWireConnectivityTarget``, on the exact
training-order neuron list stored in that panel (written by
``scripts/run_camera_ready_study.py``). Each rebuilt partition is checked
against the panel: restricting it to neurons with <= 2048 tokens must
reproduce the panel's saved train/val/test indices exactly, and for Ball the
recomputed centers must reproduce the in-ball (train + val) set.

Counts are for all neurons, before the 2048-token filter, as in Table 1.
Pairs are directed positive pairs (>= 5 synapses); pairs whose endpoints lie
in two different partitions are counted as "cross" and discarded.

Outputs in ``--output-dir`` (default ``<panels-dir>/../split_stats``):
- ``split_statistics.csv``: one row per partition plus Random mean and Ball
  mean +/- SD rows;
- ``table1.md``: Table 1 (thousands of neurons and pairs);
- ``partitions/<panel>.npz``: soma positions, partition labels and ball
  centers, read by ``eval/render_split_figures.py`` (Appendix K).

Usage:
    # Freeze the 30 panels (arms 0-29 cover every panel once), then:
    python scripts/compute_split_stats.py --panels-dir results/camera_ready/panels
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch

from connectoformer.conn_target import FlyWireConnectivityTarget
from connectoformer.loaders import load_connections, load_neuron_coordinates
from connectoformer.paths import FLYWIRE_FILES

PARTITIONS = {"train": 0, "val": 1, "test": 2}
COUNT_FIELDS = ("train_neurons", "val_neurons", "test_neurons",
                "train_pos_pairs", "val_pos_pairs", "test_pos_pairs", "cross_pairs")


def _load_study():
    path = REPO_ROOT / "configs" / "camera_ready_table2_sweep.py"
    spec = importlib.util.spec_from_file_location("camera_ready_table2_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs() -> dict:
    """Connections, soma positions and super-classes, as in data_loading._load_real_data."""
    coord_df = load_neuron_coordinates()
    conn_df = load_connections(use_threshold=True)
    universe = set(coord_df.index) & (set(conn_df["pre_root_id"]) | set(conn_df["post_root_id"]))
    cls = pd.read_csv(FLYWIRE_FILES["classification"]).set_index("root_id")["super_class"]
    return {"coord_df": coord_df, "conn_df": conn_df, "universe": universe,
            "super_class": cls[cls.apply(lambda v: isinstance(v, str))].to_dict()}


def build_partition(inputs: dict, neuron_ids: list, overrides: dict) -> dict:
    """Rebuild one split on the given neuron order; return labels, counts and centers."""
    if set(neuron_ids) != inputs["universe"]:
        raise ValueError("Panel neuron set differs from coordinates ∩ connections")
    conn_df = inputs["conn_df"]
    rid_set = set(neuron_ids)
    conn_filtered = conn_df[conn_df["pre_root_id"].isin(rid_set)
                            & conn_df["post_root_id"].isin(rid_set)]
    soma = inputs["coord_df"].loc[neuron_ids, ["x", "y", "z"]].values.astype(np.float32)
    mode = overrides["conn_split_mode"]
    kwargs = dict(connections_df=conn_filtered, neuron_ids=neuron_ids,
                  soma_positions=torch.from_numpy(soma), hard_negative_frac=0.0,
                  split_mode=mode, directed=overrides["directed"],
                  val_frac=overrides["val_frac"])
    # Mirror the seed/fold arguments data_loading passes for each split mode.
    if mode == "cv_4fold":
        kwargs.update(seed=overrides["random_seed"], cv_fold=overrides["cv_fold"])
    elif mode == "spatial_ball":
        kwargs.update(seed=overrides["random_seed"],
                      spatial_ball_n_seeds=overrides["spatial_ball_n_seeds"],
                      spatial_ball_radius=overrides["spatial_ball_radius"])
    elif mode == "spatial_inverse_bridgeval":
        kwargs["neuron_labels"] = {i: inputs["super_class"].get(rid, "unknown")
                                   for i, rid in enumerate(neuron_ids)}
    else:
        raise ValueError(f"Unsupported split mode for Table 1: {mode}")
    target = FlyWireConnectivityTarget(**kwargs)

    label = np.full(len(neuron_ids), -1, dtype=np.int8)
    for split, code in PARTITIONS.items():
        label[getattr(target, f"_{split}_neuron_indices")] = code
    if (label < 0).any():
        raise ValueError(f"{int((label < 0).sum())} neurons unassigned")

    centers = np.zeros((0, 3), dtype=np.float32)
    if mode == "spatial_ball":
        # Same draw as FlyWireConnectivityTarget._split_spatial_ball.
        center_idx = np.random.RandomState(overrides["random_seed"]).choice(
            len(neuron_ids), size=overrides["spatial_ball_n_seeds"], replace=False)
        centers = soma[center_idx]
        dist = np.linalg.norm(soma[:, None, :] - centers[None], axis=-1).min(1)
        if not np.array_equal(dist <= overrides["spatial_ball_radius"], label != PARTITIONS["test"]):
            raise ValueError("Recomputed ball centers do not reproduce the split")

    counts = {f"{split}_neurons": int((label == code).sum()) for split, code in PARTITIONS.items()}
    counts.update({f"{split}_pos_pairs": len(getattr(target, f"{split}_pairs")) for split in PARTITIONS})
    counts["cross_pairs"] = int(target._n_cross_pairs)
    counts["total_neurons"] = len(neuron_ids)
    counts["total_pos_pairs"] = len(target.pos_pairs)
    return {"label": label, "soma_nm": soma, "centers_nm": centers, "counts": counts}


def check_against_panel(label: np.ndarray, panel, cap: int) -> None:
    """The <= cap restriction of the rebuilt partition must equal the frozen panel's."""
    eligible = panel["lengths"] <= cap
    for split, code in PARTITIONS.items():
        rebuilt = np.flatnonzero((label == code) & eligible)
        if not np.array_equal(rebuilt, np.sort(panel[f"{split}_indices"])):
            raise ValueError(f"Rebuilt {split} partition differs from the frozen panel")


def table1(rows: list[dict]) -> dict:
    """Random: mean over 20 folds; Ball: mean and SD over 5 seeds; Region: one partition."""
    out = {}
    for split in ("random", "region", "ball"):
        selected = [r for r in rows if r["split"] == split]
        out[split] = {}
        for field in COUNT_FIELDS:
            values = [r[field] for r in selected]
            out[split][field] = {"mean": statistics.mean(values),
                                 "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                                 "n": len(values)}
    return out


def render_table1(summary: dict) -> str:
    def cell(split, field):
        v = summary[split][field]
        text = f"{v['mean'] / 1000:,.1f}" if "neurons" in field else f"{v['mean'] / 1000:,.0f}"
        if split == "ball":
            sd = f"{v['sd'] / 1000:,.1f}" if "neurons" in field else f"{v['sd'] / 1000:,.0f}"
            text += f" ± {sd}"
        return text
    lines = ["| Split | Train neurons (k) | Val | Test | Train pairs (k) | Val | Test | Cross |",
             "|---|---|---|---|---|---|---|---|"]
    for split in ("random", "region", "ball"):
        lines.append(f"| {split.title()} | " + " | ".join(cell(split, f) for f in COUNT_FIELDS) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--panels-dir", type=Path, required=True,
                        help="<study root>/panels from run_camera_ready_study.py")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or args.panels_dir.parent / "split_stats"
    (output / "partitions").mkdir(parents=True, exist_ok=True)

    study = _load_study()
    cap = study.COMMON["varlen_max_k"]
    arms_by_panel = {}
    for arm in study.SWEEP:
        arms_by_panel.setdefault(arm["panel"], arm)
    missing = [p for p in arms_by_panel if not (args.panels_dir / f"{p}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} panels missing, e.g. {missing[:3]}; "
                                "freeze them with run_camera_ready_study.py --prepare-only")

    inputs = load_inputs()
    rows, region_label = [], None
    for name, arm in arms_by_panel.items():
        with np.load(args.panels_dir / f"{name}.npz") as panel:
            panel = dict(panel)
        if arm["split"] == "region" and region_label is not None:
            # Region is one fixed partition; its five seeds share it.
            check_against_panel(region_label, panel, cap)
            continue
        print(f"== {name}", flush=True)
        part = build_partition(inputs, panel["neuron_ids"].tolist(), arm["overrides"])
        check_against_panel(part["label"], panel, cap)
        if arm["split"] == "region":
            region_label = part["label"]
        np.savez_compressed(output / "partitions" / f"{name}.npz",
                            neuron_ids=panel["neuron_ids"], soma_nm=part["soma_nm"],
                            label=part["label"], eligible=panel["lengths"] <= cap,
                            centers_nm=part["centers_nm"])
        rows.append({"split": arm["split"], "partition": name,
                     "split_mode": arm["overrides"]["conn_split_mode"],
                     "seed": arm["seed"] if arm["split"] != "region" else "",
                     "fold": "" if arm["fold"] is None else arm["fold"], **part["counts"]})

    summary = table1(rows)
    fields = ["split", "partition", "split_mode", "seed", "fold", *COUNT_FIELDS,
              "total_neurons", "total_pos_pairs"]
    with (output / "split_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        for split, label in (("random", "mean"), ("ball", "mean ± SD")):
            writer.writerow({"split": split, "partition": label, **{
                f: (f"{summary[split][f]['mean']:.1f}" if split == "random" else
                    f"{summary[split][f]['mean']:.1f} ± {summary[split][f]['sd']:.1f}")
                for f in COUNT_FIELDS}})
    markdown = render_table1(summary)
    (output / "table1.md").write_text(markdown)
    print(markdown)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
