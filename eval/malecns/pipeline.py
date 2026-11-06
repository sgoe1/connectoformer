"""Male CNS pipeline orchestrator.

Reads a Python config (see `configs/malecns_config.py`), then dispatches
to per-step functions based on the ENABLE_* flags. Each step is
self-contained — data verification, sanity checks, and zero-shot transfer
evaluation can be re-run independently.

Usage (local):
    python -m eval.malecns.pipeline [--config configs/malecns_config.py]
Usage (HPC):
    sbatch scripts/run_malecns_pipeline.slurm
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from collections import Counter
from pathlib import Path


def load_config(path: str):
    spec = importlib.util.spec_from_file_location("malecns_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _apply_env_overrides(cfg) -> None:
    """Apply SLURM-friendly overrides advertised by run_malecns_pipeline.slurm."""
    if os.environ.get("CHECKPOINT"):
        cfg.CHECKPOINT = os.environ["CHECKPOINT"]
    if os.environ.get("MALECNS_DATA_DIR"):
        cfg.DATA_DIR = os.environ["MALECNS_DATA_DIR"]
        cfg.SWC_DIR = f"{cfg.DATA_DIR}/sk_lod1"
        cfg.CONNECTIONS_CSV = f"{cfg.DATA_DIR}/connections.csv"
        cfg.COORDINATES_CSV = f"{cfg.DATA_DIR}/coordinates.csv"
        cfg.CLASSIFICATION_CSV = f"{cfg.DATA_DIR}/classification.csv"
    if os.environ.get("EVAL_MODE"):
        cfg.EVAL_MODE = os.environ["EVAL_MODE"]

    bool_overrides = {
        "ENABLE_VERIFY": "ENABLE_VERIFY",
        "ENABLE_SANITY": "ENABLE_SANITY",
        "ENABLE_ZERO_SHOT": "ENABLE_ZERO_SHOT",
    }
    for env_name, attr in bool_overrides.items():
        if os.environ.get(env_name) is not None:
            setattr(cfg, attr, _as_bool(os.environ[env_name]))

    int_overrides = {
        "EVAL_N_POS": "EVAL_N_POS",
        "EVAL_N_NEG": "EVAL_N_NEG",
        "MIN_SYNAPSES": "MIN_SYNAPSES",
    }
    for env_name, attr in int_overrides.items():
        if os.environ.get(env_name):
            setattr(cfg, attr, int(os.environ[env_name]))

    if os.environ.get("HARD_NEGATIVE_FRAC"):
        cfg.HARD_NEGATIVE_FRAC = float(os.environ["HARD_NEGATIVE_FRAC"])


# ---------------------------------------------------------------------------
# Step 1: Verify
# ---------------------------------------------------------------------------
def run_verify(cfg) -> bool:
    """File inventory, row counts, column schema. Pure-data, no model.

    Returns True on success, False on missing/malformed inputs.
    """
    print("=" * 60)
    print("Step 1: Verify dataset integrity")
    print("=" * 60)

    expected = [
        ("data dir",           cfg.DATA_DIR,           "dir"),
        ("SWC dir",            cfg.SWC_DIR,            "dir"),
        ("connections.csv",    cfg.CONNECTIONS_CSV,    "file"),
        ("coordinates.csv",    cfg.COORDINATES_CSV,    "file"),
        ("classification.csv", cfg.CLASSIFICATION_CSV, "file"),
    ]
    ok = True
    for label, path, kind in expected:
        if kind == "dir":
            present = os.path.isdir(path)
        else:
            present = os.path.isfile(path)
        marker = "✓" if present else "✗"
        size = ""
        if present and kind == "file":
            size = f" ({os.path.getsize(path) / 1e6:.1f} MB)"
        print(f"  [{marker}] {label:20s}  {path}{size}")
        if not present:
            ok = False

    if not ok:
        print("\nERROR: required paths missing. Aborting.")
        return False

    # Row counts (cheap)
    import csv
    def _count_rows(path):
        with open(path) as f:
            return sum(1 for _ in f) - 1   # minus header

    print(f"\n  connections.csv rows: {_count_rows(cfg.CONNECTIONS_CSV):,}")
    print(f"  coordinates.csv rows: {_count_rows(cfg.COORDINATES_CSV):,}")
    print(f"  classification.csv rows: {_count_rows(cfg.CLASSIFICATION_CSV):,}")

    swcs = list(Path(cfg.SWC_DIR).glob("*.swc"))
    print(f"  SWC files: {len(swcs):,}")
    if not swcs:
        print("ERROR: no SWC files found in SWC_DIR. Aborting.")
        return False

    # Column schema
    with open(cfg.CONNECTIONS_CSV) as f:
        conn_cols = next(csv.reader(f))
    with open(cfg.COORDINATES_CSV) as f:
        coord_cols = next(csv.reader(f))
    with open(cfg.CLASSIFICATION_CSV) as f:
        clf_cols = next(csv.reader(f))
    print(f"\n  connections columns:    {conn_cols}")
    print(f"  coordinates columns:    {coord_cols}")
    print(f"  classification columns: {clf_cols}")

    print("\n  verify: OK")
    return True


# ---------------------------------------------------------------------------
# Step 2: Sanity checks
# ---------------------------------------------------------------------------
def run_sanity(cfg) -> bool:
    """Distribution checks, soma coverage, neuron-name alignment."""
    print("\n" + "=" * 60)
    print("Step 2: Sanity checks")
    print("=" * 60)

    import csv
    import numpy as np

    # SWC stats — vertex counts and bbox extents.
    swcs = list(Path(cfg.SWC_DIR).glob("*.swc"))
    print(f"  scanning {len(swcs):,} SWCs ...")
    sizes, bbox_ext_um = [], []
    t0 = time.time()
    sample = swcs[:5000]   # cap for speed
    for p in sample:
        try:
            arr = np.loadtxt(p, comments="#")
        except Exception:
            continue
        if arr.ndim == 1:
            arr = arr[None]
        sizes.append(len(arr))
        if len(arr) >= 2:
            coords = arr[:, 2:5]
            bbox_ext_um.append((coords.max(0) - coords.min(0)) / 1000.0)  # nm → µm
    sizes = np.array(sizes)
    bbox_ext = np.array(bbox_ext_um)
    print(f"    sampled {len(sample):,} of {len(swcs):,} SWCs in {time.time()-t0:.1f}s")
    print(f"    vertices/SWC: median={int(np.median(sizes))} "
          f"min={int(sizes.min())} max={int(sizes.max())}")
    print(f"    median bbox extent (µm): "
          f"{np.median(bbox_ext, axis=0).round(1).tolist()}")

    # Soma coverage in coordinates.csv
    with open(cfg.COORDINATES_CSV) as f:
        r = csv.DictReader(f)
        coord_ids = {row[r.fieldnames[0]] for row in r}
    swc_ids = {p.stem for p in swcs}
    overlap = swc_ids & coord_ids
    print(f"\n  SWC ↔ coordinates alignment: "
          f"{len(overlap):,}/{len(swc_ids):,} SWCs have soma coords"
          f" ({100*len(overlap)/max(1,len(swc_ids)):.1f}%)")

    # Connectivity coverage and synapse-count distribution
    with open(cfg.CONNECTIONS_CSV) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames
        # neuPrint conventions: bodyId_pre / bodyId_post / weight
        pre_col = next((c for c in ["bodyId_pre", "pre_root_id", "pre", "pre_id"]
                        if c in cols), None)
        post_col = next((c for c in ["bodyId_post", "post_root_id", "post", "post_id"]
                         if c in cols), None)
        syn_col = next((c for c in ["weight", "syn_count", "synapse_count"]
                        if c in cols), None)
        if not (pre_col and post_col):
            print(f"  WARNING: could not detect pre/post columns in {cols}")
            return True
        print(f"  columns: pre={pre_col} post={post_col} syn={syn_col}")

        n_total = 0
        syn_hist = Counter()
        n_both = 0
        for row in r:
            n_total += 1
            if row[pre_col] in swc_ids and row[post_col] in swc_ids:
                n_both += 1
            if syn_col:
                bucket = int(row[syn_col]) if row[syn_col] else 0
                if bucket >= 100:
                    syn_hist["100+"] += 1
                elif bucket >= 10:
                    syn_hist["10-99"] += 1
                elif bucket >= 5:
                    syn_hist["5-9"] += 1
                elif bucket >= 2:
                    syn_hist["2-4"] += 1
                else:
                    syn_hist["1"] += 1

    print(f"  edges with both endpoints in SWC set: "
          f"{n_both:,}/{n_total:,} ({100*n_both/n_total:.1f}%)")
    if syn_col:
        print(f"  syn-count distribution:")
        for k in ["1", "2-4", "5-9", "10-99", "100+"]:
            print(f"    {k:>6s}: {syn_hist[k]:>10,}")

    if 100 * n_both / n_total < 50:
        print("  ERROR: <50% connectivity coverage — eval would be unreliable")
        return False

    print("\n  sanity: OK")
    return True


# ---------------------------------------------------------------------------
# Step 3: Zero-shot transfer evaluation
# ---------------------------------------------------------------------------
def run_zero_shot(cfg, output_dir: str) -> bool:
    print("\n" + "=" * 60)
    print("Step 3: Zero-shot transfer evaluation")
    print("=" * 60)

    # Delegate to eval/malecns/evaluate.py's main() via subprocess so its
    # argparse stays the canonical CLI surface. (Subprocess avoids leaking
    # imported state from earlier steps.)
    import subprocess
    args = [
        sys.executable, "-u", "-m", "eval.malecns.evaluate",
        "--checkpoint", cfg.CHECKPOINT,
        "--data-dir", cfg.DATA_DIR,
        "--output-dir", output_dir,
        "--n-pos", str(cfg.EVAL_N_POS),
        "--n-neg", str(cfg.EVAL_N_NEG),
        "--hard-neg-frac", str(cfg.HARD_NEGATIVE_FRAC),
        "--eval-mode", cfg.EVAL_MODE,
        "--syn-threshold", str(cfg.MIN_SYNAPSES),
    ]
    print(f"  subprocess: {' '.join(args)}")
    rc = subprocess.call(args)
    if rc != 0:
        print(f"  zero-shot eval exited with rc={rc}")
        return False
    print(f"  zero-shot eval ok; metrics in {output_dir}/zero_shot_metrics.json")
    return True


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/malecns_config.py")
    args = p.parse_args()

    cfg = load_config(args.config)
    _apply_env_overrides(cfg)
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    output_dir = cfg.OUTPUT_DIR_TEMPLATE.format(job_id=job_id)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Male CNS pipeline | config: {args.config}")
    print(f"Output dir: {output_dir}")
    print(f"Toggles: verify={cfg.ENABLE_VERIFY} sanity={cfg.ENABLE_SANITY} "
          f"zero_shot={cfg.ENABLE_ZERO_SHOT}\n")

    failures = []
    if cfg.ENABLE_VERIFY and not run_verify(cfg):
        failures.append("verify")
    if cfg.ENABLE_SANITY and not run_sanity(cfg):
        failures.append("sanity")
    if cfg.ENABLE_ZERO_SHOT and not run_zero_shot(cfg, output_dir):
        failures.append("zero_shot")

    print("\n" + "=" * 60)
    if failures:
        print(f"PIPELINE FAILED: {failures}")
        sys.exit(1)
    print("PIPELINE OK")
    print("=" * 60)


if __name__ == "__main__":
    main()
