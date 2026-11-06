#!/usr/bin/env python3
"""Download a neuPrint dataset and transform it into our flywire-style layout.

The output directory mirrors `flywire_data/`:

    <output-dir>/
      sk_lod1/<body_id>.swc          per-neuron skeleton (SWC text)
      connections.csv                pre_root_id, post_root_id, neuropil, syn_count, nt_type
      coordinates.csv                root_id, position, supervoxel_id
      classification.csv             root_id, cell_type, instance, side, status (best-effort)

That layout is what `connectoformer/data.py` consumes, so a transferred
encoder evaluation just points at this directory.

Authentication: set NEUPRINT_APPLICATION_CREDENTIALS env var to your token.
Sign up at https://neuprint.janelia.org → "auth token" → copy.

Usage:
    export NEUPRINT_APPLICATION_CREDENTIALS="eyJ..."
    python scripts/fetch_neuprint_dataset.py \\
        --dataset male-cns:v0.9 \\
        --output-dir data/malecns_data

Smoke test (10 neurons only):
    python scripts/fetch_neuprint_dataset.py --dataset male-cns:v0.9 \\
        --output-dir /tmp/malecns_smoke --max-neurons 10

Re-run resumes safely; --skip-existing skips SWCs already on disk.
"""

import argparse
import os
import sys
import time
from pathlib import Path


def _check_imports():
    """Friendly error if dependencies are missing."""
    missing = []
    try:
        import neuprint  # noqa: F401
    except ImportError:
        missing.append("neuprint-python")
    try:
        import pandas  # noqa: F401
    except ImportError:
        missing.append("pandas")
    try:
        import tqdm  # noqa: F401
    except ImportError:
        missing.append("tqdm")
    if missing:
        print(
            "ERROR: missing dependencies. Install them into the active "
            "Python environment:\n"
            f"  pip install {' '.join(missing)}"
        )
        sys.exit(1)


def _coerce_position(soma_loc):
    """Convert various neuPrint soma-location encodings to a stable string.

    neuPrint serializes soma positions as either {'coordinates': [x, y, z]}
    dicts or as plain [x, y, z] lists depending on dataset version. We
    normalize to the same '[x y z]' string format flywire's coordinates.csv
    uses, so downstream parsers can be shared.
    """
    if soma_loc is None:
        return None
    if isinstance(soma_loc, dict):
        coords = soma_loc.get("coordinates", soma_loc.get("coord"))
        if coords is None:
            return None
        return f"[{int(coords[0])} {int(coords[1])} {int(coords[2])}]"
    if isinstance(soma_loc, (list, tuple)) and len(soma_loc) == 3:
        return f"[{int(soma_loc[0])} {int(soma_loc[1])} {int(soma_loc[2])}]"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", required=True,
                   help="neuPrint dataset string, e.g. 'male-cns:v0.9' or "
                        "'hemibrain:v1.2.1'.")
    p.add_argument("--output-dir", required=True,
                   help="Output directory; created if missing.")
    p.add_argument("--server", default="https://neuprint.janelia.org",
                   help="neuPrint server URL.")
    p.add_argument("--syn-threshold", type=int, default=5,
                   help="Drop pair-wise edges below this synapse count "
                        "(matches the FlyWire convention used in the paper).")
    p.add_argument("--max-neurons", type=int, default=None,
                   help="Cap number of neurons fetched (for smoke testing). "
                        "Connections are still computed only over the kept set.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip SWCs already written. Use to resume an "
                        "interrupted download.")
    p.add_argument("--status-filter", default="Traced",
                   help="neuPrint neuron status filter; default 'Traced'. "
                        "Use empty string to disable.")
    p.add_argument("--fetch-synapses", action="store_true",
                   help="Run Step 6: fetch per-synapse positions via "
                        "fetch_synapse_connections. Heavy --- 50M+ rows, "
                        "another 8-24h on top of the connectivity fetch. "
                        "Writes incrementally to synapse_positions.csv. "
                        "Skipped by default; rerun with this flag once the "
                        "lighter steps have populated the cache.")
    p.add_argument("--synapse-batch", type=int, default=200,
                   help="Bodies per fetch_synapse_connections call. Smaller "
                        "= more HTTP roundtrips but smaller per-call payload "
                        "(safer against timeouts). Default 200.")
    args = p.parse_args()

    _check_imports()

    token = os.environ.get("NEUPRINT_APPLICATION_CREDENTIALS")
    if not token:
        print("ERROR: set NEUPRINT_APPLICATION_CREDENTIALS env var first.")
        sys.exit(1)

    import pandas as pd
    from tqdm import tqdm
    from neuprint import (
        Client,
        NeuronCriteria as NC,
        fetch_neurons,
        fetch_skeleton,
        fetch_adjacencies,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    swc_dir = out / "sk_lod1"
    swc_dir.mkdir(parents=True, exist_ok=True)

    print(f"connecting to {args.server} dataset={args.dataset!r}")
    client = Client(args.server, dataset=args.dataset, token=token)
    print(f"  server version: {client.fetch_version()}")
    print(f"  dataset:        {client.dataset}")

    # 1. Fetch neuron metadata.
    crit = NC(status=args.status_filter) if args.status_filter else NC()
    print(f"\n[1/4] fetching neuron metadata (status filter: "
          f"{args.status_filter or 'none'}) ...")
    t0 = time.time()
    neurons_df, _ = fetch_neurons(crit, client=client)
    print(f"  fetched {len(neurons_df):,} neurons in {time.time()-t0:.1f}s")
    if args.max_neurons is not None:
        neurons_df = neurons_df.iloc[: args.max_neurons].copy()
        print(f"  capped to {len(neurons_df):,} (--max-neurons)")
    body_ids = neurons_df["bodyId"].astype(int).tolist()

    # 2. Connections (one batched query, then aggregate roi-level rows).
    # The HTTP fetch is the slow part (~2h for ~165K neurons in MaleCNS),
    # and the post-processing groupby+merge has been observed to OOM at
    # 32 GB. We snapshot the raw conn_df to disk after the fetch so a
    # rerun (after bumping --mem, fixing a bug, etc.) can skip the slow
    # HTTP step entirely.
    print(f"\n[2/4] fetching connectivity (sources=targets, {len(body_ids):,} "
          f"neurons) ...")
    raw_pkl = out / "_raw_conn_df.pkl"
    if raw_pkl.exists():
        print(f"  loading cached raw conn_df from {raw_pkl}")
        t0 = time.time()
        conn_df = pd.read_pickle(raw_pkl)
        print(f"  loaded {len(conn_df):,} rows in {time.time()-t0:.1f}s")
    else:
        t0 = time.time()
        _, conn_df = fetch_adjacencies(sources=body_ids, targets=body_ids,
                                         client=client)
        print(f"  fetched {len(conn_df):,} (pre, post, roi) edge rows in "
              f"{time.time()-t0:.1f}s")
        t0 = time.time()
        conn_df.to_pickle(raw_pkl)
        print(f"  cached raw conn_df to {raw_pkl} "
              f"({time.time()-t0:.1f}s); future reruns skip the HTTP fetch")

    # Aggregate per-roi rows into per-pair totals, keeping the ROI with the
    # most synapses as the canonical neuropil. This matches FlyWire's
    # connections_princeton.csv schema (one row per directed pair).
    conn_df = conn_df.rename(columns={
        "bodyId_pre": "pre_root_id",
        "bodyId_post": "post_root_id",
        "roi": "neuropil",
        "weight": "syn_count",
    })
    canonical = (conn_df.sort_values("syn_count", ascending=False)
                        .groupby(["pre_root_id", "post_root_id"], as_index=False)
                        .first()[["pre_root_id", "post_root_id", "neuropil"]])
    totals = (conn_df.groupby(["pre_root_id", "post_root_id"], as_index=False)
                     ["syn_count"].sum())
    # Free conn_df before the merge so its memory can be reclaimed.
    del conn_df
    flat = canonical.merge(totals, on=["pre_root_id", "post_root_id"])
    del canonical, totals
    flat["nt_type"] = ""  # not provided per-edge by neuPrint; left blank
    before = len(flat)
    flat = flat[flat["syn_count"] >= args.syn_threshold]
    print(f"  flattened to {before:,} directed pairs; "
          f"{len(flat):,} survive >= {args.syn_threshold} syn threshold")
    flat.to_csv(out / "connections.csv", index=False)
    print(f"  wrote {out/'connections.csv'}")

    # 3. coordinates.csv from neuron metadata (soma location).
    print(f"\n[3/4] writing coordinates.csv ...")
    coords = pd.DataFrame({"root_id": neurons_df["bodyId"].astype(int)})
    coords["position"] = neurons_df.get("somaLocation").apply(_coerce_position)
    coords["supervoxel_id"] = ""  # not applicable to neuPrint datasets
    coords.to_csv(out / "coordinates.csv", index=False)
    print(f"  wrote {out/'coordinates.csv'} "
          f"({coords['position'].notna().sum():,} with soma location)")

    # 4. classification.csv (best-effort: cell_type, instance, side, status).
    print(f"\n[4/4] writing classification.csv ...")
    cls_cols = {"bodyId": "root_id"}
    for src, dst in (("type", "cell_type"), ("instance", "instance"),
                     ("class", "super_class"), ("side", "side"),
                     ("status", "status"), ("hemilineage", "hemilineage")):
        if src in neurons_df.columns:
            cls_cols[src] = dst
    classification = neurons_df[list(cls_cols.keys())].rename(columns=cls_cols)
    classification.to_csv(out / "classification.csv", index=False)
    print(f"  wrote {out/'classification.csv'} "
          f"(columns: {list(classification.columns)})")

    # 5. Skeletons (the slow part). Resumable via --skip-existing.
    print(f"\n[5/5] fetching {len(body_ids):,} SWC skeletons ...")
    fetched, skipped, failed = 0, 0, 0
    with tqdm(body_ids, desc="SWC", unit="neuron") as pbar:
        for body_id in pbar:
            out_path = swc_dir / f"{body_id}.swc"
            if args.skip_existing and out_path.exists() and out_path.stat().st_size > 0:
                skipped += 1
                pbar.set_postfix(fetched=fetched, skipped=skipped,
                                  failed=failed)
                continue
            try:
                swc_text = fetch_skeleton(body_id, format="swc",
                                           client=client)
                out_path.write_text(swc_text)
                fetched += 1
            except Exception as e:
                failed += 1
                pbar.write(f"  body {body_id}: {type(e).__name__}: {e}")
            pbar.set_postfix(fetched=fetched, skipped=skipped, failed=failed)

    print(f"\nDone. fetched={fetched:,} skipped={skipped:,} failed={failed:,}")

    # 6. Per-synapse positions (heavy, optional). One row per individual
    # synapse with pre- and post-side coordinates, mirroring FlyWire's
    # fafb_v783_princeton_synapse_table.csv. Required for the synapse-
    # localization head; not needed for connectivity prediction alone.
    syn_csv = out / "synapse_positions.csv"
    if args.fetch_synapses:
        print(f"\n[6/6] fetching per-synapse positions ...")
        from neuprint import fetch_synapse_connections, NeuronCriteria as NC
        already = 0
        if syn_csv.exists() and syn_csv.stat().st_size > 0:
            # Count rows already written so we know where to resume.
            with open(syn_csv) as f:
                already = sum(1 for _ in f) - 1
            print(f"  found existing {syn_csv} with {already:,} rows; "
                  f"appending more")

        # Resume by skipping bodyIds whose synapses are already in the file.
        # Cheap pass: read just the bodyId_pre column.
        done_pre = set()
        if already > 0:
            for chunk in pd.read_csv(syn_csv, usecols=["bodyId_pre"],
                                       chunksize=500_000):
                done_pre.update(chunk["bodyId_pre"].astype(int).tolist())
            print(f"  {len(done_pre):,} pre-bodyIds already covered "
                  f"(skipping their batches)")

        BATCH = max(1, int(args.synapse_batch))
        targets = body_ids   # all-to-all within the kept neuron set
        write_header = not (syn_csv.exists() and syn_csv.stat().st_size > 0)
        total_rows = already
        t0 = time.time()
        n_batches = (len(body_ids) + BATCH - 1) // BATCH
        for i in range(0, len(body_ids), BATCH):
            batch = body_ids[i:i + BATCH]
            # Skip a batch only if every bodyId in it is already covered.
            if done_pre and all(b in done_pre for b in batch):
                continue
            try:
                df = fetch_synapse_connections(
                    source_criteria=NC(bodyId=batch),
                    target_criteria=NC(bodyId=targets),
                    client=client)
            except Exception as e:
                print(f"  batch {i//BATCH+1}/{n_batches}: "
                      f"{type(e).__name__}: {e} — retry once")
                try:
                    df = fetch_synapse_connections(
                        source_criteria=NC(bodyId=batch),
                        target_criteria=NC(bodyId=targets),
                        client=client)
                except Exception as e2:
                    print(f"    failed twice; skipping batch: {e2}")
                    continue
            if df is None or len(df) == 0:
                continue
            df.to_csv(syn_csv, index=False, mode="a", header=write_header)
            write_header = False
            total_rows += len(df)
            elapsed = time.time() - t0
            done = (i // BATCH) + 1
            print(f"  batch {done}/{n_batches}  "
                  f"+{len(df):,} rows  total={total_rows:,}  "
                  f"elapsed={elapsed/60:.1f}min")
        print(f"  wrote {total_rows:,} synapse rows -> {syn_csv}")
    else:
        if syn_csv.exists():
            print(f"\n[6/6] synapse_positions.csv exists "
                  f"({syn_csv.stat().st_size/1e6:.1f} MB); pass --fetch-"
                  f"synapses to refetch.")
        else:
            print(f"\n[6/6] skipped (--fetch-synapses not set). "
                  f"Synapse-localization eval requires this file.")

    print(f"\nOutput:   {out.resolve()}")
    print(f"  swc:           {swc_dir.resolve()}")
    print(f"  connections:   {(out/'connections.csv').resolve()}")
    print(f"  coordinates:   {(out/'coordinates.csv').resolve()}")
    print(f"  classification:{(out/'classification.csv').resolve()}")
    if args.fetch_synapses or syn_csv.exists():
        print(f"  synapses:      {syn_csv.resolve()}")


if __name__ == "__main__":
    main()
