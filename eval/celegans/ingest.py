#!/usr/bin/env python3
"""Download and process C. elegans EM data from Witvliet et al. 2021.

Pipeline steps (each is cached and resumable):
  1. Download neuron segmentation volume from BossDB
  2. Download synapse annotation volume from BossDB
  3. Skeletonize neurons → SWC files
  4. Extract synapse locations with pre/post neuron IDs
  5. Build coordinates (soma positions from SWC roots)
  6. Build connectivity table from synapse data

Requirements:
  pip install intern cloud-volume kimimaro

Usage:
  python eval/celegans/ingest.py --output-dir data/celegans_em
  python eval/celegans/ingest.py --output-dir data/celegans_em --step 4
  python eval/celegans/ingest.py --output-dir data/celegans_em_highres \
      --ingest-mode hybrid --step 1
  python eval/celegans/ingest.py --output-dir data/celegans_em_highres \
      --ingest-mode hybrid --step 3
"""

import argparse
import csv
import glob
import os
import time
from collections import defaultdict
from typing import Optional

import numpy as np


# --- BossDB dataset info ---
BOSSDB_COLLECTION = "witvliet2020"
BOSSDB_SEG_CHANNEL = "segmentation"
BOSSDB_SYN_CHANNEL = "synapses"

# Volume dimensions (from BossDB coordinate frame for Dataset_8).
VOL_X = 9984
VOL_Y = 5504
VOL_Z = 700
# Voxel resolution in nanometers.
RES_XY = 8.0
RES_Z = 30.0


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _open_volume(collection: str, experiment: str, channel: str,
                 backend_preference: str = "auto"):
    """Open a BossDB volume via CloudVolume (S3) or intern (HTTP API)."""
    cv_uri = (f"precomputed://s3://bossdb-open-data/"
              f"{collection}/{experiment}/{channel}")
    if backend_preference not in {"auto", "cloudvolume", "intern"}:
        raise ValueError(f"Unknown backend_preference={backend_preference}")

    if backend_preference in {"auto", "cloudvolume"}:
        try:
            from cloudvolume import CloudVolume
            vol = CloudVolume(cv_uri, use_https=True, progress=False,
                              fill_missing=True)
            print(f"  CloudVolume: {cv_uri}")
            print(f"  Shape: {vol.shape}, dtype={vol.dtype}, res={vol.resolution}")
            return vol, "cloudvolume"
        except ImportError:
            if backend_preference == "cloudvolume":
                raise
        except Exception as e:
            if backend_preference == "cloudvolume":
                raise
            print(f"  CloudVolume failed ({e}), trying intern")

    from intern import array
    cfg_dir = os.path.expanduser("~/.intern")
    cfg_path = os.path.join(cfg_dir, "intern.cfg")
    if not os.path.exists(cfg_path):
        os.makedirs(cfg_dir, exist_ok=True)
        token = os.environ.get("BOSSDB_TOKEN", "public")
        with open(cfg_path, "w") as f:
            f.write(f"[Default]\nprotocol = https\nhost = api.bossdb.io\ntoken = {token}\n")
    uri = f"bossdb://{collection}/{experiment}/{channel}"
    print(f"  intern: {uri}")
    return array(uri), "intern"


def _download_chunk(vol, backend: str, z_start: int, z_end: int) -> np.ndarray:
    """Download a Z-chunk, handling backend axis ordering."""
    if backend == "cloudvolume":
        chunk = vol[0:VOL_X, 0:VOL_Y, z_start:z_end]
        chunk = np.array(chunk).squeeze(-1).transpose(2, 1, 0)  # XYZC → ZYX
    else:
        chunk = vol[z_start:z_end, 0:VOL_Y, 0:VOL_X]
    return chunk


def download_channel(output_dir: str, experiment: str, channel: str,
                     chunk_z: int = 10, max_retries: int = 5,
                     backend_preference: str = "auto") -> str:
    """Download a BossDB channel in resumable Z-chunks.

    Returns path to the chunk directory. Skips already-downloaded chunks.
    """
    chunk_dir = os.path.join(output_dir, f"chunks_{channel}")
    done_marker = os.path.join(chunk_dir, "_download_complete")

    if os.path.exists(done_marker):
        n_chunks = len([f for f in os.listdir(chunk_dir) if f.endswith(".npy")])
        print(f"  {channel}: already downloaded ({n_chunks} chunks)")
        return chunk_dir

    os.makedirs(chunk_dir, exist_ok=True)
    vol, backend = _open_volume(
        BOSSDB_COLLECTION,
        experiment,
        channel,
        backend_preference=backend_preference,
    )

    for z_start in range(0, VOL_Z, chunk_z):
        z_end = min(z_start + chunk_z, VOL_Z)
        chunk_path = os.path.join(chunk_dir, f"z{z_start:04d}-{z_end:04d}.npy")

        if os.path.exists(chunk_path):
            continue

        t0 = time.time()
        for attempt in range(max_retries):
            try:
                chunk = _download_chunk(vol, backend, z_start, z_end)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 30 * (attempt + 1)
                    print(f"    Z {z_start}-{z_end} retry {attempt+1}: {e} (wait {wait}s)")
                    time.sleep(wait)
                else:
                    raise
        np.save(chunk_path, chunk)
        print(f"    Z {z_start:>4d}-{z_end:>4d}: {chunk.shape} ({time.time()-t0:.1f}s)")

    # Mark complete so we skip on re-run.
    with open(done_marker, "w") as f:
        f.write(f"completed {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"  {channel}: download complete → {chunk_dir}")
    return chunk_dir


def load_volume(chunk_dir: str, prefix: str = "z",
                in_ram: bool = False) -> np.ndarray:
    """Load Z-chunks into a single volume.

    Default mode (``in_ram=False``): assemble chunks into a disk-backed memmap.
    Peak host RAM stays close to one chunk plus OS page cache, but kimimaro
    reads from disk on every access — this contends with other users on shared
    networked filesystems like /scratch and can stall progress for hours.

    ``in_ram=True``: after assembling the memmap (or reusing an existing one),
    read it fully into a contiguous numpy array. Subsequent kimimaro reads hit
    main memory at ~10GB/s instead of paging from disk; eliminates /scratch
    contention as a bottleneck. Cost: ~2x volume size in RAM transiently
    during the read; afterwards just the volume itself. Recommended when
    a noisy filesystem is causing stalls and the node has the headroom.
    """
    chunks = sorted(glob.glob(os.path.join(chunk_dir, f"{prefix}*.npy")))
    if not chunks:
        raise FileNotFoundError(f"No chunks in {chunk_dir}")

    sample = np.load(chunks[0], mmap_mode="r")
    total_z = 0
    for path in chunks:
        arr = np.load(path, mmap_mode="r")
        total_z += int(arr.shape[0])

    vol_shape = (total_z,) + tuple(sample.shape[1:])
    dtype = sample.dtype
    mmap_path = os.path.join(chunk_dir, f"_{prefix}_assembled_volume.dat")
    meta_path = os.path.join(chunk_dir, f"_{prefix}_assembled_volume.meta")

    expected_meta = f"{dtype.str}|{','.join(map(str, vol_shape))}\n"
    rebuild = True
    if os.path.exists(mmap_path) and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                rebuild = f.read() != expected_meta
        except OSError:
            rebuild = True

    if rebuild:
        print(f"  Assembling memmap volume → {mmap_path}")
        vol = np.memmap(mmap_path, dtype=dtype, mode="w+", shape=vol_shape)
        z0 = 0
        for path in chunks:
            arr = np.load(path, mmap_mode="r")
            z1 = z0 + int(arr.shape[0])
            vol[z0:z1] = arr
            z0 = z1
        vol.flush()
        with open(meta_path, "w") as f:
            f.write(expected_meta)
    else:
        print(f"  Reusing assembled memmap → {mmap_path}")

    vol = np.memmap(mmap_path, dtype=dtype, mode="r", shape=vol_shape)
    n_gib = (np.prod(vol_shape, dtype=np.int64) * np.dtype(dtype).itemsize) / (1024 ** 3)
    print(f"  Loaded volume: {vol.shape}, dtype={vol.dtype}, size={n_gib:.1f} GiB")

    if in_ram:
        import time as _time
        print(f"  Materializing volume in RAM (~{n_gib:.0f} GiB sequential read)...")
        _t0 = _time.time()
        vol_ram = np.array(vol)  # forces full read; allocates contiguous numpy array
        print(f"  Volume resident in RAM ({_time.time() - _t0:.0f}s).")
        del vol  # release the memmap
        return vol_ram
    return vol


# ---------------------------------------------------------------------------
# Optional: block-wise majority-vote downsample of the segmentation volume.
# Reduces STEP=3 memory and walltime by factor^3, at the cost of slightly
# coarser SWC skeletons. For C. elegans connectivity prediction (where
# neurites are 200-500 nm vs original 8 nm voxels), 4x downsampling is
# more than enough resolution and shrinks the volume from 286 GiB to
# 4.5 GiB — STEP=3 then runs comfortably on a normal CPU node.
# ---------------------------------------------------------------------------

def downsample_segmentation_chunked(seg_vol: np.ndarray, factor: int,
                                     output_path: str,
                                     chunk_z_factor: int = 1) -> np.ndarray:
    """Block-wise majority-vote downsample of a segmentation volume.

    Each (factor x factor x factor) block becomes a single voxel containing
    the most-common label in that block. Implemented via tinybrain's
    downsample_segmentation, which is the canonical correct way to
    downsample categorical (segmentation) data — averaging would make
    no sense for label values.

    Memory-bounded: processes the volume in z-slabs of ``factor *
    chunk_z_factor`` input slices each, so peak RAM usage stays close
    to one slab (a few GB) regardless of total volume size.

    Args:
        seg_vol: input (Z, Y, X) memmap or array, dtype uint64/uint32.
        factor: downsample factor in each axis (2, 4, 8). Must be >= 2.
        output_path: where to write the downsampled .dat memmap.
        chunk_z_factor: process ``factor * chunk_z_factor`` input z-slices
            per chunk. Higher = faster (less I/O overhead) but more RAM.

    Returns:
        np.memmap of the downsampled volume in read-only mode.
    """
    if factor <= 1:
        return seg_vol

    Z_in, Y_in, X_in = seg_vol.shape
    Z_out = Z_in // factor
    Y_out = Y_in // factor
    X_out = X_in // factor
    out_shape = (Z_out, Y_out, X_out)
    dtype = seg_vol.dtype
    n_gib_in = np.prod(seg_vol.shape, dtype=np.int64) * np.dtype(dtype).itemsize / (1024 ** 3)
    n_gib_out = np.prod(out_shape, dtype=np.int64) * np.dtype(dtype).itemsize / (1024 ** 3)
    print(f"  Downsampling segmentation by {factor}x: "
          f"{seg_vol.shape} ({n_gib_in:.1f} GiB) → "
          f"{out_shape} ({n_gib_out:.2f} GiB)")

    meta_path = output_path + ".meta"
    expected_meta = f"{dtype.str}|{','.join(map(str, out_shape))}|factor={factor}\n"
    if os.path.exists(output_path) and os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                if f.read() == expected_meta:
                    print(f"  Reusing existing downsampled memmap → {output_path}")
                    return np.memmap(output_path, dtype=dtype, mode="r", shape=out_shape)
        except OSError:
            pass

    try:
        import tinybrain
    except ImportError as e:
        raise ImportError(
            "tinybrain is required for segmentation downsampling. "
            "It ships with cloud-volume; install via "
            "`pip install cloud-volume tinybrain`."
        ) from e

    out = np.memmap(output_path, dtype=dtype, mode="w+", shape=out_shape)

    chunk_z_in = max(factor, factor * chunk_z_factor)  # input z-slices per chunk
    n_chunks = (Z_in + chunk_z_in - 1) // chunk_z_in
    print(f"    Processing in {n_chunks} z-chunks of {chunk_z_in} input slices each "
          f"(~{chunk_z_in * Y_in * X_in * np.dtype(dtype).itemsize / (1024**3):.1f} GiB peak per chunk)")

    import gc
    import resource
    t0 = time.time()
    for ci, z_in_start in enumerate(range(0, Z_in, chunk_z_in)):
        # Round end to a multiple of factor so output indexing tiles cleanly.
        z_in_end = min(z_in_start + chunk_z_in, Z_in)
        z_in_end = (z_in_end // factor) * factor  # truncate to factor-multiple
        if z_in_end <= z_in_start:
            continue
        z_out_start = z_in_start // factor
        z_out_end = z_in_end // factor

        # Materialize the chunk into RAM (memmap → contiguous array).
        # Use np.asarray then copy explicitly so we control allocation
        # — np.array(memmap_slice) sometimes keeps a ref to the underlying
        # mapped pages.
        slab = np.array(seg_vol[z_in_start:z_in_end], copy=True)

        # tinybrain expects the segmentation as a 3D array; downsample_segmentation
        # returns a list of mip levels (one entry for one downsample step).
        ds = tinybrain.downsample_segmentation(
            slab, factor=(factor, factor, factor)
        )[0]
        # ds shape: (chunk_z_in // factor, Y_out, X_out)

        # Trim to handle XY tiles where input shape isn't a clean multiple
        # of factor (cropped to floor division).
        ds = ds[:z_out_end - z_out_start, :Y_out, :X_out]
        out[z_out_start:z_out_end] = ds

        # Free the slab + intermediate buffers explicitly. Without this the
        # cgroup memory accounting (which counts file cache from the
        # 286 GiB source memmap) can climb across chunks and OOM.
        del slab
        del ds
        gc.collect()

        elapsed = time.time() - t0
        eta = elapsed / max(ci + 1, 1) * (n_chunks - ci - 1)
        # Print resident-set size every chunk so OOMs are diagnosable.
        rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
        if (ci + 1) % max(1, n_chunks // 16) == 0 or ci == n_chunks - 1:
            print(f"    chunk {ci+1:>3}/{n_chunks}  z[{z_in_start:>4}:{z_in_end:<4}] → "
                  f"z[{z_out_start:>4}:{z_out_end:<4}]  "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s  "
                  f"max_rss={rss_gb:.1f}GiB")

    out.flush()
    with open(meta_path, "w") as f:
        f.write(expected_meta)
    print(f"  Downsample complete: {output_path}")

    del out
    return np.memmap(output_path, dtype=dtype, mode="r", shape=out_shape)


# ---------------------------------------------------------------------------
# Step 3: Skeletonize
# ---------------------------------------------------------------------------

def skeletonize_neurons(seg_vol: np.ndarray, output_dir: str,
                        n_workers: int = 8,
                        batch_size: int = 100,
                        max_labels_this_run: int = 0,
                        em_downsample: int = 1,
                        vast_dir: Optional[str] = None,
                        dataset: Optional[int] = None) -> str:
    """Skeletonize each neuron label and save as SWC, batch-by-batch.

    Each batch passes a subset of label IDs to kimimaro via ``object_ids``
    and writes the resulting SWCs to disk before starting the next batch.
    This gives true mid-job resumability: if walltime kills the job
    after batch K, the SWCs from batches 1..K survive and the next run
    picks up from batch K+1 (already-saved labels are skipped at startup).

    Args:
        seg_vol: (Z, Y, X) segmentation volume (memmap or in-memory).
            If em_downsample > 1, this should already be the downsampled
            volume — the anisotropy passed to kimimaro is scaled
            accordingly so SWC vertices land in correct physical-nm coords.
        output_dir: parent dir; SWCs land in ``<output_dir>/swc/``.
        n_workers: kimimaro parallel workers per batch.
        batch_size: labels per kimimaro call. Trade-off: larger = better
            kimimaro internal parallelism, smaller = finer-grained
            checkpointing if walltime hits.
        max_labels_this_run: if >0, cap the number of NEW labels processed
            in this invocation (not counting already-done ones). Useful
            for time-limited HPC allocations where you want to reliably
            finish whatever you start.
        em_downsample: factor by which seg_vol was downsampled before
            being passed in. Anisotropy is scaled by this factor so
            kimimaro emits skeletons in original-resolution physical
            coords (caller does no rescaling).
    """
    import kimimaro

    swc_dir = os.path.join(output_dir, "swc")
    os.makedirs(swc_dir, exist_ok=True)
    done_marker = os.path.join(swc_dir, "_skeletonize_complete")
    if os.path.exists(done_marker):
        n = len(glob.glob(os.path.join(swc_dir, "*.swc")))
        print(f"  Skeletonization: already done ({n} SWC files)")
        return swc_dir

    # Discover all unique labels. Cache to avoid the multi-minute
    # np.unique pass on subsequent restarts.
    labels_cache = os.path.join(swc_dir, "_label_index.npy")
    if os.path.exists(labels_cache):
        unique_labels = np.load(labels_cache)
        print(f"  Loaded label index from {labels_cache} "
              f"({len(unique_labels):,} labels)")
    else:
        print("  Discovering all unique labels in volume "
              "(one-time cost, ~5-10 min)...")
        t0 = time.time()
        unique_labels = np.unique(seg_vol)
        unique_labels = unique_labels[unique_labels > 0]  # drop background
        np.save(labels_cache, unique_labels)
        print(f"    Found {len(unique_labels):,} labels "
              f"in {time.time()-t0:.1f}s")

    # Filter out labels that already have an SWC on disk. Two filename
    # conventions to recognize:
    #   - `<seg_id>.swc` (raw kimimaro output before relabel)
    #   - `<neuron_name>.swc` (after relabel_highres_swcs_from_vast).
    # Without the second case, a partial run that triggers relabel will
    # cause the next run to re-skeletonize all 200+ already-done labels
    # (because they no longer have integer filenames).
    done_labels = set()
    name_to_seg = {}
    if vast_dir is not None and dataset is not None:
        try:
            _, seg_to_name = _load_segmentation_key(vast_dir, dataset)
            name_to_seg = {v: k for k, v in seg_to_name.items()}
        except Exception as exc:
            print(f"  WARNING: could not load VAST mapping for resume "
                  f"detection ({exc}); only int-named SWCs will be "
                  f"recognized as done.")
            name_to_seg = {}

    for swc_file in glob.glob(os.path.join(swc_dir, "*.swc")):
        stem = os.path.splitext(os.path.basename(swc_file))[0]
        try:
            done_labels.add(int(stem))
            continue
        except ValueError:
            pass
        seg_id = name_to_seg.get(stem)
        if seg_id is not None:
            done_labels.add(int(seg_id))

    # Labels that have failed kimimaro repeatedly (e.g. tiny fragments,
    # disconnected components with no traceable surface skeleton). These
    # are persisted across runs so they don't keep getting retried — once
    # a label has failed, subsequent runs treat it as permanently failed
    # and STEP=3 is allowed to mark itself complete with these excluded.
    failed_cache = os.path.join(swc_dir, "_failed_labels.npy")
    if os.path.exists(failed_cache):
        failed_labels = set(int(x) for x in np.load(failed_cache))
    else:
        failed_labels = set()

    remaining = [int(l) for l in unique_labels
                 if int(l) not in done_labels and int(l) not in failed_labels]
    print(f"  {len(done_labels):,} labels already done; "
          f"{len(remaining):,} remaining "
          f"(plus {len(failed_labels):,} previously-failed, excluded).")

    if not remaining:
        with open(done_marker, "w") as f:
            f.write(f"{len(done_labels)} neurons "
                    f"({len(failed_labels)} permanently failed)\n")
        if failed_labels:
            print(f"  All processable labels skeletonized → marked complete "
                  f"({len(failed_labels)} labels failed kimimaro permanently).")
        else:
            print(f"  All labels already skeletonized → marked complete.")
        return swc_dir

    # Cap this run if requested.
    if max_labels_this_run > 0:
        if max_labels_this_run < len(remaining):
            print(f"    Limiting this run to {max_labels_this_run:,} labels "
                  f"(of {len(remaining):,} remaining).")
        remaining = remaining[:max_labels_this_run]

    anisotropy = np.array(
        [RES_XY * em_downsample,
         RES_XY * em_downsample,
         RES_Z * em_downsample],
        dtype=np.float32,
    )
    print(f"  Skeletonizing with anisotropy {anisotropy} in batches "
          f"of {batch_size}, n_workers={n_workers} ...")
    teasar_params = {
        "scale": 4,
        "const": 500,
        "pdrf_scale": 100000,
        "pdrf_exponent": 4,
    }

    overall_t0 = time.time()
    n_saved_total = 0
    n_batches = (len(remaining) + batch_size - 1) // batch_size

    for batch_i, batch_start in enumerate(range(0, len(remaining), batch_size)):
        batch_end = min(batch_start + batch_size, len(remaining))
        batch_labels = remaining[batch_start:batch_end]

        t0 = time.time()
        skeletons = kimimaro.skeletonize(
            seg_vol,
            object_ids=batch_labels,
            teasar_params=teasar_params,
            anisotropy=anisotropy,
            dust_threshold=100,
            progress=False,
            parallel=n_workers,
            parallel_chunk_size=batch_size,
        )

        n_saved = 0
        for label_id, skeleton in skeletons.items():
            if skeleton.vertices.shape[0] < 2:
                continue
            _write_swc(os.path.join(swc_dir, f"{int(label_id)}.swc"),
                       skeleton, label_id)
            n_saved += 1
        n_saved_total += n_saved

        elapsed = time.time() - t0
        rate = n_saved / max(elapsed, 1e-6)
        total_elapsed = time.time() - overall_t0
        eta = (n_batches - batch_i - 1) * elapsed
        print(f"    Batch {batch_i+1}/{n_batches}: "
              f"{n_saved}/{len(batch_labels)} labels in "
              f"{elapsed:.0f}s ({rate:.2f} skel/s)  "
              f"total: {total_elapsed:.0f}s, eta: {eta:.0f}s")

    # Recount done labels using the same dual-naming logic as the resume
    # block, so post-relabel runs are correctly recognized.
    final_done = set()
    for swc_file in glob.glob(os.path.join(swc_dir, "*.swc")):
        stem = os.path.splitext(os.path.basename(swc_file))[0]
        try:
            final_done.add(int(stem))
            continue
        except ValueError:
            pass
        seg_id = name_to_seg.get(stem)
        if seg_id is not None:
            final_done.add(int(seg_id))

    # If this run made zero progress on the remaining labels, kimimaro is
    # permanently unable to skeletonize them (typically tiny fragments
    # below dust_threshold, or disconnected single voxels). Record them
    # in _failed_labels.npy so future resumes exclude them and the marker
    # gets written instead of looping forever.
    if n_saved_total == 0 and len(remaining) > 0:
        new_failed = failed_labels | set(remaining)
        np.save(failed_cache, np.array(sorted(new_failed), dtype=np.int64))
        print(f"  No progress on {len(remaining)} remaining labels → "
              f"recording as permanently failed in {failed_cache}.")
        with open(done_marker, "w") as f:
            f.write(f"{len(final_done)} neurons "
                    f"({len(new_failed)} permanently failed)\n")
        print(f"  Marked complete: {len(final_done)} skeletons, "
              f"{len(new_failed)} unskeletonizable labels excluded.")
        return swc_dir

    if len(final_done) + len(failed_labels) >= len(unique_labels):
        with open(done_marker, "w") as f:
            f.write(f"{len(final_done)} neurons "
                    f"({len(failed_labels)} permanently failed)\n")
        print(f"  All {len(final_done)} skeletons saved → {swc_dir}")
    else:
        n_left = len(unique_labels) - len(final_done) - len(failed_labels)
        print(f"  Saved {n_saved_total} labels this run.")
        print(f"  {n_left:,} labels still remaining; rerun STEP=3 to continue.")
    return swc_dir


def _write_swc(path: str, skeleton, label_id: int):
    """Write a kimimaro skeleton as SWC."""
    from collections import deque

    verts = skeleton.vertices
    n = len(verts)
    parent = np.full(n, -1, dtype=int)

    if skeleton.edges.shape[0] > 0:
        adj = defaultdict(list)
        for e in skeleton.edges:
            adj[int(e[0])].append(int(e[1]))
            adj[int(e[1])].append(int(e[0]))
        visited = set([0])
        queue = deque([0])
        while queue:
            node = queue.popleft()
            for nb in adj[node]:
                if nb not in visited:
                    visited.add(nb)
                    parent[nb] = node
                    queue.append(nb)

    has_radius = (hasattr(skeleton, 'radius') and skeleton.radius is not None
                  and len(skeleton.radius) == n)
    with open(path, "w") as f:
        f.write(f"# SWC from Witvliet2020 Dataset 8, label {label_id}\n")
        f.write("# id type x y z radius parent\n")
        for i in range(n):
            x, y, z = verts[i]
            r = float(skeleton.radius[i]) if has_radius else 1.0
            p = parent[i] + 1 if parent[i] >= 0 else -1
            f.write(f"{i+1} 2 {x:.3f} {y:.3f} {z:.3f} {r:.3f} {p}\n")


# ---------------------------------------------------------------------------
# Step 4: Extract synapse locations
# ---------------------------------------------------------------------------

def extract_synapses(seg_vol: np.ndarray, syn_vol: np.ndarray,
                     output_dir: str) -> str:
    """Cross-reference synapse and segmentation volumes to get synapse table.

    For each non-zero voxel in syn_vol, look up the neuron label in seg_vol
    at the same position and at neighboring positions (synapses sit between
    pre and post neurons).

    Produces a CSV with columns:
      syn_id, pre_id, post_id, x_nm, y_nm, z_nm

    The synapse channel contains labeled synapse objects. Each synapse label
    occupies multiple voxels spanning the cleft between pre and post neurons.
    We identify pre/post by finding the two most common non-zero neuron labels
    within each synapse object's voxel footprint.
    """
    syn_path = os.path.join(output_dir, "synapse_locations.csv")
    if os.path.exists(syn_path):
        n_lines = sum(1 for _ in open(syn_path)) - 1
        print(f"  Synapse locations: already extracted ({n_lines:,} synapses)")
        return syn_path

    print(f"  Extracting synapse locations from volumes...")
    print(f"    seg_vol: {seg_vol.shape}, syn_vol: {syn_vol.shape}")

    # For each synapse object, find its voxels and the neuron labels there.
    # Use scipy.ndimage for efficient per-label operations.
    from scipy import ndimage

    t0 = time.time()

    # Single full-volume pass to get one bounding-box slice per synapse label.
    # Eliminates the previous O(N_synapses * full_volume) scan.
    print(f"    Computing per-synapse bounding boxes...")
    bboxes = ndimage.find_objects(syn_vol)  # list indexed by (label - 1); None for absent labels
    n_syn_total = sum(1 for b in bboxes if b is not None)
    print(f"    Found {n_syn_total:,} synapse objects "
          f"({time.time()-t0:.0f}s)")

    results = []
    for sid_minus_1, slc in enumerate(bboxes):
        if slc is None:
            continue
        sid = sid_minus_1 + 1

        # Crop volumes to this synapse's bounding box (typically dozens
        # to hundreds of voxels, not the full 38B-voxel volume).
        sub_syn = syn_vol[slc]
        sub_seg = seg_vol[slc]
        local_mask = sub_syn == sid
        if not local_mask.any():
            continue

        local_coords = np.argwhere(local_mask)  # (N, 3) in local ZYX
        # Lift to global coordinates by adding bbox start.
        offset = np.array([s.start for s in slc], dtype=local_coords.dtype)
        coords = local_coords + offset
        centroid_zyx = coords.mean(axis=0)
        x_nm = centroid_zyx[2] * RES_XY
        y_nm = centroid_zyx[1] * RES_XY
        z_nm = centroid_zyx[0] * RES_Z

        # Synapse spans the cleft → pre and post are the top two neuron
        # labels in a 1-voxel dilation around the synapse.
        local_dilated = ndimage.binary_dilation(local_mask, iterations=1)
        neuron_labels = sub_seg[local_dilated]
        neuron_labels = neuron_labels[neuron_labels != 0]
        if len(neuron_labels) == 0:
            continue

        unique_labels, counts = np.unique(neuron_labels, return_counts=True)
        if len(unique_labels) < 2:
            results.append({
                "syn_id": int(sid),
                "pre_id": int(unique_labels[0]),
                "post_id": -1,
                "x_nm": float(x_nm),
                "y_nm": float(y_nm),
                "z_nm": float(z_nm),
            })
            continue

        top2_idx = np.argsort(counts)[-2:]
        label_a = int(unique_labels[top2_idx[1]])
        label_b = int(unique_labels[top2_idx[0]])
        results.append({
            "syn_id": int(sid),
            "pre_id": label_a,
            "post_id": label_b,
            "x_nm": float(x_nm),
            "y_nm": float(y_nm),
            "z_nm": float(z_nm),
        })

        if (len(results) % 5000 == 0):
            print(f"    Processed {len(results):,}/{n_syn_total:,} synapses "
                  f"({time.time()-t0:.0f}s)")
    print(f"    Finished {len(results):,}/{n_syn_total:,} synapses in {time.time()-t0:.0f}s")

    # Write CSV.
    with open(syn_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "syn_id", "pre_id", "post_id", "x_nm", "y_nm", "z_nm"])
        writer.writeheader()
        writer.writerows(results)

    print(f"  Saved {len(results):,} synapses → {syn_path}")
    return syn_path


# ---------------------------------------------------------------------------
# Step 5: Coordinates
# ---------------------------------------------------------------------------

def build_coordinates(swc_dir: str, output_dir: str,
                      overwrite: bool = False) -> str:
    """Extract soma positions (root node) from SWC files."""
    import glob
    coords_path = os.path.join(output_dir, "coordinates.csv")
    if os.path.exists(coords_path) and not overwrite:
        n = sum(1 for _ in open(coords_path)) - 1
        print(f"  Coordinates: already extracted ({n} neurons)")
        return coords_path

    swc_files = sorted(glob.glob(os.path.join(swc_dir, "*.swc")))
    with open(coords_path, "w") as f:
        f.write("name,x,y,z\n")
        for swc_path in swc_files:
            name = os.path.splitext(os.path.basename(swc_path))[0]
            with open(swc_path) as sf:
                for line in sf:
                    if line.startswith("#"):
                        continue
                    parts = line.strip().split()
                    if len(parts) >= 7 and int(parts[6]) == -1:
                        f.write(f"{name},{parts[2]},{parts[3]},{parts[4]}\n")
                        break

    print(f"  Coordinates: {len(swc_files)} neurons → {coords_path}")
    return coords_path


def _autodetect_vast_dir() -> str:
    """Return the first known VAST export directory that exists."""
    for candidate in [
        "data/celegans/vast_export_ID",
        "data/celegans_em/vast_export_ID",
    ]:
        if os.path.exists(candidate):
            return candidate
    return ""


def _load_segmentation_key(vast_dir: str, dataset: int):
    """Load DatasetX_segmentation_key.csv as both directions of a mapping."""
    seg_key_path = os.path.join(vast_dir, f"Dataset{dataset}_segmentation_key.csv")
    if not os.path.exists(seg_key_path):
        raise FileNotFoundError(f"Segmentation key not found: {seg_key_path}")

    name_to_seg = {}
    seg_to_name = {}
    with open(seg_key_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["Name"].strip()
            seg_id = int(row["Segment_ID"])
            name_to_seg[name] = seg_id
            seg_to_name[seg_id] = name
    return name_to_seg, seg_to_name


def relabel_highres_swcs_from_vast(swc_dir: str, vast_dir: str, dataset: int) -> int:
    """Rename label-based SWCs to neuron-name SWCs using the VAST mapping.

    Returns the number of renamed files. Existing named SWCs are preserved.
    If both a seg-id SWC and a named SWC exist for the same neuron (e.g. a
    re-run wrote a fresh seg-id SWC alongside the previously-renamed file),
    the seg-id SWC is removed to keep the directory deduplicated.
    """
    _, seg_to_name = _load_segmentation_key(vast_dir, dataset)
    renamed = 0
    cleaned = 0

    for fname in os.listdir(swc_dir):
        if not fname.endswith(".swc"):
            continue
        stem = os.path.splitext(fname)[0]
        if not stem.isdigit():
            continue

        seg_id = int(stem)
        neuron_name = seg_to_name.get(seg_id)
        if neuron_name is None:
            continue

        src = os.path.join(swc_dir, fname)
        dst = os.path.join(swc_dir, f"{neuron_name}.swc")
        if os.path.exists(dst):
            # Named version already on disk (from a prior run) — delete the
            # duplicate seg-id SWC instead of leaving both around.
            os.remove(src)
            cleaned += 1
            continue
        os.replace(src, dst)
        renamed += 1

    if cleaned:
        print(f"  Relabeled {renamed} SWCs from segmentation IDs to neuron names "
              f"(removed {cleaned} duplicate seg-id SWCs)")
    else:
        print(f"  Relabeled {renamed} SWCs from segmentation IDs to neuron names")
    return renamed


# ---------------------------------------------------------------------------
# Step 6: Connectivity table from synapses
# ---------------------------------------------------------------------------

def build_connectivity(synapse_path: str, output_dir: str) -> str:
    """Aggregate synapse locations into neuron-level connectivity table."""
    conn_path = os.path.join(output_dir, "connections.csv")
    if os.path.exists(conn_path):
        n = sum(1 for _ in open(conn_path)) - 1
        print(f"  Connectivity: already built ({n} edges)")
        return conn_path

    # Count synapses per directed pair.
    pair_counts = defaultdict(int)
    with open(synapse_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            pre = int(row["pre_id"])
            post = int(row["post_id"])
            if post == -1 or pre == post:
                continue
            pair_counts[(pre, post)] += 1

    with open(conn_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pre_id", "post_id", "syn_count"])
        for (pre, post), count in sorted(pair_counts.items()):
            writer.writerow([pre, post, count])

    print(f"  Connectivity: {len(pair_counts):,} directed edges → {conn_path}")
    return conn_path


# ---------------------------------------------------------------------------
# Step 7: Neuron ID mapping
# ---------------------------------------------------------------------------

def build_neuron_id_mapping(output_dir: str) -> str:
    """Build mapping from segmentation labels to neuron names."""
    import glob
    mapping_path = os.path.join(output_dir, "neuron_id_mapping.csv")
    if os.path.exists(mapping_path):
        print(f"  Neuron ID mapping: already exists")
        return mapping_path

    swc_dir = os.path.join(output_dir, "swc")
    swc_files = sorted(glob.glob(os.path.join(swc_dir, "*.swc")))
    labels = [int(os.path.splitext(os.path.basename(f))[0]) for f in swc_files]

    with open(mapping_path, "w") as f:
        f.write("seg_label,neuron_name\n")
        for label in labels:
            f.write(f"{label},neuron_{label}\n")

    print(f"  Neuron ID mapping: {len(labels)} labels → {mapping_path}")
    print(f"  NOTE: Using placeholder names. Update with Witvliet Table S1")
    return mapping_path


# ---------------------------------------------------------------------------
# VAST CSV fast path (no volume download needed)
# ---------------------------------------------------------------------------

def process_vast_csvs(vast_dir: str, dataset: int, output_dir: str):
    """Build synapse locations, connectivity, and ID mapping from VAST CSVs.

    The VAST export has:
      DatasetX_segmentation_key.csv: Name, Segment_ID
      DatasetX_synapse_key.csv: Presynaptic, Postsynaptic, Segment_ID, X-pos, Y-pos, Z-pos

    Postsynaptic is comma-separated for polyadic synapses.
    Coordinates are in voxel units.
    """
    seg_key_path = os.path.join(vast_dir, f"Dataset{dataset}_segmentation_key.csv")
    syn_key_path = os.path.join(vast_dir, f"Dataset{dataset}_synapse_key.csv")

    if not os.path.exists(seg_key_path):
        print(f"  ERROR: {seg_key_path} not found")
        return
    if not os.path.exists(syn_key_path):
        print(f"  ERROR: {syn_key_path} not found")
        return

    # 1. Neuron ID mapping (from segmentation key).
    mapping_path = os.path.join(output_dir, "neuron_id_mapping.csv")
    if not os.path.exists(mapping_path):
        name_to_id = {}
        with open(seg_key_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row["Name"].strip()
                seg_id = int(row["Segment_ID"])
                name_to_id[name] = seg_id
        with open(mapping_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["seg_label", "neuron_name"])
            for name, seg_id in sorted(name_to_id.items()):
                writer.writerow([seg_id, name])
        print(f"  Neuron ID mapping: {len(name_to_id)} neurons → {mapping_path}")
    else:
        print(f"  Neuron ID mapping: already exists")
        name_to_id = {}
        with open(seg_key_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                name_to_id[row["Name"].strip()] = int(row["Segment_ID"])

    # Build name → integer index for connectivity (sorted by name).
    sorted_names = sorted(name_to_id.keys())
    name_to_idx = {n: i for i, n in enumerate(sorted_names)}

    # 2. Synapse locations (from synapse key).
    syn_path = os.path.join(output_dir, "synapse_locations.csv")
    if not os.path.exists(syn_path):
        synapses = []
        with open(syn_key_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pre = row["Presynaptic"].strip()
                posts = [p.strip() for p in row["Postsynaptic"].split(",")]
                syn_id = int(row["Segment_ID"])
                # Convert voxel coords to physical nm.
                x_nm = int(row["X-pos"]) * RES_XY
                y_nm = int(row["Y-pos"]) * RES_XY
                z_nm = int(row["Z-pos"]) * RES_Z
                for post in posts:
                    if pre not in name_to_idx or post not in name_to_idx:
                        continue
                    synapses.append({
                        "syn_id": syn_id,
                        "pre_name": pre,
                        "post_name": post,
                        "pre_id": name_to_idx[pre],
                        "post_id": name_to_idx[post],
                        "x_nm": x_nm,
                        "y_nm": y_nm,
                        "z_nm": z_nm,
                    })
        with open(syn_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "syn_id", "pre_name", "post_name", "pre_id", "post_id",
                "x_nm", "y_nm", "z_nm"])
            writer.writeheader()
            writer.writerows(synapses)
        print(f"  Synapse locations: {len(synapses):,} synapses → {syn_path}")
    else:
        n = sum(1 for _ in open(syn_path)) - 1
        print(f"  Synapse locations: already exists ({n:,} synapses)")

    # 3. Connectivity table.
    conn_path = os.path.join(output_dir, "connections.csv")
    if not os.path.exists(conn_path):
        pair_counts = defaultdict(int)
        with open(syn_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pre = int(row["pre_id"])
                post = int(row["post_id"])
                if pre != post:
                    pair_counts[(pre, post)] += 1
        with open(conn_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pre_root_id", "post_root_id", "syn_count"])
            for (pre, post), count in sorted(pair_counts.items()):
                writer.writerow([pre, post, count])
        print(f"  Connectivity: {len(pair_counts):,} directed edges → {conn_path}")
    else:
        n = sum(1 for _ in open(conn_path)) - 1
        print(f"  Connectivity: already exists ({n:,} edges)")

    # 4. Neuron names file (for CelegansConnectivityTarget).
    names_path = os.path.join(output_dir, "neuron_names.csv")
    if not os.path.exists(names_path):
        with open(names_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name"])
            for name in sorted_names:
                writer.writerow([name_to_idx[name], name])
        print(f"  Neuron names: {len(sorted_names)} → {names_path}")
    else:
        print(f"  Neuron names: already exists")

    # 5. Coordinates (from segmentation key — use soma from existing data or SWC).
    coords_path = os.path.join(output_dir, "coordinates.csv")
    if not os.path.exists(coords_path):
        # Try to get coordinates from existing C. elegans data.
        existing_coords = "data/celegans/coordinates.csv"
        if os.path.exists(existing_coords):
            existing = {}
            with open(existing_coords) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing[row["name"].strip()] = (
                        row["x"], row["y"], row["z"])
            with open(coords_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["name", "x", "y", "z"])
                n_matched = 0
                for name in sorted_names:
                    if name in existing:
                        x, y, z = existing[name]
                        writer.writerow([name, x, y, z])
                        n_matched += 1
                    else:
                        writer.writerow([name, 0, 0, 0])
            print(f"  Coordinates: {n_matched}/{len(sorted_names)} matched "
                  f"from existing data → {coords_path}")
        else:
            print(f"  WARNING: No coordinate source. Place SWC files in "
                  f"{output_dir}/swc/ and re-run, or provide coordinates.csv")
    else:
        print(f"  Coordinates: already exists")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download and process C. elegans EM data (Witvliet 2020)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-dir", default="data/celegans_em")
    parser.add_argument("--dataset", type=int, default=8,
                        choices=[1, 2, 3, 4, 5, 6, 8],
                        help="Witvliet dataset (1=L1, 8=young adult)")
    parser.add_argument(
        "--ingest-mode",
        default="auto",
        choices=["auto", "vast", "full", "hybrid"],
        help=(
            "auto: current behavior; vast: VAST CSVs + optional low-res fallback; "
            "full: BossDB-only volume path; hybrid: VAST labels/connectivity plus "
            "BossDB segmentation-derived high-res SWCs"
        ),
    )
    parser.add_argument("--vast-dir", default="",
                        help="Path to VAST export CSVs (bypasses volume download)")
    parser.add_argument(
        "--bossdb-experiment",
        default="",
        help="Override BossDB experiment name (default: Dataset_<n>_Segmentation)",
    )
    parser.add_argument("--step", type=int, default=0,
                        help="Run only this step (0=all)")
    parser.add_argument("--n-workers", type=int, default=8)
    parser.add_argument("--chunk-z", type=int, default=10,
                        help="BossDB download chunk depth in Z")
    parser.add_argument(
        "--download-backend",
        default="auto",
        choices=["auto", "cloudvolume", "intern"],
        help="Preferred BossDB download backend",
    )
    parser.add_argument(
        "--no-lowres-swc-fallback",
        action="store_true",
        help="Do not copy low-res OpenWorm SWCs when using the VAST fast path",
    )
    parser.add_argument(
        "--load-volume-in-ram",
        action="store_true",
        help="Read the assembled segmentation/synapse memmap fully into RAM "
             "before processing. Use when /scratch is contended and kimimaro "
             "stalls on memmap I/O. Requires ~286GB free RAM for the segmentation "
             "volume (set --mem to 384G+ in slurm).",
    )
    parser.add_argument(
        "--skeletonize-batch-size",
        type=int, default=100,
        help="Labels per kimimaro call in STEP=3. Smaller = finer-grained "
             "checkpointing if walltime hits mid-run; larger = better "
             "internal kimimaro parallelism.",
    )
    parser.add_argument(
        "--skeletonize-max-labels",
        type=int, default=0,
        help="If >0, cap the number of NEW labels processed in this STEP=3 "
             "invocation (already-done labels are skipped at startup and "
             "don't count against this cap). Lets you size each STEP=3 run "
             "to fit a known walltime: at ~0.05-0.15 skel/s × n_workers, "
             "100 labels takes ~5-15 min, 1000 takes ~1-2h. Set this to "
             "fit comfortably inside your allocation, then rerun until "
             "all labels are done.",
    )
    parser.add_argument(
        "--em-downsample",
        type=int, default=1, choices=[1, 2, 4, 8],
        help="Downsample the segmentation volume by this factor before "
             "STEP=3. Each (factor x factor x factor) block is reduced to "
             "the most-common label via tinybrain.downsample_segmentation. "
             "Reduces RAM and walltime by ~factor^3 with minor SWC quality "
             "loss (C. elegans neurites are 200-500 nm, original voxel is "
             "8 nm — 4x downsample is comfortably above neurite scale). "
             "Default 1 (no downsample). Recommended values: 4 for normal "
             "CPU nodes (~5 GB RAM peak), 8 only if you accept some thin "
             "process merging. The kimimaro anisotropy is scaled "
             "automatically so SWC vertices land in correct physical-nm "
             "coordinates.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    experiment = args.bossdb_experiment or f"Dataset_{args.dataset}_Segmentation"

    # --- VAST CSV fast path ---
    # If VAST dir is provided, use it for synapse/connectivity/mapping
    # without downloading any volumes.
    def run_step(n):
        return args.step == 0 or args.step == n

    wants_vast = args.ingest_mode in {"auto", "vast", "hybrid"}
    wants_full = args.ingest_mode in {"full", "hybrid"}

    vast_dir = args.vast_dir
    if wants_vast and not vast_dir:
        vast_dir = _autodetect_vast_dir()

    use_vast = wants_vast and vast_dir and os.path.exists(vast_dir)

    if args.ingest_mode == "vast" and not use_vast:
        raise FileNotFoundError(
            "VAST ingest requested but no valid --vast-dir was provided and "
            "no known VAST export directory was found."
        )
    if args.ingest_mode == "hybrid" and not use_vast:
        raise FileNotFoundError(
            "Hybrid ingest requested but no valid --vast-dir was provided and "
            "no known VAST export directory was found."
        )

    if use_vast:
        print(f"\n=== VAST CSV fast path ({vast_dir}) ===")
        process_vast_csvs(vast_dir, args.dataset, args.output_dir)
        if args.ingest_mode in {"auto", "vast"}:
            # Still try skeletonization if SWC dir doesn't exist and volumes are available.
            swc_dir = os.path.join(args.output_dir, "swc")
            if ((not os.path.exists(swc_dir) or not os.listdir(swc_dir))
                    and not args.no_lowres_swc_fallback):
                # Copy existing low-res SWCs as fallback.
                existing_swc = "data/celegans/swc"
                if os.path.exists(existing_swc):
                    import shutil
                    os.makedirs(swc_dir, exist_ok=True)
                    import glob
                    for src in glob.glob(os.path.join(existing_swc, "*.swc")):
                        dst = os.path.join(swc_dir, os.path.basename(src))
                        if not os.path.exists(dst):
                            shutil.copy2(src, dst)
                    print(f"  Copied {len(os.listdir(swc_dir))} low-res SWCs from {existing_swc}")
                    print(f"  NOTE: These are OpenWorm schematic tracings (~95 nodes/neuron).")
                    print(f"        For EM-quality skeletons, use --ingest-mode hybrid/full and run step 3.")

    if wants_full:
        # --- Full or hybrid volume pipeline ---
        seg_chunk_dir = os.path.join(args.output_dir, f"chunks_{BOSSDB_SEG_CHANNEL}")
        if run_step(1):
            print(f"\n=== Step 1: Download segmentation volume ===")
            seg_chunk_dir = download_channel(
                args.output_dir,
                experiment,
                BOSSDB_SEG_CHANNEL,
                chunk_z=args.chunk_z,
                backend_preference=args.download_backend,
            )

        syn_chunk_dir = os.path.join(args.output_dir, f"chunks_{BOSSDB_SYN_CHANNEL}")
        if args.ingest_mode == "full" and run_step(2):
            print(f"\n=== Step 2: Download synapse volume ===")
            syn_chunk_dir = download_channel(
                args.output_dir,
                experiment,
                BOSSDB_SYN_CHANNEL,
                chunk_z=args.chunk_z,
                backend_preference=args.download_backend,
            )

        swc_dir = os.path.join(args.output_dir, "swc")
        if run_step(3):
            print(f"\n=== Step 3: Skeletonize neurons ===")
            seg_vol = load_volume(seg_chunk_dir, in_ram=args.load_volume_in_ram)

            # Optional: downsample the segmentation before STEP=3 to fit on
            # smaller allocations. The kimimaro anisotropy gets scaled by
            # the same factor so SWCs end up in original-resolution
            # physical-nm coords (downsampling is invisible to downstream).
            if args.em_downsample > 1:
                ds_path = os.path.join(
                    args.output_dir,
                    f"_segmentation_ds{args.em_downsample}x.dat",
                )
                seg_vol = downsample_segmentation_chunked(
                    seg_vol, factor=args.em_downsample,
                    output_path=ds_path,
                )

            swc_dir = skeletonize_neurons(
                seg_vol, args.output_dir,
                n_workers=args.n_workers,
                batch_size=args.skeletonize_batch_size,
                max_labels_this_run=args.skeletonize_max_labels,
                em_downsample=args.em_downsample,
                vast_dir=vast_dir if (args.ingest_mode == "hybrid" and use_vast) else None,
                dataset=args.dataset if (args.ingest_mode == "hybrid" and use_vast) else None,
            )
            del seg_vol

            if args.ingest_mode == "hybrid" and use_vast:
                relabel_highres_swcs_from_vast(swc_dir, vast_dir, args.dataset)
                # Hybrid mode is primarily used for eval/tokenization, so refresh
                # coordinates immediately after relabeling the SWCs.
                build_coordinates(swc_dir, args.output_dir, overwrite=True)

        syn_path = os.path.join(args.output_dir, "synapse_locations.csv")
        if args.ingest_mode == "full" and run_step(4):
            print(f"\n=== Step 4: Extract synapse locations ===")
            seg_vol = load_volume(seg_chunk_dir, in_ram=args.load_volume_in_ram)
            syn_vol = load_volume(syn_chunk_dir, in_ram=args.load_volume_in_ram)
            syn_path = extract_synapses(seg_vol, syn_vol, args.output_dir)
            del seg_vol, syn_vol

        if run_step(5):
            print(f"\n=== Step 5: Extract coordinates ===")
            build_coordinates(
                swc_dir,
                args.output_dir,
                overwrite=(args.ingest_mode == "hybrid"),
            )

        if args.ingest_mode == "full" and run_step(6):
            print(f"\n=== Step 6: Build connectivity ===")
            build_connectivity(syn_path, args.output_dir)

        if args.ingest_mode == "full" and run_step(7):
            print(f"\n=== Step 7: Neuron ID mapping ===")
            build_neuron_id_mapping(args.output_dir)

    # Summary.
    import glob
    swc_dir = os.path.join(args.output_dir, "swc")
    n_swc = len(glob.glob(os.path.join(swc_dir, "*.swc"))) if os.path.isdir(swc_dir) else 0
    syn_path = os.path.join(args.output_dir, "synapse_locations.csv")
    n_syn = (sum(1 for _ in open(syn_path)) - 1) if os.path.exists(syn_path) else 0
    conn_path = os.path.join(args.output_dir, "connections.csv")
    n_conn = (sum(1 for _ in open(conn_path)) - 1) if os.path.exists(conn_path) else 0

    print(f"\n{'='*50}")
    print(f"C. elegans EM processing — Dataset {args.dataset}")
    print(f"  SWC files:     {n_swc}")
    print(f"  Synapses:      {n_syn:,}")
    print(f"  Connections:   {n_conn:,}")
    print(f"  Output:        {args.output_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
