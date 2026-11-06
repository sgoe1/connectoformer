#!/bin/bash
#
# High-resolution C. elegans morphology ingest.
#
# This uses the hybrid path:
#   - VAST CSVs for neuron names/connectivity
#   - BossDB Dataset_8_Segmentation/segmentation for high-res SWCs
#
# Per-step resource needs differ — the defaults below cover STEP=1 (download).
# For STEP=3 (skeletonize) and STEP=4 (synapse extraction) you must override
# memory and walltime at the sbatch line:
#
#   STEP=1 (download volumes):
#     sbatch --export=ALL,STEP=1 scripts/run_celegans_highres_ingest.slurm
#
#   STEP=3 (kimimaro skeletonize — RAM-bound, holds full segmentation volume):
#     sbatch --mem=384G --time=24:00:00 --cpus-per-task=16 \
#            --export=ALL,STEP=3 scripts/run_celegans_highres_ingest.slurm
#
#   STEP=3 with the volume fully resident in RAM (when shared-FS is contended
#   and kimimaro stalls on memmap I/O — adds ~5-15 min initial read but
#   eliminates I/O contention for the rest of the run):
#     sbatch --mem=512G --time=24:00:00 --cpus-per-task=16 \
#            --export=ALL,STEP=3,LOAD_IN_RAM=1 scripts/run_celegans_highres_ingest.slurm
#
#   STEP=3 piecemeal (when 24h allocations are unobtainable). Each run
#   skeletonizes up to SKEL_MAX_LABELS new labels and writes their SWCs
#   to disk; subsequent runs resume from where the previous left off.
#   At ~0.05-0.15 skel/s × 16 workers, 1000 labels takes ~1-2h, 5000
#   takes ~5-10h. Choose SKEL_MAX_LABELS to fit comfortably inside your
#   walltime, then rerun until the whole volume is processed:
#     sbatch --mem=384G --time=8:00:00 --cpus-per-task=16 \
#            --export=ALL,STEP=3,SKEL_MAX_LABELS=2000 \
#            scripts/run_celegans_highres_ingest.slurm
#   (combine with LOAD_IN_RAM=1 if I/O is the bottleneck)
#
#   STEP=3 with EM downsampling — by far the cheapest path. 4x downsample
#   reduces the 286 GiB volume to ~4.5 GiB, fits comfortably on a regular
#   CPU node, runs in ~1 hour. SWC quality is more than adequate for
#   connectivity-prediction work since C. elegans neurites (200-500 nm)
#   are 6-15 voxels wide even at 4x. Anisotropy is auto-adjusted so SWCs
#   land in correct physical-nm coords. Recommended starting point when
#   high-RAM allocations are hard to get:
#     sbatch --mem=64G --time=4:00:00 --cpus-per-task=16 \
#            --export=ALL,STEP=3,EM_DOWNSAMPLE=4 \
#            scripts/run_celegans_highres_ingest.slurm
#   (drops to ~24 GB peak with downsample step + kimimaro working set)
#
#   STEP=4 (synapse extraction — moderate RAM, single-threaded):
#     sbatch --mem=128G --time=4:00:00 \
#            --export=ALL,STEP=4 scripts/run_celegans_highres_ingest.slurm
#
# Overridable: DATA_DIR, DATASET, STEP, N_WORKERS, CHUNK_Z, DOWNLOAD_BACKEND,
# VAST_DIR.
# No GPU required.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --mem=64GB
#SBATCH --job-name=celegans_hr
#SBATCH --output=slurm_logs/celegans_hr_%j.out
#SBATCH --error=slurm_logs/celegans_hr_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

DATA_DIR="${DATA_DIR:-data/celegans_em_highres}"
DATASET="${DATASET:-8}"
STEP="${STEP:-1}"
N_WORKERS="${N_WORKERS:-8}"
CHUNK_Z="${CHUNK_Z:-10}"
DOWNLOAD_BACKEND="${DOWNLOAD_BACKEND:-auto}"
VAST_DIR="${VAST_DIR:-data/celegans/vast_export_ID}"
# When 1, ingest reads the assembled segmentation/synapse memmap fully into
# RAM before processing. Use when the shared FS is contended and kimimaro stalls
# on memmap I/O. Requires --mem >= 384G.
LOAD_IN_RAM="${LOAD_IN_RAM:-0}"
# STEP=3 batched skeletonization. Defaults: process all remaining labels
# in batches of 100. Override SKEL_MAX_LABELS=1000 to cap a single run
# at ~1-2h on 16 workers — useful when HPC walltime is limited.
SKEL_BATCH_SIZE="${SKEL_BATCH_SIZE:-100}"
SKEL_MAX_LABELS="${SKEL_MAX_LABELS:-0}"
# STEP=3 downsample factor: 1 = full resolution (286 GiB volume),
# 4 = recommended default (4.5 GiB volume, fits on 16-32 GB nodes),
# 8 = aggressive (0.6 GiB, runs anywhere but may merge thin processes).
EM_DOWNSAMPLE="${EM_DOWNSAMPLE:-1}"

# STEP=3 downsampling needs `tinybrain` (pip install tinybrain) in the
# active Python environment.

echo '=========================================='
echo 'C. elegans High-Res Ingest'
echo '=========================================='
echo "Dataset:   $DATASET"
echo "Data dir:  $DATA_DIR"
echo "Step:      $STEP"
echo "VAST dir:  $VAST_DIR"
echo "Backend:   $DOWNLOAD_BACKEND"
echo "Chunk Z:   $CHUNK_Z"
echo "Workers:   $N_WORKERS"
echo "Load in RAM: $LOAD_IN_RAM"
echo "Start:     $(date)"
echo ''

LOAD_IN_RAM_FLAG=''
if [ "$LOAD_IN_RAM" = "1" ]; then
    LOAD_IN_RAM_FLAG='--load-volume-in-ram'
fi

"$PYTHON" -u eval/celegans/ingest.py \
    --output-dir $DATA_DIR \
    --dataset $DATASET \
    --ingest-mode hybrid \
    --vast-dir $VAST_DIR \
    --step $STEP \
    --chunk-z $CHUNK_Z \
    --download-backend $DOWNLOAD_BACKEND \
    --n-workers $N_WORKERS \
    --skeletonize-batch-size $SKEL_BATCH_SIZE \
    --skeletonize-max-labels $SKEL_MAX_LABELS \
    --em-downsample $EM_DOWNSAMPLE \
    --no-lowres-swc-fallback \
    $LOAD_IN_RAM_FLAG

echo ''
echo '=========================================='
echo "Completed: $(date)"
echo '=========================================='
