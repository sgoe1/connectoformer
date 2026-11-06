#!/bin/bash
#
# CPU-only shared pair-score export and post-hoc reviewer controls.
#
# Submit with immutable inputs:
#   env CHECKPOINT=/path/to/best.pt \
#       OUTPUT_DIR=results/neurips_pairscore_posthoc_v1 \
#       sbatch scripts/run_neurips_pairscore_posthoc.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=96GB
#SBATCH --job-name=neurips_pairs
#SBATCH --output=slurm_logs/neurips_pairs_%j.out
#SBATCH --error=slurm_logs/neurips_pairs_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to an absolute finished checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR explicitly}"

mkdir -p "$OUTPUT_DIR"

COMMAND=(
  "$PYTHON" -u scripts/neurips_pairscore_posthoc.py
  --checkpoint "$CHECKPOINT"
  --output-dir "$OUTPUT_DIR"
  --n-pairs 32768
  --n-type-pairs 16384
  --type-min-support 20
  --type-max-per-group 128
  --population-prior 0.00019
  --seed 20260725
)

{
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "checkpoint=$CHECKPOINT"
  echo "checkpoint_sha256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
  printf "command="
  printf "%q " "${COMMAND[@]}"
  printf "\n"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$OUTPUT_DIR/job_manifest.txt"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$OUTPUT_DIR/job_manifest.txt"
