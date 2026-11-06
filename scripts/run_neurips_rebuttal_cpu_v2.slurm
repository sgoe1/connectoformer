#!/bin/bash
#
# Independent CPU-only fixed-checkpoint controls:
#   0. raw-coordinate projection/local-segment control;
#   1. token-resolution and proximity-selection sensitivity.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=192GB
#SBATCH --array=0-1
#SBATCH --job-name=neurips_cpu2
#SBATCH --output=slurm_logs/neurips_cpu2_%A_%a.out
#SBATCH --error=slurm_logs/neurips_cpu2_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to an absolute finished checkpoint}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT explicitly}"
SWC_DIR="${SWC_DIR:-$REPO_DIR/flywire_data/sk_lod1_783_healed}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

case "$TASK_ID" in
  0)
    TASK_NAME="projection_control"
    COMMAND=(
      "$PYTHON" -u eval/eval_neurips_projection_control.py
      --checkpoint "$CHECKPOINT"
      --output-dir "$OUTPUT_ROOT/$TASK_NAME"
      --n-pairs 1000
      --encode-chunk-size 16
      --seed 20260725
      --bootstrap-replicates 2000
      --device cpu
      --swc-dir "$SWC_DIR"
    )
    ;;
  1)
    TASK_NAME="token_resolution"
    COMMAND=(
      "$PYTHON" -u eval/eval_neurips_token_resolution.py
      --checkpoint "$CHECKPOINT"
      --output-dir "$OUTPUT_ROOT/$TASK_NAME"
      --n-pairs 1000
      --encode-chunk-size 16
      --seed 20260725
      --bootstrap-replicates 2000
      --device cpu
    )
    ;;
  *)
    echo "Unknown task $TASK_ID; expected 0-1" >&2
    exit 2
    ;;
esac

TASK_DIR="$OUTPUT_ROOT/$TASK_NAME"
mkdir -p "$TASK_DIR"
MANIFEST="$TASK_DIR/job_manifest.txt"
{
  echo "task=$TASK_NAME"
  echo "slurm_array_job_id=${SLURM_ARRAY_JOB_ID:-none}"
  echo "slurm_array_task_id=$TASK_ID"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "checkpoint=$CHECKPOINT"
  echo "checkpoint_sha256=$(sha256sum "$CHECKPOINT" | awk '{print $1}')"
  printf "command="
  printf "%q " "${COMMAND[@]}"
  printf "\n"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$MANIFEST"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export WANDB_MODE=disabled

printf "Launching %s\n" "$TASK_NAME"
printf "Command: "
printf "%q " "${COMMAND[@]}"
printf "\n"

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
