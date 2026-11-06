#!/bin/bash
#
# CPU-only NeurIPS rebuttal diagnostics over a fixed, finished checkpoint.
#
# This launcher does not train or mutate a checkpoint.  The three array tasks
# cover analyses that can proceed while the GPU validation grid is running:
#   0. midpoint-coordinate jitter sensitivity;
#   1. raw and contact-restricted soft localization;
#   2. true-vs-predicted token-pair contact distances.
#
# Submit with explicit immutable inputs:
#   env CHECKPOINT=/path/to/best.pt \
#       RUN_LABEL=parallel_head_random_seed256_fold3 \
#       sbatch --array=0-2 scripts/run_neurips_rebuttal_cpu.slurm
#
# Position jitter is a diagnostic, not a substitute for the planned axis,
# sign, rotation, and no-position fixed-checkpoint panel.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=96GB
#SBATCH --array=0-2
#SBATCH --job-name=neurips_cpu
#SBATCH --output=slurm_logs/neurips_cpu_%A_%a.out
#SBATCH --error=slurm_logs/neurips_cpu_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to an absolute finished checkpoint path}"
RUN_LABEL="${RUN_LABEL:-fixed_checkpoint}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_rebuttal_cpu_v1/$RUN_LABEL}"

mkdir -p "$OUTPUT_ROOT"

case "$TASK_ID" in
  0)
    TASK_NAME="coordinate_jitter"
    COMMAND=(
      "$PYTHON" -u eval/eval_robustness.py
      --checkpoint "$CHECKPOINT"
      --perturbation position_jitter
      --levels 0.0 0.025 0.05 0.1 0.2
      --seed 20260725
      --output-dir "$OUTPUT_ROOT/coordinate_jitter"
    )
    ;;
  1)
    TASK_NAME="soft_localization"
    COMMAND=(
      "$PYTHON" -u eval/eval_synapse_localization_soft.py
      --checkpoint "$CHECKPOINT"
      --output-dir "$OUTPUT_ROOT/soft_localization"
      --n-pairs 1000
      --encode-chunk-size 16
      --seed 20260725
      --split test
      --max-token-distance-um 5.0
      --mask-zero-arbor
      --shuffle-baseline-R 50
      --shuffle-baseline-k 1
    )
    ;;
  2)
    TASK_NAME="contact_distances"
    COMMAND=(
      "$PYTHON" -u eval/eval_synapse_contact_distances.py
      --checkpoint "$CHECKPOINT"
      --output-dir "$OUTPUT_ROOT/contact_distances"
      --n-pairs 1000
      --encode-chunk-size 16
      --seed 20260725
    )
    ;;
  *)
    echo "Unknown task $TASK_ID; expected 0-2" >&2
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

printf "Launching %s\n" "$TASK_NAME"
printf "Command: "
printf "%q " "${COMMAND[@]}"
printf "\n"

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
