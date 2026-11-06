#!/bin/bash
#
# CPU-only fixed-checkpoint coordinate-frame sensitivity panel.
#
# Submit with immutable inputs:
#   env CHECKPOINT=/path/to/best.pt \
#       RUN_LABEL=parallel_head_random_seed256_fold3 \
#       sbatch scripts/run_neurips_coordinate_frame.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=192GB
#SBATCH --job-name=neurips_coord
#SBATCH --output=slurm_logs/neurips_coord_%j.out
#SBATCH --error=slurm_logs/neurips_coord_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to an absolute finished checkpoint path}"
RUN_LABEL="${RUN_LABEL:-fixed_checkpoint}"
VARIANTS="${VARIANTS:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_coordinate_frame_v1/$RUN_LABEL}"

mkdir -p "$OUTPUT_ROOT"

COMMAND=(
  "$PYTHON" -u eval/eval_coordinate_frame.py
  --checkpoint "$CHECKPOINT"
  --device cpu
  --seed 20260725
  --bootstrap-replicates 2000
  --output-dir "$OUTPUT_ROOT"
)
if [[ -n "$VARIANTS" ]]; then
  read -r -a VARIANT_NAMES <<< "$VARIANTS"
  COMMAND+=(--variants "${VARIANT_NAMES[@]}")
fi

MANIFEST="$OUTPUT_ROOT/job_manifest.txt"
{
  echo "analysis=coordinate_frame"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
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

printf "Launching coordinate-frame panel\n"
printf "Command: "
printf "%q " "${COMMAND[@]}"
printf "\n"

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
