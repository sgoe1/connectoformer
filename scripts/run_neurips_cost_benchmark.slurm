#!/bin/bash
#
# Two-task GPU array: Transformer and matched 79-D MLP cost benchmarks.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --mem=96GB
#SBATCH --gres=gpu:1
#SBATCH --array=0-1
#SBATCH --job-name=neurips_cost
#SBATCH --output=slurm_logs/neurips_cost_%A_%a.out
#SBATCH --error=slurm_logs/neurips_cost_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

TRANSFORMER_CHECKPOINT="${TRANSFORMER_CHECKPOINT:?Set the Transformer best.pt}"
MLP_CHECKPOINT="${MLP_CHECKPOINT:?Set the matched MLP best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/results/neurips_cost_v1}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit this script as an array}"

case "$TASK_ID" in
  0) ARCHITECTURE=transformer ;;
  1) ARCHITECTURE=mlp ;;
  *) echo "Unexpected task index $TASK_ID" >&2; exit 2 ;;
esac

mkdir -p "$OUTPUT_DIR"

COMMAND=(
  "$PYTHON" -u scripts/benchmark_neurips_inference_cost.py
  --architecture "$ARCHITECTURE"
  --transformer-checkpoint "$TRANSFORMER_CHECKPOINT"
  --mlp-checkpoint "$MLP_CHECKPOINT"
  --output-dir "$OUTPUT_DIR"
  --device cuda
  --n-pairs 2048
  --batch-size 2048
  --warmup 5
  --repeats 20
  --seed 20260725
)

MANIFEST="$OUTPUT_DIR/${ARCHITECTURE}_job_manifest.txt"
{
  echo "analysis=inference_cost"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "architecture=$ARCHITECTURE"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "transformer_checkpoint=$TRANSFORMER_CHECKPOINT"
  echo "transformer_checkpoint_sha256=$(sha256sum "$TRANSFORMER_CHECKPOINT" | awk '{print $1}')"
  echo "mlp_checkpoint=$MLP_CHECKPOINT"
  echo "mlp_checkpoint_sha256=$(sha256sum "$MLP_CHECKPOINT" | awk '{print $1}')"
  printf "command="
  printf "%q " "${COMMAND[@]}"
  printf "\n"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$MANIFEST"

export WANDB_MODE=disabled

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
