#!/bin/bash
#
# CPU-only paired beta/tau architecture-ordering analysis.
#
# Submit with immutable inputs:
#   env TRANSFORMER_CHECKPOINT=/path/to/best.pt \
#       MLP_CHECKPOINT=/path/to/best.pt \
#       OUTPUT_DIR=results/neurips_beta_tau_ordering_v1 \
#       sbatch scripts/run_neurips_beta_tau_ordering.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=96GB
#SBATCH --job-name=neurips_bt_order
#SBATCH --output=slurm_logs/neurips_bt_order_%j.out
#SBATCH --error=slurm_logs/neurips_bt_order_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

TRANSFORMER_CHECKPOINT="${TRANSFORMER_CHECKPOINT:?Set TRANSFORMER_CHECKPOINT explicitly}"
MLP_CHECKPOINT="${MLP_CHECKPOINT:?Set MLP_CHECKPOINT explicitly}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR explicitly}"

mkdir -p "$OUTPUT_DIR"

COMMAND=(
  "$PYTHON" -u scripts/neurips_beta_tau_ordering.py
  --transformer-checkpoint "$TRANSFORMER_CHECKPOINT"
  --mlp-checkpoint "$MLP_CHECKPOINT"
  --output-dir "$OUTPUT_DIR"
  --n-pairs 32768
  --seed 20260725
)

{
  echo "analysis=paired_beta_tau_architecture_ordering"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "transformer_checkpoint=$TRANSFORMER_CHECKPOINT"
  echo "transformer_checkpoint_sha256=$(
    sha256sum "$TRANSFORMER_CHECKPOINT" | awk '{print $1}'
  )"
  echo "mlp_checkpoint=$MLP_CHECKPOINT"
  echo "mlp_checkpoint_sha256=$(
    sha256sum "$MLP_CHECKPOINT" | awk '{print $1}'
  )"
  printf "command="
  printf "%q " "${COMMAND[@]}"
  printf "\n"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$OUTPUT_DIR/job_manifest.txt"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export WANDB_MODE=disabled

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$OUTPUT_DIR/job_manifest.txt"
