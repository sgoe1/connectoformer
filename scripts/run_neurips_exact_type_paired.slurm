#!/bin/bash
#
# CPU-only matched-MLP scoring on the immutable exact type-pair panel.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --mem=96GB
#SBATCH --job-name=neurips_typepair
#SBATCH --output=slurm_logs/neurips_typepair_%j.out
#SBATCH --error=slurm_logs/neurips_typepair_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

ANALYSIS_SCRIPT="${ANALYSIS_SCRIPT:?Set ANALYSIS_SCRIPT to the audited script}"
PAIR_SCORES="${PAIR_SCORES:?Set PAIR_SCORES to the immutable pair_scores.npz}"
PAIR_SUMMARY="${PAIR_SUMMARY:?Set PAIR_SUMMARY to the paired panel summary}"
CONNECTOFORMER_CHECKPOINT="${CONNECTOFORMER_CHECKPOINT:?Set the fixed Connectoformer checkpoint}"
MLP_CHECKPOINT="${MLP_CHECKPOINT:?Set the matched 79-D MLP checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:?Set OUTPUT_DIR explicitly}"

mkdir -p "$OUTPUT_DIR"

COMMAND=(
  "$PYTHON" -u "$ANALYSIS_SCRIPT"
  --repo-dir "$REPO_DIR"
  --pair-scores "$PAIR_SCORES"
  --pair-summary "$PAIR_SUMMARY"
  --connectoformer-checkpoint "$CONNECTOFORMER_CHECKPOINT"
  --mlp-checkpoint "$MLP_CHECKPOINT"
  --output-dir "$OUTPUT_DIR"
)

MANIFEST="$OUTPUT_DIR/job_manifest.txt"
{
  echo "analysis=matched architecture comparison within exact type pairs"
  echo "optimization=none"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "analysis_script=$ANALYSIS_SCRIPT"
  echo "analysis_script_sha256=$(sha256sum "$ANALYSIS_SCRIPT" | awk '{print $1}')"
  echo "pair_scores=$PAIR_SCORES"
  echo "pair_scores_sha256=$(sha256sum "$PAIR_SCORES" | awk '{print $1}')"
  echo "pair_summary=$PAIR_SUMMARY"
  echo "pair_summary_sha256=$(sha256sum "$PAIR_SUMMARY" | awk '{print $1}')"
  echo "connectoformer_checkpoint=$CONNECTOFORMER_CHECKPOINT"
  echo "connectoformer_checkpoint_sha256=$(sha256sum "$CONNECTOFORMER_CHECKPOINT" | awk '{print $1}')"
  echo "mlp_checkpoint=$MLP_CHECKPOINT"
  echo "mlp_checkpoint_sha256=$(sha256sum "$MLP_CHECKPOINT" | awk '{print $1}')"
  printf "command="
  printf "%q " "${COMMAND[@]}"
  printf "\n"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$MANIFEST"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

export WANDB_MODE=disabled

"${COMMAND[@]}"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
