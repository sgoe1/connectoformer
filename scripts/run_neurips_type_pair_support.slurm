#!/bin/bash
#
# CPU-only audit of the existing exact type-pair pair-score artifact.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --mem=32GB
#SBATCH --job-name=neurips_typeaudit
#SBATCH --output=slurm_logs/neurips_typeaudit_%j.out
#SBATCH --error=slurm_logs/neurips_typeaudit_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

PAIR_SCORES="${PAIR_SCORES:?Set PAIR_SCORES to pair_scores.npz}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/results/neurips_type_pair_support_v1}"

mkdir -p "$OUTPUT_DIR"

MANIFEST="$OUTPUT_DIR/job_manifest.txt"
{
  echo "analysis=type_pair_support"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "pair_scores=$PAIR_SCORES"
  echo "pair_scores_sha256=$(sha256sum "$PAIR_SCORES" | awk '{print $1}')"
  echo "started_at=$(date --iso-8601=seconds)"
} > "$MANIFEST"

export WANDB_MODE=disabled

"$PYTHON" -u scripts/audit_neurips_type_pair_support.py \
  --pair-scores "$PAIR_SCORES" \
  --output-dir "$OUTPUT_DIR"

echo "finished_at=$(date --iso-8601=seconds)" >> "$MANIFEST"
