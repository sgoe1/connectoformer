#!/bin/bash
#
# CPU array for paired Transformer/MLP beta-tau and direction analysis.
#
# Pair manifest TSV columns:
#   label transformer_best transformer_latest transformer_completion_evidence
#         mlp_best mlp_completion_evidence
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=192GB
#SBATCH --job-name=neurips_pairpanel
#SBATCH --output=slurm_logs/neurips_pairpanel_%A_%a.out
#SBATCH --error=slurm_logs/neurips_pairpanel_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

PAIR_MANIFEST="${PAIR_MANIFEST:?Set PAIR_MANIFEST to an immutable TSV}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_paired_inference_v1}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit this script as an array}"

LINE="$(sed -n "$((TASK_ID + 1))p" "$PAIR_MANIFEST")"
if [[ -z "$LINE" ]]; then
  echo "No manifest row for zero-based task $TASK_ID" >&2
  exit 2
fi
IFS=$'\t' read -r RUN_LABEL TRANSFORMER_BEST TRANSFORMER_LATEST TRANSFORMER_COMPLETION_EVIDENCE MLP_BEST MLP_COMPLETION_EVIDENCE <<< "$LINE"
for PATH_TO_CHECK in "$TRANSFORMER_BEST" "$TRANSFORMER_LATEST" "$TRANSFORMER_COMPLETION_EVIDENCE" "$MLP_BEST" "$MLP_COMPLETION_EVIDENCE"; do
  [[ -f "$PATH_TO_CHECK" ]] || {
    echo "Missing checkpoint: $PATH_TO_CHECK" >&2
    exit 2
  }
done

OUTPUT_DIR="$OUTPUT_ROOT/$RUN_LABEL"
mkdir -p "$OUTPUT_DIR"

COMMAND=(
  "$PYTHON" -u scripts/neurips_beta_tau_ordering.py
  --transformer-checkpoint "$TRANSFORMER_BEST"
  --transformer-terminal-checkpoint "$TRANSFORMER_LATEST"
  --transformer-completion-evidence "$TRANSFORMER_COMPLETION_EVIDENCE"
  --mlp-checkpoint "$MLP_BEST"
  --mlp-completion-evidence "$MLP_COMPLETION_EVIDENCE"
  --output-dir "$OUTPUT_DIR"
  --n-pairs 32768
  --seed 20260725
)

MANIFEST="$OUTPUT_DIR/job_manifest.txt"
{
  echo "analysis=paired_beta_tau_and_direction"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  echo "slurm_array_task_id=$TASK_ID"
  echo "repo_dir=$REPO_DIR"
  echo "git_head=$(git -C "$REPO_DIR" rev-parse HEAD)"
  echo "pair_manifest=$PAIR_MANIFEST"
  echo "pair_manifest_sha256=$(sha256sum "$PAIR_MANIFEST" | awk '{print $1}')"
  echo "run_label=$RUN_LABEL"
  for KEY_PATH in \
    "transformer_best:$TRANSFORMER_BEST" \
    "transformer_latest:$TRANSFORMER_LATEST" \
    "transformer_completion_evidence:$TRANSFORMER_COMPLETION_EVIDENCE" \
    "mlp_best:$MLP_BEST" \
    "mlp_completion_evidence:$MLP_COMPLETION_EVIDENCE"; do
    KEY="${KEY_PATH%%:*}"
    VALUE="${KEY_PATH#*:}"
    echo "$KEY=$VALUE"
    echo "${KEY}_sha256=$(sha256sum "$VALUE" | awk '{print $1}')"
  done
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
