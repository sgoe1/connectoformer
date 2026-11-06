#!/bin/bash
#
# Camera-ready three-split study (paper Tables 1-2): one arm per array task.
#
# Arms are fixed indices into configs/camera_ready_table2_sweep.py
# (10 recipes x [20 Random + 5 Region + 5 Ball] = 300 arms, 0-299).
# Each arm writes <STUDY_ROOT>/<arm name>/{identity.json,latest.pt,best.pt,
# scores.npz,endpoint.json}; frozen panels go to <STUDY_ROOT>/panels/.
#
# Preemption, time limits and node failures are recovered by resubmitting
# the same arm: the runner resumes from a validated latest.pt (optimizer,
# scheduler, selection history and all RNG state), resumes scoring only if
# training already finished, and does nothing if endpoint.json exists. It
# does not retry OOM, non-finite values or checkpoint/contract mismatches;
# inspect those instead of resubmitting.
#
# Usage (from the repository root):
#   mkdir -p slurm_logs
#   # Optional: freeze all 30 panels first (arms 0-29 cover every panel once):
#   STUDY_ROOT=results/camera_ready PREPARE_ONLY=1 \
#       sbatch --array=0-29 scripts/run_camera_ready_study.slurm
#   # Full study:
#   STUDY_ROOT=results/camera_ready sbatch --array=0-299%20 scripts/run_camera_ready_study.slurm
#   # Then:
#   python scripts/aggregate_camera_ready_table2.py --root results/camera_ready
#
# Transformer arms need a BF16-capable GPU (A100/H100); the longest arms take
# close to 24 h. MLP arms finish in well under an hour. Add your cluster's
# --account/--partition on the sbatch command line.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=192GB
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --job-name=camera_ready_study
#SBATCH --output=slurm_logs/camera_ready_study_%A_%a.out
#SBATCH --error=slurm_logs/camera_ready_study_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

STUDY_ROOT="${STUDY_ROOT:-results/camera_ready}"

echo '=========================================='
echo "Camera-ready study — arm $SLURM_ARRAY_TASK_ID"
echo '=========================================='
echo "Job ID: ${SLURM_ARRAY_JOB_ID:-}, Task: $SLURM_ARRAY_TASK_ID, Restart: ${SLURM_RESTART_COUNT:-0}"
echo "Node: ${SLURM_NODELIST:-$(hostname)}"
echo "Repository: $REPO_DIR ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "Study root: $STUDY_ROOT"
echo "Start: $(date)"
echo ''

"$PYTHON" -u scripts/run_camera_ready_study.py \
  --root "$STUDY_ROOT" \
  --arm "$SLURM_ARRAY_TASK_ID" \
  ${PREPARE_ONLY:+--prepare-only}

echo ''
echo "Completed: $(date)"
