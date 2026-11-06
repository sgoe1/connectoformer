#!/bin/bash
#
# Male CNS pipeline runner — verifies the downloaded neuPrint dataset and
# (optionally) runs zero-shot transfer of a FlyWire-trained Connectoformer
# checkpoint onto the male-cns:v0.9 dataset.
#
# Each step is gated by an ENABLE_* flag in configs/malecns_config.py. The
# default config has only Verify + Sanity enabled. Enable zero-shot with
# ENABLE_ZERO_SHOT=1 and pass a FlyWire checkpoint via CHECKPOINT=...
#
# The dataset root is configs/malecns_config.py's DATA_DIR, which defaults to
# CONNECTOFORMER_MALECNS_DIR (or data/malecns_data); MALECNS_DATA_DIR
# overrides it for a single run.
#
# Examples:
#   # Default config:
#   sbatch scripts/run_malecns_pipeline.slurm
#
#   # Point at a different (e.g. small smoke-test) dataset export:
#   sbatch --export=ALL,MALECNS_DATA_DIR=data/malecns_smoke \
#       scripts/run_malecns_pipeline.slurm
#
#   # Custom config file:
#   sbatch --export=ALL,MALECNS_CONFIG=path/to/my_malecns_config.py \
#       scripts/run_malecns_pipeline.slurm
#
#   # Custom checkpoint for zero-shot:
#   sbatch --export=ALL,ENABLE_ZERO_SHOT=1,CHECKPOINT=results/12345_run/best.pt \
#       scripts/run_malecns_pipeline.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=malecns_pipe
#SBATCH --output=slurm_logs/malecns_pipe_%j.out
#SBATCH --error=slurm_logs/malecns_pipe_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CONFIG="${MALECNS_CONFIG:-configs/malecns_config.py}"

echo "=========================================="
echo "Male CNS pipeline"
echo "=========================================="
echo "Job ID:     ${SLURM_JOB_ID:-}"
echo "Node:       ${SLURM_NODELIST:-$(hostname)}"
echo "Start:      $(date)"
echo "Config:     $CONFIG"
echo ""

"$PYTHON" -u -m eval.malecns.pipeline --config "$CONFIG"

echo ""
echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="
