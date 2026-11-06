#!/bin/bash
#
# Download a neuPrint dataset and convert it to the flywire-style layout.
# CPU-only job (the slow part is HTTP roundtrips to neuprint.janelia.org, not
# compute), so no --gres=gpu request and no GPU constraint.
#
# Auth: token is read from ~/.neuprint_token (chmod 600). The file should
# contain a single line:
#     export NEUPRINT_APPLICATION_CREDENTIALS='eyJ...'
# One-time setup:
#     touch ~/.neuprint_token && chmod 600 ~/.neuprint_token
#     # then edit and paste your token in the export line above
#
# Putting the token on the sbatch command line is avoided on purpose --
# command-line env vars get logged in slurm's accounting/job history.
#
# Optional overrides (defaults target MaleCNS v0.9):
#   NEUPRINT_DATASET    -- e.g. "hemibrain:v1.2.1" (default: "male-cns:v0.9")
#   NEUPRINT_OUTPUT_DIR -- output dir; default $CONNECTOFORMER_MALECNS_DIR,
#                          else data/malecns_data in the repository
#   NEUPRINT_MAX_NEURONS-- cap for smoke testing (default: unlimited)
#   NEUPRINT_RESUME     -- "1" to add --skip-existing (resume an aborted run)
#   NEUPRINT_FETCH_SYNAPSES -- "1" to enable Step 6: per-synapse positions
#                              (heavy, ~8-24h on top of connectivity fetch).
#                              Existing caches make this purely additive --
#                              connectivity + SWCs are skipped automatically.
#
# Examples:
#   # MaleCNS smoke test (10 neurons, ~30s):
#   sbatch --export=ALL,NEUPRINT_MAX_NEURONS=10,\
# NEUPRINT_OUTPUT_DIR=data/malecns_smoke \
#          scripts/run_neuprint_fetch.slurm
#
#   # Resume an interrupted MaleCNS run:
#   sbatch --export=ALL,NEUPRINT_RESUME=1 scripts/run_neuprint_fetch.slurm
#
#   # Hemibrain instead:
#   sbatch --export=ALL,NEUPRINT_DATASET=hemibrain:v1.2.1,\
# NEUPRINT_OUTPUT_DIR=data/hemibrain_data \
#          scripts/run_neuprint_fetch.slurm
#
# Requires neuprint-python, pandas and tqdm in the active environment
# (pip install neuprint-python).
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=192GB
#SBATCH --job-name=neuprint_fetch
#SBATCH --output=slurm_logs/neuprint_%j.out
#SBATCH --error=slurm_logs/neuprint_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

# Load token from ~/.neuprint_token (chmod 600). Allow pre-set env var to
# override (useful for one-off interactive testing).
TOKEN_FILE="${HOME}/.neuprint_token"
if [ -z "${NEUPRINT_APPLICATION_CREDENTIALS:-}" ] && [ -f "${TOKEN_FILE}" ]; then
    # shellcheck disable=SC1090
    source "${TOKEN_FILE}"
fi

# Defaults — override by exporting before sbatch (see header).
DATASET="${NEUPRINT_DATASET:-male-cns:v0.9}"
OUTPUT_DIR="${NEUPRINT_OUTPUT_DIR:-${CONNECTOFORMER_MALECNS_DIR:-data/malecns_data}}"

EXTRA_ARGS=""
if [ -n "${NEUPRINT_MAX_NEURONS:-}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --max-neurons ${NEUPRINT_MAX_NEURONS}"
fi
if [ "${NEUPRINT_RESUME:-}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --skip-existing"
fi
if [ "${NEUPRINT_FETCH_SYNAPSES:-}" = "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --fetch-synapses"
fi

echo "=========================================="
echo "neuPrint dataset fetch"
echo "=========================================="
echo "Job ID:     ${SLURM_JOB_ID:-}"
echo "Node:       ${SLURM_NODELIST:-$(hostname)}"
echo "Start:      $(date)"
echo "Dataset:    ${DATASET}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Extra args: ${EXTRA_ARGS:-(none)}"
echo "Token set:  $([ -n "${NEUPRINT_APPLICATION_CREDENTIALS:-}" ] && echo yes || echo NO)"
echo ""

if [ -z "${NEUPRINT_APPLICATION_CREDENTIALS:-}" ]; then
    echo "ERROR: no neuPrint token found."
    echo "  Expected ${TOKEN_FILE} containing:"
    echo "      export NEUPRINT_APPLICATION_CREDENTIALS='eyJ...'"
    echo "  See header of this script for setup instructions."
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

export NEUPRINT_APPLICATION_CREDENTIALS

"$PYTHON" -u scripts/fetch_neuprint_dataset.py \
    --dataset "${DATASET}" \
    --output-dir "${OUTPUT_DIR}" \
    ${EXTRA_ARGS}

echo ""
echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="
