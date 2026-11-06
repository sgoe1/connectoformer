#!/bin/bash
# Local (non-Slurm) runner. Run from the repository root or set REPO_DIR;
# PYTHON selects the interpreter (default: python on PATH).
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(pwd)}"
PYTHON="${PYTHON:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_rebuttal_celegans_soft_geometry_v1}"
LOG_DIR="${LOG_DIR:-$OUTPUT_ROOT}"

mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"
cd "$REPO_DIR"

exec "$PYTHON" -u scripts/celegans_soft_geometry_transfer.py \
  --repo-dir "$REPO_DIR" \
  --artifact-root "${ARTIFACT_ROOT:-$REPO_DIR}" \
  --source-result-root \
    "${SOURCE_RESULT_ROOT:-$REPO_DIR/results/neurips_rebuttal_celegans_v1}" \
  --data-dir "${DATA_DIR:-${CONNECTOFORMER_CELEGANS_DIR:-$REPO_DIR/data/celegans_witvliet}}" \
  --output-root "$OUTPUT_ROOT" \
  --device cpu \
  --n-workers "${N_WORKERS:-4}"
