#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_MODEL="${1:-microsoft/TRELLIS.2-4B}"
OUTPUT_DIR="${2:-${REPO_ROOT}/artifacts/trellis2-int8-bundle}"

cd "${REPO_ROOT}"

python -m pip install torchao huggingface_hub safetensors
python tools/export_selective_int8_bundle.py --source "${SOURCE_MODEL}" --output "${OUTPUT_DIR}"

echo
echo "Selective INT8 bundle written to: ${OUTPUT_DIR}"
