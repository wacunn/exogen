#!/usr/bin/env bash
# Turnkey million-image multi-factor dataset generation + streaming HybridEncoderV2 training on Apple Silicon / CUDA.
# Supports safe Ctrl-C interruption and automatic zero-duplicate resume for both rendering and training.
#
# Usage:
#   bash scripts/run_million_scale.sh [N_IMAGES=1000000] [WORKERS=8] [ARCH=large] [EPOCHS=24]

set -euo pipefail

N_IMAGES="${1:-1000000}"
WORKERS="${2:-8}"
ARCH="${3:-large}"
EPOCHS="${4:-24}"
DATA_DIR="${DATA_DIR:-data/train_1m}"
OUT_DIR="${OUT_DIR:-models/inverse_1m}"
PYTHON_BIN="${PYTHON_BIN:-python}"

echo "=== [1/2] Rendering ${N_IMAGES} multi-factor EXO-GEN specimens (${WORKERS} workers) -> ${DATA_DIR} ==="
"${PYTHON_BIN}" scripts/make_dataset.py \
  --out "${DATA_DIR}" \
  --n "${N_IMAGES}" \
  --seed "exogen_1m" \
  --size 224 \
  --engine EEVEE \
  --samples 6 \
  --texture-size 512 \
  --fast \
  --format jpg \
  --jpeg-quality 94 \
  --workers "${WORKERS}"

RESUME_ARGS=()
if [[ -f "${OUT_DIR}/encoder.pt" ]]; then
  echo "Found existing checkpoint at ${OUT_DIR}/encoder.pt; warm-starting via --resume"
  RESUME_ARGS=(--resume "${OUT_DIR}/encoder.pt")
fi

echo "=== [2/2] Training HybridEncoderV2 (${ARCH}, ${EPOCHS} epochs, streaming) -> ${OUT_DIR} ==="
"${PYTHON_BIN}" scripts/train_inverse.py \
  --data "${DATA_DIR}" \
  --out "${OUT_DIR}" \
  --arch "${ARCH}" \
  --epochs "${EPOCHS}" \
  --batch 128 \
  --lr 4e-4 \
  --stream \
  --num-workers 6 \
  "${RESUME_ARGS[@]}"
