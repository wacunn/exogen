#!/usr/bin/env bash
# End-to-end reproducible training & causal verification pipeline for EXO-GEN's Inverse Encoder:
#   Stage 1 (Set 1): Render 45k anchor dataset + train initial 224x224 `HybridEncoderV2`
#   Stage 2 (Set 2): Stream multi-factor shards + continual experience-replay (`~495k` faces)
#   Stage 3 (Set 3): Stream 320x320 High-LOD (1024px PBR) shards + train `HybridEncoderV2Foveal`
#   Stage 4 (Eval) : Unseen High-LOD per-dimension R^2 audit + Cycles causal counterfactual verification
#
# Usage:
#   bash scripts/reproduce_set3_pipeline.sh
#
# Optional environment overrides (e.g., for a faster pilot run):
#   ANCHOR_N=45000 SET2_ROUNDS=80 SET3_NEW_HIGHLOD=80000 SET3_ROUNDS=36 WORKERS=4 bash scripts/reproduce_set3_pipeline.sh

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS="${WORKERS:-4}"
ANCHOR_N="${ANCHOR_N:-45000}"
VAL320_N="${VAL320_N:-2500}"
SET1_EPOCHS="${SET1_EPOCHS:-26}"
SET2_TARGET_STREAM="${SET2_TARGET_STREAM:-450000}"
SET2_ROUNDS="${SET2_ROUNDS:-80}"
SET3_NEW_HIGHLOD="${SET3_NEW_HIGHLOD:-80000}"
SET3_ROUNDS="${SET3_ROUNDS:-36}"

ANCHOR_DIR="${ANCHOR_DIR:-data/train_v04}"
VAL320_DIR="${VAL320_DIR:-data/v3_pipeline/val_320}"
STREAM2_DIR="${STREAM2_DIR:-data/v3_pipeline/stream_shards}"
STREAM3_DIR="${STREAM3_DIR:-data/v3_pipeline/set3_highlod_shards}"

OUT_SET1="${OUT_SET1:-models/inverse_set1}"
OUT_SET2="${OUT_SET2:-models/inverse_continual}"
OUT_SET3="${OUT_SET3:-models/inverse_set3}"

mkdir -p models/inverse

echo "=== [1/5] Rendering Anchor Dataset (${ANCHOR_N} @ 224px) & Disjoint Unseen High-LOD Holdout (${VAL320_N} @ 320px, 1024px PBR) ==="
"${PYTHON_BIN}" scripts/make_dataset.py \
  --out "${ANCHOR_DIR}" --n "${ANCHOR_N}" --seed "exogen_v04_anchor" \
  --size 224 --engine EEVEE --samples 6 --texture-size 512 --fast --format jpg --workers "${WORKERS}"

"${PYTHON_BIN}" scripts/make_dataset.py \
  --out "${VAL320_DIR}" --n "${VAL320_N}" --seed "exogen_val320_unseen" \
  --size 320 --engine EEVEE --samples 10 --texture-size 1024 --format jpg --jpeg-quality 96 --workers "${WORKERS}"

echo "=== [2/5] Stage 1 (Set 1): Training Initial 224x224 HybridEncoderV2 (${SET1_EPOCHS} epochs) ==="
"${PYTHON_BIN}" scripts/train_inverse.py \
  --data "${ANCHOR_DIR}" --out "${OUT_SET1}" --arch base --epochs "${SET1_EPOCHS}" --batch 128
cp -f "${OUT_SET1}/encoder.pt" models/inverse/encoder_v2_40k.pt

echo "=== [3/5] Stage 2 (Set 2): Streaming Multi-Factor Shards + Continual Replay (${SET2_ROUNDS} rounds) ==="
SET2_TARGET_CUM=$((ANCHOR_N + SET2_TARGET_STREAM))
"${PYTHON_BIN}" scripts/adhoc_producer.py \
  --stream-dir "${STREAM2_DIR}" --shard-size 4000 --base-existing "${ANCHOR_N}" --target-total "${SET2_TARGET_CUM}" \
  --size 224 --workers "${WORKERS}" &
PROD2_PID=$!
trap 'kill "${PROD2_PID}" 2>/dev/null || true' EXIT

"${PYTHON_BIN}" scripts/train_continual_v2.py \
  --anchor-data "${ANCHOR_DIR}" --stream-dir "${STREAM2_DIR}" --indep-val-dir "${VAL320_DIR}" \
  --init-ckpt models/inverse/encoder_v2_40k.pt --out "${OUT_SET2}" --rounds "${SET2_ROUNDS}"
kill "${PROD2_PID}" 2>/dev/null || true
wait "${PROD2_PID}" 2>/dev/null || true
cp -f "${OUT_SET2}/encoder.pt" models/inverse/encoder_v2_495k.pt

echo "=== [4/5] Stage 3 (Set 3): Streaming 1024px High-LOD 320x320 Shards + Dual-Scale Foveal Training (${SET3_ROUNDS} rounds) ==="
"${PYTHON_BIN}" scripts/adhoc_highlod_set3.py \
  --stream-dir "${STREAM3_DIR}" --shard-size 2000 --target-new "${SET3_NEW_HIGHLOD}" \
  --size 320 --texture-size 1024 --samples 10 --workers "${WORKERS}" &
PROD3_PID=$!
trap 'kill "${PROD3_PID}" 2>/dev/null || true' EXIT

"${PYTHON_BIN}" scripts/train_set3_highlod.py \
  --anchor-data "${ANCHOR_DIR}" --prev-stream-dir "${STREAM2_DIR}" --highlod-stream-dir "${STREAM3_DIR}" \
  --val-320-dir "${VAL320_DIR}" --set1-ckpt models/inverse/encoder_v2_40k.pt --set2-ckpt models/inverse/encoder_v2_495k.pt \
  --out "${OUT_SET3}" --save-set3 models/inverse/encoder_v2_set3.pt --promote-default models/inverse/encoder.pt \
  --rounds "${SET3_ROUNDS}" --round-samples 12000 --batch 80 --size 320
kill "${PROD3_PID}" 2>/dev/null || true
wait "${PROD3_PID}" 2>/dev/null || true
trap - EXIT

echo "=== [5/5] Unseen Per-Dimension R^2 Evaluation & Cycles Causal Counterfactual Verification ==="
"${PYTHON_BIN}" scripts/evaluate_inversion.py \
  --model models/inverse/encoder.pt --data "${VAL320_DIR}" \
  --demo-sheet models/inversion_demo_sheet.png --out "${OUT_SET3}/eval_repro"

"${PYTHON_BIN}" scripts/causal_reconstruct.py \
  --model models/inverse/encoder.pt --verify-unseen 12 --showcase-subjects 3 \
  --showcase-out docs/causal_counterfactual_demo.jpg \
  --turntable-out docs/causal_turntable.gif \
  --metrics-out models/inverse/causal_counterfactual_metrics.json \
  --engine CYCLES --samples 20 --render-size 300 --texture-size 1024
