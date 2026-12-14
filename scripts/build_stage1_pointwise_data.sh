#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data}"
PROXY_DIR="${PROXY_DIR:-./outputs/proxy_factors}"
EVIDENCE_DIR="${EVIDENCE_DIR:-./outputs/proxy_evidence}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/stage1_data}"
RECENT_K="${RECENT_K:-20}"
SOFT_LEVEL_SIGMA="${SOFT_LEVEL_SIGMA:-0.16}"
SEED="${SEED:-42}"
CHUNKSIZE="${CHUNKSIZE:-500000}"
ALLOW_UNCALIBRATED="${ALLOW_UNCALIBRATED:-false}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/build_pointwise_$(date +%Y%m%d_%H%M%S).log"
export PYTHONUNBUFFERED=1

echo "Stage1 pointwise data builder"
echo "DATA_ROOT=$DATA_ROOT"
echo "PROXY_DIR=$PROXY_DIR"
echo "EVIDENCE_DIR=$EVIDENCE_DIR"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "RECENT_K=$RECENT_K"
echo "SOFT_LEVEL_SIGMA=$SOFT_LEVEL_SIGMA"
echo "SEED=$SEED"
echo "CHUNKSIZE=$CHUNKSIZE"
echo "ALLOW_UNCALIBRATED=$ALLOW_UNCALIBRATED"
echo "LOG_FILE=$LOG_FILE"

EXTRA_ARGS=()
if [[ "$ALLOW_UNCALIBRATED" == "true" ]]; then
  EXTRA_ARGS+=(--allow_uncalibrated)
fi

python -u -m src.safr_stage1.build_pointwise_data \
  --data_root "$DATA_ROOT" \
  --proxy_dir "$PROXY_DIR" \
  --evidence_dir "$EVIDENCE_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --recent_k "$RECENT_K" \
  --soft_level_sigma "$SOFT_LEVEL_SIGMA" \
  --seed "$SEED" \
  --chunksize "$CHUNKSIZE" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOG_FILE"

echo
echo "Done. Outputs:"
echo "  $OUTPUT_DIR/train.jsonl"
echo "  $OUTPUT_DIR/validation.jsonl"
echo "  $OUTPUT_DIR/test.jsonl"
echo "  $OUTPUT_DIR/split_manifest.json"
echo "  $OUTPUT_DIR/data_statistics.json"
echo "  $OUTPUT_DIR/sample_index.json"
