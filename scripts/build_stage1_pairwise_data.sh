#!/usr/bin/env bash
set -euo pipefail

POINTWISE_DIR="${POINTWISE_DIR:-./outputs/stage1_data}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/stage1_data}"
MARGIN_QUANTILE="${MARGIN_QUANTILE:-0.75}"
MIN_MARGIN="${MIN_MARGIN:-0.20}"
MAX_MARGIN_SAMPLES_PER_USER="${MAX_MARGIN_SAMPLES_PER_USER:-200}"
MAX_PAIRS_PER_USER_FACTOR="${MAX_PAIRS_PER_USER_FACTOR:-20}"
MAX_PAIR_WEIGHT="${MAX_PAIR_WEIGHT:-2.0}"
SEED="${SEED:-42}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/build_pairwise_$(date +%Y%m%d_%H%M%S).log"
export PYTHONUNBUFFERED=1

echo "Stage1 pairwise data builder"
echo "POINTWISE_DIR=$POINTWISE_DIR"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "MARGIN_QUANTILE=$MARGIN_QUANTILE"
echo "MIN_MARGIN=$MIN_MARGIN"
echo "MAX_MARGIN_SAMPLES_PER_USER=$MAX_MARGIN_SAMPLES_PER_USER"
echo "MAX_PAIRS_PER_USER_FACTOR=$MAX_PAIRS_PER_USER_FACTOR"
echo "MAX_PAIR_WEIGHT=$MAX_PAIR_WEIGHT"
echo "SEED=$SEED"
echo "LOG_FILE=$LOG_FILE"

python -u -m src.safr_stage1.build_pairwise_data \
  --pointwise_dir "$POINTWISE_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --margin_quantile "$MARGIN_QUANTILE" \
  --min_margin "$MIN_MARGIN" \
  --max_margin_samples_per_user "$MAX_MARGIN_SAMPLES_PER_USER" \
  --max_pairs_per_user_factor "$MAX_PAIRS_PER_USER_FACTOR" \
  --max_pair_weight "$MAX_PAIR_WEIGHT" \
  --seed "$SEED" \
  2>&1 | tee -a "$LOG_FILE"

echo
echo "Done. Outputs:"
echo "  $OUTPUT_DIR/train_pairs.jsonl"
echo "  $OUTPUT_DIR/validation_pairs.jsonl"
echo "  $OUTPUT_DIR/test_pairs.jsonl"
echo "  $OUTPUT_DIR/pairwise_manifest.json"
