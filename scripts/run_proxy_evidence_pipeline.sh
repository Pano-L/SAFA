#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-./data}"
PROXY_DIR="${PROXY_DIR:-./outputs/proxy_factors}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/proxy_evidence}"
DATASETS="${DATASETS:-serendipity2018 SerenLens_Books SerenLens_Movies}"
RECENT_K="${RECENT_K:-20}"
TOPK_SIMILARITY="${TOPK_SIMILARITY:-3}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/proxy_evidence_$(date +%Y%m%d_%H%M%S).log"
export PYTHONUNBUFFERED=1
IFS=' ' read -r -a DATASET_ARGS <<< "$DATASETS"

echo "Proxy evidence pipeline"
echo "DATA_ROOT=$DATA_ROOT"
echo "PROXY_DIR=$PROXY_DIR"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "DATASETS=$DATASETS"
echo "RECENT_K=$RECENT_K"
echo "TOPK_SIMILARITY=$TOPK_SIMILARITY"
echo "LOG_FILE=$LOG_FILE"

python -u -m src.proxy_factors.compute_proxy_evidence \
  --data_root "$DATA_ROOT" \
  --proxy_dir "$PROXY_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --datasets "${DATASET_ARGS[@]}" \
  --recent_k "$RECENT_K" \
  --topk_similarity "$TOPK_SIMILARITY" \
  2>&1 | tee -a "$LOG_FILE"

echo
echo "Done. Outputs:"
echo "  $OUTPUT_DIR/serendipity2018_answers_proxy_evidence.csv"
echo "  $OUTPUT_DIR/SerenLens_Books_proxy_evidence.csv"
echo "  $OUTPUT_DIR/SerenLens_Movies_proxy_evidence.csv"
