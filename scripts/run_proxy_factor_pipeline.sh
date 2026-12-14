#!/usr/bin/env bash
set -euo pipefail

# Full LightGCN + proxy-factor pipeline for:
#   data/serendipity-sac2018/answers_with_seren_label.csv
#   data/serendipity-sac2018/training.csv
#   data/SerenLens/SerenLens_Books.csv
#   data/SerenLens/SerenLens_Movies.csv

DATA_ROOT="${DATA_ROOT:-./data}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/proxy_factors}"
TRAIN_LIGHTGCN="${TRAIN_LIGHTGCN:-true}"
COMPUTE_PROXY_FACTORS="${COMPUTE_PROXY_FACTORS:-true}"
RECALIBRATE_PROXY_FACTORS="${RECALIBRATE_PROXY_FACTORS:-true}"
EMBEDDING_METHOD="${EMBEDDING_METHOD:-precomputed}"
DATASETS="${DATASETS:-serendipity2018 SerenLens_Books SerenLens_Movies}"
EMBEDDING_DIM="${EMBEDDING_DIM:-64}"
LIGHTGCN_LAYERS="${LIGHTGCN_LAYERS:-3}"
LIGHTGCN_EPOCHS="${LIGHTGCN_EPOCHS:-50}"
LIGHTGCN_BATCH_SIZE="${LIGHTGCN_BATCH_SIZE:-4096}"
LIGHTGCN_LR="${LIGHTGCN_LR:-0.001}"
LIGHTGCN_REG="${LIGHTGCN_REG:-0.0001}"
LIGHTGCN_MIN_RATING="${LIGHTGCN_MIN_RATING:-0.0}"
LIGHTGCN_DEVICE="${LIGHTGCN_DEVICE:-cuda}"
LIGHTGCN_RESUME="${LIGHTGCN_RESUME:-false}"
LIGHTGCN_RESUME_CHECKPOINT="${LIGHTGCN_RESUME_CHECKPOINT:-}"
LIGHTGCN_RESTORE_RNG_STATE="${LIGHTGCN_RESTORE_RNG_STATE:-false}"
LIGHTGCN_EARLY_STOP_PATIENCE="${LIGHTGCN_EARLY_STOP_PATIENCE:-5}"
LIGHTGCN_EARLY_STOP_MIN_DELTA="${LIGHTGCN_EARLY_STOP_MIN_DELTA:-0.0001}"
LIGHTGCN_CHECKPOINT_INTERVAL="${LIGHTGCN_CHECKPOINT_INTERVAL:-3}"
RECENT_K="${RECENT_K:-20}"
DIVERSITY_TEMPERATURE="${DIVERSITY_TEMPERATURE:-0.01}"
ROBUST_LOWER_QUANTILE="${ROBUST_LOWER_QUANTILE:-0.01}"
ROBUST_UPPER_QUANTILE="${ROBUST_UPPER_QUANTILE:-0.99}"
ITEM_BOUND_SAMPLE_SIZE="${ITEM_BOUND_SAMPLE_SIZE:-1000}"
MIN_POSITIVE_RATING="${MIN_POSITIVE_RATING:-4.0}"
SEED="${SEED:-42}"

mkdir -p "$OUTPUT_DIR"
LOG_FILE="$OUTPUT_DIR/proxy_factor_pipeline_$(date +%Y%m%d_%H%M%S).log"
export PYTHONUNBUFFERED=1
IFS=' ' read -r -a DATASET_ARGS <<< "$DATASETS"

echo "Proxy factor pipeline"
echo "DATA_ROOT=$DATA_ROOT"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "TRAIN_LIGHTGCN=$TRAIN_LIGHTGCN"
echo "COMPUTE_PROXY_FACTORS=$COMPUTE_PROXY_FACTORS"
echo "RECALIBRATE_PROXY_FACTORS=$RECALIBRATE_PROXY_FACTORS"
echo "EMBEDDING_METHOD=$EMBEDDING_METHOD"
echo "DATASETS=$DATASETS"
echo "LIGHTGCN_EPOCHS=$LIGHTGCN_EPOCHS"
echo "LIGHTGCN_BATCH_SIZE=$LIGHTGCN_BATCH_SIZE"
echo "LIGHTGCN_RESUME=$LIGHTGCN_RESUME"
echo "LIGHTGCN_RESUME_CHECKPOINT=$LIGHTGCN_RESUME_CHECKPOINT"
echo "LIGHTGCN_RESTORE_RNG_STATE=$LIGHTGCN_RESTORE_RNG_STATE"
echo "LIGHTGCN_EARLY_STOP_PATIENCE=$LIGHTGCN_EARLY_STOP_PATIENCE"
echo "LIGHTGCN_EARLY_STOP_MIN_DELTA=$LIGHTGCN_EARLY_STOP_MIN_DELTA"
echo "LIGHTGCN_CHECKPOINT_INTERVAL=$LIGHTGCN_CHECKPOINT_INTERVAL"
echo "RECENT_K=$RECENT_K"
echo "DIVERSITY_TEMPERATURE=$DIVERSITY_TEMPERATURE"
echo "ROBUST_LOWER_QUANTILE=$ROBUST_LOWER_QUANTILE"
echo "ROBUST_UPPER_QUANTILE=$ROBUST_UPPER_QUANTILE"
echo "LOG_FILE=$LOG_FILE"

if [[ "$TRAIN_LIGHTGCN" == "true" ]]; then
  echo
  echo "Step 1/3: train LightGCN embeddings"
  LIGHTGCN_RESUME_ARGS=()
  if [[ "$LIGHTGCN_RESUME" == "true" ]]; then
    LIGHTGCN_RESUME_ARGS+=(--resume)
  fi
  if [[ -n "$LIGHTGCN_RESUME_CHECKPOINT" ]]; then
    LIGHTGCN_RESUME_ARGS+=(--resume_checkpoint "$LIGHTGCN_RESUME_CHECKPOINT")
  fi
  if [[ "$LIGHTGCN_RESTORE_RNG_STATE" == "true" ]]; then
    LIGHTGCN_RESUME_ARGS+=(--restore_rng_state)
  fi
  python -u -m src.proxy_factors.train_lightgcn \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR/lightgcn" \
    --datasets "${DATASET_ARGS[@]}" \
    --embedding_dim "$EMBEDDING_DIM" \
    --layers "$LIGHTGCN_LAYERS" \
    --epochs "$LIGHTGCN_EPOCHS" \
    --batch_size "$LIGHTGCN_BATCH_SIZE" \
    --learning_rate "$LIGHTGCN_LR" \
    --reg_weight "$LIGHTGCN_REG" \
    --early_stop_patience "$LIGHTGCN_EARLY_STOP_PATIENCE" \
    --early_stop_min_delta "$LIGHTGCN_EARLY_STOP_MIN_DELTA" \
    --checkpoint_interval "$LIGHTGCN_CHECKPOINT_INTERVAL" \
    --min_train_rating "$LIGHTGCN_MIN_RATING" \
    --seed "$SEED" \
    --device "$LIGHTGCN_DEVICE" \
    "${LIGHTGCN_RESUME_ARGS[@]}" \
    2>&1 | tee -a "$LOG_FILE"
else
  echo
  echo "Step 1/3: skip LightGCN training; using existing embeddings"
fi

if [[ "$COMPUTE_PROXY_FACTORS" == "true" ]]; then
  echo
  echo "Step 2/3: compute six proxy factors"
  python -u -m src.proxy_factors.compute_proxy_factors \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --datasets "${DATASET_ARGS[@]}" \
    --embedding_method "$EMBEDDING_METHOD" \
    --embedding_dim "$EMBEDDING_DIM" \
    --recent_k "$RECENT_K" \
    --diversity_temperature "$DIVERSITY_TEMPERATURE" \
    --item_bound_sample_size "$ITEM_BOUND_SAMPLE_SIZE" \
    --min_positive_rating "$MIN_POSITIVE_RATING" \
    --seed "$SEED" \
    2>&1 | tee -a "$LOG_FILE"
else
  echo
  echo "Step 2/3: skip proxy-factor computation; using existing CSV files"
fi

if [[ "$RECALIBRATE_PROXY_FACTORS" == "true" ]]; then
  echo
  echo "Step 3/3: recalibrate diversity, difference, novelty, and unpopularity"
  python -u -m src.proxy_factors.recalibrate_proxy_factors \
    --input_dir "$OUTPUT_DIR" \
    --data_root "$DATA_ROOT" \
    --datasets "${DATASET_ARGS[@]}" \
    --diversity_temperature "$DIVERSITY_TEMPERATURE" \
    --lower_quantile "$ROBUST_LOWER_QUANTILE" \
    --upper_quantile "$ROBUST_UPPER_QUANTILE" \
    --in_place \
    2>&1 | tee -a "$LOG_FILE"
else
  echo
  echo "Step 3/3: skip proxy-factor recalibration"
fi

echo
echo "Done. Outputs:"
echo "  $OUTPUT_DIR/serendipity2018_answers_proxy_factors.csv"
echo "  $OUTPUT_DIR/serendipity2018_training_proxy_factors.csv"
echo "  $OUTPUT_DIR/SerenLens_Books_proxy_factors.csv"
echo "  $OUTPUT_DIR/SerenLens_Movies_proxy_factors.csv"
echo "  $OUTPUT_DIR/proxy_factor_required_fields.json"
echo
echo "LightGCN TensorBoard logs:"
echo "  tensorboard --logdir $OUTPUT_DIR/lightgcn"
