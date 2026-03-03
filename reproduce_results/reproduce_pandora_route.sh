#!/bin/bash
# =============================================================
# Reproduce PANDORA on route datasets
# -------------------------------------------------------------
# This script runs the route-aware Pandora pipeline on the CSVs
# under data/route_datasets, streams live logs to the terminal,
# and saves the same logs to the results directory.
# =============================================================

set -o pipefail

DATASET_ROOT="${DATASET_ROOT:-data/route_datasets}"
DATASET_FAMILY="${DATASET_FAMILY:-all}"
UNSEEN_CLASS="${UNSEEN_CLASS:-}"
SAVE_DIR="${SAVE_DIR:-results/pandora_route/}"
SCRIPT_PATH="scripts/run_pandora_route.py"

# --- Data loading controls ---
MAX_FILES="${MAX_FILES:-0}"
MAX_ROWS_PER_FILE="${MAX_ROWS_PER_FILE:-0}"
MIN_SAMPLES_PER_CLASS="${MIN_SAMPLES_PER_CLASS:-10}"
PREPARED_DATASET_OUT="${PREPARED_DATASET_OUT:-}"

# --- Training parameters ---
EPOCHS="${EPOCHS:-100}"
TRAIN_EPISODES="${TRAIN_EPISODES:-500}"
VAL_EPISODES="${VAL_EPISODES:-100}"
PATIENCE="${PATIENCE:-15}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
SEED="${SEED:-42}"

# --- Model hyperparameters ---
D_MODEL="${D_MODEL:-64}"
NUM_BLOCKS="${NUM_BLOCKS:-1}"
NUM_EXPERTS="${NUM_EXPERTS:-2}"
DROPOUT_RATE="${DROPOUT_RATE:-0.5}"
N_HEADS="${N_HEADS:-2}"
LR="${LR:-0.0001}"
TRIPLET_LOSS_WEIGHT="${TRIPLET_LOSS_WEIGHT:-0.75}"
QUANTILE_N="${QUANTILE_N:-1000}"

mkdir -p "$SAVE_DIR"
LOG_FILE="$SAVE_DIR/run.log"

echo "============================================================="
echo "Starting PANDORA route-dataset experiment..."
echo "Dataset root: $DATASET_ROOT"
echo "Dataset family: $DATASET_FAMILY"
if [ -n "$UNSEEN_CLASS" ]; then
  echo "Unseen class override: $UNSEEN_CLASS"
else
  echo "Unseen class override: random attack class"
fi
echo "Saving results to: $SAVE_DIR"
echo "Streaming logs to terminal and: $LOG_FILE"
echo "============================================================="

CMD=(
  python -u "$SCRIPT_PATH"
  --dataset_root "$DATASET_ROOT"
  --dataset_family "$DATASET_FAMILY"
  --epochs "$EPOCHS"
  --train_episodes "$TRAIN_EPISODES"
  --val_episodes "$VAL_EPISODES"
  --patience "$PATIENCE"
  --eval_batch_size "$EVAL_BATCH_SIZE"
  --save_dir "$SAVE_DIR"
  --quantile_n "$QUANTILE_N"
  --min_samples_per_class "$MIN_SAMPLES_PER_CLASS"
  --seed "$SEED"
  --d_model "$D_MODEL"
  --num_blocks "$NUM_BLOCKS"
  --num_experts "$NUM_EXPERTS"
  --dropout_rate "$DROPOUT_RATE"
  --n_heads "$N_HEADS"
  --lr "$LR"
  --triplet_loss_weight "$TRIPLET_LOSS_WEIGHT"
)

if [ "$MAX_FILES" -gt 0 ]; then
  CMD+=(--max_files "$MAX_FILES")
fi

if [ "$MAX_ROWS_PER_FILE" -gt 0 ]; then
  CMD+=(--max_rows_per_file "$MAX_ROWS_PER_FILE")
fi

if [ -n "$UNSEEN_CLASS" ]; then
  CMD+=(--unseen_class "$UNSEEN_CLASS")
fi

if [ -n "$PREPARED_DATASET_OUT" ]; then
  CMD+=(--prepared_dataset_out "$PREPARED_DATASET_OUT")
fi

"${CMD[@]}" 2>&1 | tee "$LOG_FILE"
STATUS=${PIPESTATUS[0]}

echo "============================================================="
if [ "$STATUS" -eq 0 ]; then
  echo "PANDORA route experiment completed successfully."
else
  echo "PANDORA route experiment failed with exit code: $STATUS"
fi
echo "Results saved in: $SAVE_DIR"
echo "Run log saved in: $LOG_FILE"
echo "============================================================="

exit "$STATUS"
