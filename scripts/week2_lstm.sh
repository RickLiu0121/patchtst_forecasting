#!/bin/bash
# Week 2: Train LSTM baseline across all look-back windows
# Usage: bash scripts/week2_lstm.sh

set -e
echo "==============================="
echo "Week 2 — LSTM Baseline"
echo "==============================="

LOOKBACKS=(24 48 96 192 336 512)
HORIZON=96
EPOCHS=50

for L in "${LOOKBACKS[@]}"; do
    echo ""
    echo "--- LSTM  L=$L  T=$HORIZON ---"
    python src/models/lstm_model.py \
        --lookback $L \
        --horizon $HORIZON \
        --epochs $EPOCHS \
        --hidden 128 \
        --layers 2
done

echo ""
echo "==============================="
echo "Week 2 complete!"
echo "Results: results/logs/lstm.csv"
echo "==============================="
