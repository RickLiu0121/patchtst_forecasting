#!/bin/bash
# Week 1: Run AutoARIMA baseline across all look-back windows
# Usage: bash scripts/week1_arima.sh

set -e
echo "==============================="
echo "Week 1 — AutoARIMA Baseline"
echo "==============================="

LOOKBACKS=(24 48 96 192 336 512)
HORIZON=96
DATASET=${1:-"cluster"}   # pass 'ett' as arg to use ETT fallback

# Step 0: preprocess data if not already done
if [ ! -f "data/processed/test_X_L96_T96.npy" ]; then
    echo "[Step 0] Preprocessing data ..."
    python src/data_loader.py --dataset $DATASET
fi

for L in "${LOOKBACKS[@]}"; do
    echo ""
    echo "--- AutoARIMA  L=$L  T=$HORIZON ---"
    python src/models/arima_model.py --lookback $L --horizon $HORIZON --dataset $DATASET
done

echo ""
echo "==============================="
echo "Week 1 complete!"
echo "Results: results/logs/arima.csv"
echo "==============================="
