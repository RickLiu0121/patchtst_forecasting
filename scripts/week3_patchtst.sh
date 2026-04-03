#!/bin/bash
# Week 3: Train PatchTST (pure PyTorch) across all look-back windows
# Usage:
#   bash scripts/week3_patchtst.sh            # use Kaggle cluster data
#   bash scripts/week3_patchtst.sh ett        # use ETT fallback

set -e
echo "==============================="
echo "Week 3 — PatchTST (PyTorch)"
echo "==============================="

LOOKBACKS=(24 48 96 192 336 512)
HORIZON=96
EPOCHS=50
DATASET=${1:-"cluster"}

# Step 0: preprocess data if not already done
if [ ! -f "data/processed/test_X_L96_T96.npy" ]; then
    echo "[Step 0] Preprocessing data ..."
    python src/data_loader.py --dataset $DATASET
fi

for L in "${LOOKBACKS[@]}"; do
    echo ""
    echo "--- PatchTST  L=$L  T=$HORIZON ---"
    python src/models/patchtst_model.py \
        --lookback $L \
        --horizon $HORIZON \
        --patch_len 16 \
        --stride 8 \
        --epochs $EPOCHS
done

echo ""
echo "==============================="
echo "Week 3 complete!"
echo "Results: results/logs/patchtst.csv"
echo "==============================="
