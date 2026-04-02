#!/bin/bash
# Week 3: Train PatchTST across all look-back windows
# Usage:
#   bash scripts/week3_patchtst.sh            # train from scratch
#   bash scripts/week3_patchtst.sh pretrained # start from IBM checkpoint

set -e
echo "==============================="
echo "Week 3 — PatchTST"
echo "==============================="

LOOKBACKS=(24 48 96 192 336 512)
HORIZON=96
EPOCHS=50
PRETRAINED_FLAG=""
if [ "$1" == "pretrained" ]; then
    PRETRAINED_FLAG="--pretrained"
    echo "Using IBM granite checkpoint as starting point"
fi

for L in "${LOOKBACKS[@]}"; do
    echo ""
    echo "--- PatchTST  L=$L  T=$HORIZON ---"
    python src/models/patchtst_model.py \
        --lookback $L \
        --horizon $HORIZON \
        --patch_len 16 \
        --stride 8 \
        --epochs $EPOCHS \
        $PRETRAINED_FLAG
done

echo ""
echo "==============================="
echo "Week 3 complete!"
echo "Results: results/logs/patchtst.csv"
echo "==============================="
