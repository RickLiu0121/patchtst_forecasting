#!/bin/bash
# Week 4: Full ablation — run all models × all look-back windows, then plot
# Usage: bash scripts/week4_ablation.sh

set -e
echo "==============================="
echo "Week 4 — Ablation Study"
echo "==============================="

echo ""
echo "[1/3] Running AutoARIMA ..."
bash scripts/week1_arima.sh

echo ""
echo "[2/3] Running LSTM ..."
bash scripts/week2_lstm.sh

echo ""
echo "[3/3] Running PatchTST ..."
bash scripts/week3_patchtst.sh

echo ""
echo "[analysis] Generating crossover plots ..."
python src/evaluate.py --plot

echo ""
echo "==============================="
echo "Week 4 complete!"
echo "Main figure: results/figures/crossover_cpu_util.png"
echo "Summary:     results/logs/summary.csv"
echo "==============================="
