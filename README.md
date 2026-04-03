# ECE 657D — Patch-based Transformer vs LSTM on Cluster Telemetry
**Rick Liu · 20885307 · University of Waterloo · Winter 2026**

> **Research Question:** Can PatchTST outperform LSTMs and ARIMA on data center CPU/memory forecasting, and at what look-back lengths do attention-based models excel vs. struggle?

---

## Project structure

```
patchtst-cluster-forecasting/
├── data/
│   ├── raw/          # Download Google Cluster Traces here (never commit)
│   └── processed/    # Preprocessed NumPy arrays
├── src/
│   ├── data_loader.py      # Dataset download + preprocessing
│   ├── models/
│   │   ├── arima_model.py  # Week 1 — AutoARIMA baseline
│   │   ├── lstm_model.py   # Week 2 — LSTM baseline
│   │   └── patchtst_model.py # Week 3 — PatchTST model
│   ├── train.py            # Unified training entry point
│   ├── evaluate.py         # MSE/MAE metrics + crossover analysis
│   └── utils.py            # Shared helpers (scaling, plotting, seeding)
├── scripts/
│   ├── week1_arima.sh
│   ├── week2_lstm.sh
│   ├── week3_patchtst.sh
│   └── week4_ablation.sh   # Week 4 — look-back window sweep
├── notebooks/
│   └── exploration.ipynb   # EDA on the cluster traces
├── results/
│   ├── figures/            # Saved plots
│   └── logs/               # CSV logs of all runs
└── requirements.txt
```
0,0,2,94591244395,3,1,200,0,144,168846390496,"{'cpus': 0.020660400390625, 'memory': 0.014434814453125}",[],2,fn8Ve4..=,Hzsv/gF..=,YCuhYrn..=,[],1.0,0.0,274800000000,275100000000,"{'cpus': 0.00466156005859375, 'memory': 0.00592041015625}","{'cpus': 0.01190185546875, 'memory': 0.0059356689453125}","{'cpus': 0.0043487548828125, 'memory': None}",0.014434814453125,0.0004148483276367,,,1.0,"[0.00314331 0.00381088 0.00401306 0.00415039 0.00432587 0.00449371
 0.00463104 0.00478363 0.00498962 0.00530243 0.01194763]","[0.00535583 0.00541687 0.00548553 0.00554657 0.00563812 0.00590515
 0.00687408 0.00946045 0.0113678 ]",7,FAIL,1

---

## Weekly plan

### Week 1 (Mar 3–7) — AutoARIMA baseline
```bash
pip install -r requirements.txt
python src/data_loader.py          # downloads + preprocesses data
bash scripts/week1_arima.sh        # runs AutoARIMA, saves results/logs/arima.csv
```

### Week 2 (Mar 10–14) — LSTM baseline
```bash
bash scripts/week2_lstm.sh         # trains LSTM across 6 look-back windows
```

### Week 3 (Mar 17–21) — PatchTST
```bash
bash scripts/week3_patchtst.sh     # trains PatchTST across same windows
```

### Week 4 (Mar 24–28) — Ablation study
```bash
bash scripts/week4_ablation.sh     # full sweep: all models × all windows
python src/evaluate.py --plot      # generates crossover figure
```

### Week 5 (Mar 31–Apr 2) — Analysis & report
- Open `results/figures/crossover.png` — this is your main result figure
- MSE/MAE tables are in `results/logs/summary.csv`
- Write 4-page report

---

## Dataset

**Primary:** [Google Cluster Workload Traces 2019](https://github.com/google/cluster-data/blob/master/ClusterData2019.md)
- ~100k machines, 8-week trace, 5-second resolution
- We use `instance_usage` table: `average_usage.cpus` and `average_usage.memory`

**Fallback 1:** [Alibaba Cluster Trace 2018](https://github.com/alibaba/clusterdata)
**Fallback 2:** ETT datasets (auto-downloaded by `data_loader.py` if needed)

---

## Key hyperparameters (ablation grid)

| Parameter | Values swept |
|-----------|-------------|
| Look-back window L | 24, 48, 96, 192, 336, 512 |
| Prediction horizon T | 96 (fixed) |
| Patch length P | 16 (fixed) |
| Patch stride S | 8 (fixed) |

---

## Success criterion
A **≥5% MSE reduction** of PatchTST over LSTM at the optimal look-back window for CPU utilization forecasting.
