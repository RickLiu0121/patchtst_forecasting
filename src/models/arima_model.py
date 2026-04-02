"""
models/arima_model.py  —  Week 1
---------------------------------
AutoARIMA baseline.

AutoARIMA automatically selects the best (p, d, q) order by minimising AIC,
so you don't need to hand-tune the ARIMA parameters. It operates univariately,
so we run one model per target channel (cpu_util, mem_util).

Usage (via scripts/week1_arima.sh):
    python src/models/arima_model.py --lookback 96 --horizon 96 --dataset ett
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from pmdarima import auto_arima

# Make sure we can import siblings
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import compute_metrics, save_results


CHANNELS = ["cpu_util", "mem_util"]


def run_arima(lookback: int, horizon: int, dataset: str, max_samples: int = 500):
    """
    Fit AutoARIMA on the training split and evaluate on the test split.

    We use a direct multi-step strategy: fit on the look-back window,
    forecast `horizon` steps, slide the window forward one step, repeat.
    For speed we evaluate on the first `max_samples` test windows only.

    Args:
        lookback:    look-back window size L
        horizon:     forecast horizon T
        dataset:     'cluster' or 'ett' (used to locate processed arrays)
        max_samples: cap on test windows to keep Colab runtime reasonable

    Returns:
        dict with mse_cpu, mae_cpu, mse_mem, mae_mem, elapsed_s
    """
    tag = f"L{lookback}_T{horizon}"
    processed = "data/processed"

    # Load preprocessed arrays
    try:
        test_X = np.load(f"{processed}/test_X_{tag}.npy")   # (N, L, 2)
        test_y = np.load(f"{processed}/test_y_{tag}.npy")   # (N, T, 2)
        train_X = np.load(f"{processed}/train_X_{tag}.npy")
        train_y = np.load(f"{processed}/train_y_{tag}.npy")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Processed data not found for L={lookback}. "
            "Run `python src/data_loader.py` first."
        )

    # Flatten training data: (N, L, 2) → (N*L, 2) then take the last full run
    # ARIMA trains on a single contiguous series (the full training split)
    train_series = np.concatenate([train_X[:, :, :], train_y[:, :, :]], axis=1)
    # Shape: (N, L+T, 2) → take first window's full range as the fitting series
    # (simple approach — fit on the first 2000 points for speed)
    fit_len = min(2000, train_series.shape[0] * train_series.shape[1] // 10)
    fit_data = train_series.reshape(-1, 2)[:fit_len]

    results = {}
    t0 = time.time()

    for ch_idx, ch_name in enumerate(CHANNELS):
        series = fit_data[:, ch_idx]

        print(f"  [AutoARIMA] Fitting on {ch_name} ({len(series)} points) ...")
        model = auto_arima(
            series,
            start_p=1, max_p=5,
            start_q=0, max_q=3,
            d=None,              # auto-detect differencing
            seasonal=False,      # skip seasonal — add if you see clear periodicity
            information_criterion="aic",
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
        print(f"    Best order: {model.order}")

        # Rolling forecast on test windows
        n_eval = min(max_samples, len(test_X))
        preds, trues = [], []

        for i in range(n_eval):
            window = test_X[i, :, ch_idx]   # shape (L,)
            target = test_y[i, :, ch_idx]   # shape (T,)

            # Update model with the current window, then forecast
            model.update(window)
            fc = model.predict(n_periods=horizon)
            preds.append(fc)
            trues.append(target)

        preds = np.array(preds)  # (n_eval, T)
        trues = np.array(trues)

        mse, mae = compute_metrics(preds, trues)
        results[f"mse_{ch_name}"] = mse
        results[f"mae_{ch_name}"] = mae
        print(f"    MSE={mse:.4f}  MAE={mae:.4f}")

    results["elapsed_s"] = time.time() - t0
    results["lookback"] = lookback
    results["horizon"] = horizon
    results["model"] = "AutoARIMA"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--dataset", default="cluster")
    args = parser.parse_args()

    print(f"\n[Week 1] AutoARIMA  L={args.lookback}  T={args.horizon}")
    res = run_arima(args.lookback, args.horizon, args.dataset)
    save_results(res, "results/logs/arima.csv")
    print(f"[done] Results appended to results/logs/arima.csv")
