import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pmdarima import auto_arima
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_loader import load_borg, BORG_CSV
from utils import compute_metrics

CHANNELS = ["cpu_util", "mem_util"]
OUT_DIR   = "results/figures"

# ---------------------------------------------------------------------------
# Sampling / downsampling
# ---------------------------------------------------------------------------

def downsample(df: pd.DataFrame, target_freq: str = "1h") -> pd.DataFrame:
    """Resample to hourly means, reducing diurnal period from 288 to 24."""
    return df.resample(target_freq).mean().dropna()


def infer_sampling_params(df: pd.DataFrame) -> dict:
    """
    Derive all time-frequency constants from the actual index.
    Must be called AFTER any downsampling so the numbers are consistent.
    """
    deltas           = df.index.to_series().diff().dropna()
    freq_td          = deltas.median()
    freq_seconds     = freq_td.total_seconds()
    samples_per_hour = 3600 / freq_seconds
    m_diurnal        = max(2, round(samples_per_hour * 24))

    if freq_seconds < 60:
        label = f"{int(freq_seconds)}s"
    elif freq_seconds < 3600:
        label = f"{int(freq_seconds / 60)}min"
    else:
        label = f"{freq_seconds / 3600:.1f}h"

    return dict(
        freq_seconds=freq_seconds,
        samples_per_hour=samples_per_hour,
        m_diurnal=m_diurnal,
        label=label,
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def check_stationarity(series: np.ndarray, name: str) -> bool:
    result     = adfuller(series, autolag="AIC")
    pvalue     = result[1]
    stationary = pvalue < 0.05
    print(f"      ADF [{name}]: p={pvalue:.4f} -> {'STATIONARY' if stationary else 'NON-STATIONARY'}")
    return stationary


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_forecast(
    all_trues, all_preds, all_lower, all_upper,
    channel, order_str, freq_label, m,
    rmse, mae, mape, coverage,
    train, test,
):
    """
    Two-panel figure:
      Top    - train context (last 7d) + test ground truth + forecast + PI band
      Bottom - residuals over the test window
    """
    fig = plt.figure(figsize=(16, 8))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.08)
    ax_top = fig.add_subplot(gs[0])
    ax_res = fig.add_subplot(gs[1], sharex=ax_top)

    # Show last 7 days of training as grey context
    context_steps = min(len(train), 24 * 7)   # 7d at hourly resolution
    ctx_x = np.arange(-context_steps, 0)
    ctx_y = train["Value"].values[-context_steps:]

    plot_n = min(len(all_trues), 24 * 30)      # cap at 30 days for readability
    xs     = np.arange(plot_n)

    ax_top.fill_between(xs, all_lower[:plot_n], all_upper[:plot_n],
                        alpha=0.18, color="#ff7f0e", label="95% Prediction Interval")
    ax_top.plot(ctx_x, ctx_y,
                color="#aab4be", linewidth=1, label="Train context (last 7d)")
    ax_top.plot(xs, all_trues[:plot_n],
                color="#1f77b4", linewidth=1.5, label="Ground Truth")
    ax_top.plot(xs, all_preds[:plot_n],
                color="#ff7f0e", linewidth=1.5, linestyle="--", label="Forecast")

    ax_top.axvline(0, color="#aab4be", linewidth=0.8, linestyle=":")
    ax_top.set_ylabel(f"{channel} utilisation")
    ax_top.set_title(
        f"Rolling SARIMA Forecast  {order_str}  (m={m}, {freq_label})  {channel}\n"
        f"RMSE={rmse:.4f}   MAE={mae:.4f}   MAPE={mape:.1f}%   "
        f"95% PI coverage={coverage:.1f}%",
        fontsize=10,
    )
    ax_top.legend(loc="upper left", fontsize=8)
    ax_top.grid(True, alpha=0.25)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Residuals bar chart
    residuals = all_trues[:plot_n] - all_preds[:plot_n]
    ax_res.bar(xs, residuals, color="#1f77b4", alpha=0.4, width=0.8)
    ax_res.axhline(0, color="black", linewidth=0.8)
    ax_res.set_ylabel("Residual")
    ax_res.set_xlabel(
        f"Test steps (hourly) — showing first {plot_n} of {len(all_trues)}"
    )
    ax_res.grid(True, alpha=0.25)

    _save(fig, f"{OUT_DIR}/sarima_forecast_{channel}.png")


def plot_diagnostics(all_trues: np.ndarray, all_preds: np.ndarray, channel: str):
    """
    2x2 diagnostics panel:
      [0,0] Predicted vs actual scatter
      [0,1] Residual distribution histogram
      [1,0] Residuals over time
      [1,1] Cumulative absolute error
    """
    residuals = all_trues - all_preds
    n = min(len(residuals), 24 * 30)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Forecast Diagnostics — {channel}", fontsize=11, y=1.01)

    # Predicted vs actual
    ax  = axes[0, 0]
    lim = max(all_trues[:n].max(), all_preds[:n].max()) * 1.05
    ax.scatter(all_trues[:n], all_preds[:n], alpha=0.3, s=6, color="#1f77b4")
    ax.plot([0, lim], [0, lim], "r--", linewidth=1, label="Perfect forecast")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Residual histogram
    ax = axes[0, 1]
    ax.hist(residuals[:n], bins=50, color="#ff7f0e", alpha=0.7, density=True)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(residuals[:n].mean(), color="red", linewidth=1, linestyle="--",
               label=f"Mean={residuals[:n].mean():.4f}")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Residuals over time
    ax = axes[1, 0]
    ax.plot(residuals[:n], color="#1f77b4", linewidth=0.8, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(range(n), residuals[:n], alpha=0.15, color="#1f77b4")
    ax.set_xlabel("Test step")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals Over Time")
    ax.grid(True, alpha=0.25)

    # Cumulative absolute error
    ax = axes[1, 1]
    ax.plot(np.cumsum(np.abs(residuals[:n])), color="#ff7f0e", linewidth=1.5)
    ax.set_xlabel("Test step")
    ax.set_ylabel("Cumulative |error|")
    ax.set_title("Cumulative Absolute Error")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/sarima_diagnostics_{channel}.png")


def plot_summary_bar(results: list):
    """Bar chart comparing RMSE / MAE / MAPE across all channels."""
    if not results:
        return

    channels = [r["channel"] for r in results]
    specs    = [
        ("rmse",     "RMSE",     "#1f77b4"),
        ("mae",      "MAE",      "#ff7f0e"),
        ("mape",     "MAPE (%)", "#2ca02c"),
        ("coverage", "95% PI Coverage (%)", "#9467bd"),
    ]

    fig, axes = plt.subplots(1, len(specs), figsize=(16, 4))
    fig.suptitle("Channel Comparison — SARIMA Rolling Forecast", fontsize=11)

    for ax, (key, label, color) in zip(axes, specs):
        vals = [r[key] for r in results]
        bars = ax.bar(channels, vals, color=color, alpha=0.8, width=0.5)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_title(label)
        ax.set_ylabel(label)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/sarima_summary.png")


# ---------------------------------------------------------------------------
# Core workflow
# ---------------------------------------------------------------------------

def run_sarima_rolling(
    df: pd.DataFrame,
    channel: str,
    sampling: dict,
    min_seasonal_cycles: int = 3,
) -> dict | None:
    """
    Fit SARIMA on a training slice then evaluate via rolling walk-forward
    validation, generating all result figures on completion.

    Returns a metrics dict on success, None on failure.
    """
    m                = sampling["m_diurnal"]
    freq_label       = sampling["label"]
    samples_per_hour = sampling["samples_per_hour"]

    print(f"\n{'='*60}")
    print(f"SARIMA Rolling Forecast — {channel}")
    print(f"  Sampling : {freq_label}   |   m = {m}")
    print(f"{'='*60}")

    data = df[[channel]].copy()
    data.columns = ["Value"]

    # 1. Train / test split
    train_size       = int(len(data) * 0.8)
    train_full, test = data.iloc[:train_size], data.iloc[train_size:]

    min_rows     = min_seasonal_cycles * m
    max_rows     = 2000
    desired_rows = max(min_rows, min(max_rows, len(train_full)))
    train_slice  = train_full.iloc[-desired_rows:]

    print(f"\n[1/5] Train slice : {len(train_slice)} rows  "
          f"({len(train_slice)/m:.1f} seasonal cycles)")
    print(f"      Test        : {len(test)} rows")

    # 2. Log transform + stationarity check
    print(f"\n[2/5] Log-transform & stationarity...")
    y_train_log = np.log1p(train_slice["Value"].values)
    check_stationarity(train_slice["Value"].values, f"{channel} raw")
    check_stationarity(y_train_log,                 f"{channel} log")

    # 3. Fit SARIMA via auto_arima
    print(f"\n[3/5] Fitting SARIMA (m={m})...")
    t0 = time.time()
    model = auto_arima(
        y_train_log,
        seasonal=True,
        m=m,
        start_p=1, max_p=3,
        start_q=0, max_q=2,
        max_P=2, max_D=1, max_Q=1,
        information_criterion="aic",
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        n_jobs=1,
    )
    print(f"      Order    : {model.order}  Seasonal: {model.seasonal_order}")
    print(f"      AIC      : {model.aic():.2f}")
    print(f"      Fit time : {time.time() - t0:.1f}s")

    # 4. Rolling walk-forward validation
    #    Chunk size = 1 hour of observations.
    #    After each chunk the model is updated with the true values so its
    #    state stays aligned with reality (online filtering, not open-loop).
    forecast_horizon = max(1, round(samples_per_hour))
    n_chunks         = len(test) // forecast_horizon

    print(f"\n[4/5] Rolling validation — "
          f"{n_chunks} chunks x {forecast_horizon} steps each...")

    all_preds, all_trues = [], []
    all_lower, all_upper = [], []
    current_model = model
    t_roll = time.time()

    for i in range(n_chunks):
        s, e       = i * forecast_horizon, (i + 1) * forecast_horizon
        true_chunk = test["Value"].iloc[s:e].values

        log_preds, conf_int = current_model.predict(
            n_periods=forecast_horizon,
            return_conf_int=True,
            alpha=0.05,
        )

        all_preds.extend(np.expm1(log_preds))
        all_trues.extend(true_chunk)
        all_lower.extend(np.expm1(conf_int[:, 0]))
        all_upper.extend(np.expm1(conf_int[:, 1]))

        current_model.update(np.log1p(true_chunk))

        if (i + 1) % max(1, n_chunks // 10) == 0:
            print(f"      chunk {i+1:4d} / {n_chunks}")

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    all_lower = np.array(all_lower)
    all_upper = np.array(all_upper)

    # 5. Metrics + figures
    rmse     = np.sqrt(mean_squared_error(all_trues, all_preds))
    mae      = mean_absolute_error(all_trues, all_preds)
    nonzero  = all_trues != 0
    mape     = (np.mean(np.abs(
        (all_trues[nonzero] - all_preds[nonzero]) / all_trues[nonzero]
    )) * 100)
    coverage = (np.mean(
        (all_trues >= all_lower) & (all_trues <= all_upper)
    ) * 100)

    elapsed = time.time() - t_roll
    print(f"\n[5/5] Results ({len(all_trues)} steps in {elapsed:.1f}s):")
    print(f"  RMSE            : {rmse:.4f}")
    print(f"  MAE             : {mae:.4f}")
    print(f"  MAPE            : {mape:.2f}%")
    print(f"  95% PI coverage : {coverage:.1f}%  (ideal ~95%)")

    order_str = f"SARIMA{model.order}x{model.seasonal_order}"
    print(f"\n  Generating figures...")
    plot_forecast(all_trues, all_preds, all_lower, all_upper,
                  channel, order_str, freq_label, m,
                  rmse, mae, mape, coverage,
                  train_slice, test)
    plot_diagnostics(all_trues, all_preds, channel)

    return dict(channel=channel, rmse=rmse, mae=mae, mape=mape, coverage=coverage)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SARIMA rolling forecast on Borg trace (hourly downsampled baseline)."
    )
    parser.add_argument("--max_rows", type=int, default=0,
                        help="Rows to load (0 = full dataset).")
    parser.add_argument("--min_seasonal_cycles", type=int, default=3,
                        help="Min full seasonal cycles to retain in training slice.")
    parser.add_argument("--no_downsample", action="store_true",
                        help="Skip hourly downsampling (only safe if native m is small).")
    args = parser.parse_args()

    print(f"[SARIMA] Loading {'all' if args.max_rows == 0 else args.max_rows} rows...")
    df = load_borg(path=BORG_CSV, max_rows=args.max_rows)

    if df.empty:
        print("[!] No data loaded. Exiting.")
        sys.exit(1)

    df.set_index("timestamp", inplace=True)

    if not args.no_downsample:
        original_len = len(df)
        df = downsample(df, target_freq="1h")
        print(f"[SARIMA] Downsampled {original_len} -> {len(df)} rows (hourly means) -> m=24")

    sampling = infer_sampling_params(df)
    print(f"[SARIMA] Frequency: {sampling['label']}  |  m={sampling['m_diurnal']}")

    results = []
    for ch in CHANNELS:
        try:
            r = run_sarima_rolling(
                df, ch,
                sampling=sampling,
                min_seasonal_cycles=args.min_seasonal_cycles,
            )
            if r:
                results.append(r)
        except Exception as e:
            print(f"[!] Error on channel {ch}: {e}")

    if results:
        plot_summary_bar(results)
        print(f"\n{'='*60}")
        print("Final Summary")
        print(f"{'='*60}")
        for r in results:
            print(f"  {r['channel']:12s}  RMSE={r['rmse']:.4f}  MAE={r['mae']:.4f}  "
                  f"MAPE={r['mape']:.1f}%  PI cov={r['coverage']:.1f}%")

    print(f"\n[Done] All figures written to {OUT_DIR}/\n")