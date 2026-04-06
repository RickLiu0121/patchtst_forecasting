"""
sarima_rolling.py
-----------------
SARIMA rolling forecast on the ETTm2 dataset.

Target channel : OT (Oil Temperature) — standard single-channel SARIMA target.
Baseline       : hourly downsample (1h) so m=24, keeping fitting tractable.
                 Pass --no_downsample to fit at native 15-min resolution (m=96).

Speed notes
-----------
Three knobs control runtime:

1. Fixed order (default) vs auto_arima search (--search)
   The OT order (3,1,1)(2,0,0,24) was discovered by a prior auto_arima run.
   Using it directly cuts fit time from ~260s to ~12s.
   Pass --search to re-run the grid search (needed when switching target channels).

2. forecast_horizon (--horizon, default 24)
   Each rolling chunk is 24 steps (1 day). This reduces 3484 iterations to ~145.
   Smaller values give finer-grained updates but are much slower.

3. Training slice cap (--max_train, default 500)
   SARIMA only needs 3-5 seasonal cycles to identify parameters reliably.
   500 rows = 20 diurnal cycles at hourly resolution — more than sufficient.

Usage:
    python src/models/sarima_rolling.py                    # fast defaults
    python src/models/sarima_rolling.py --search           # re-run order search
    python src/models/sarima_rolling.py --target HUFL --search
    python src/models/sarima_rolling.py --horizon 1        # hourly chunks (slow)
    python src/models/sarima_rolling.py --no_downsample    # native 15-min (slow)
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pmdarima import auto_arima, ARIMA as PmdARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from new_data_loader import load_ettm2, ETT_CSV
from utils import save_results

OUT_DIR = "results/figures"

# ---------------------------------------------------------------------------
# Known-good orders discovered by auto_arima — used when --search is off.
# Re-run with --search after changing --target or --no_downsample.
# ---------------------------------------------------------------------------
KNOWN_ORDERS = {
    # (target, downsample_freq): (order, seasonal_order)
    ("OT",   "1h"):  ((3, 1, 1), (2, 0, 0, 24)),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def downsample(df: pd.DataFrame, target_col: str, freq: str = "1h") -> pd.Series:
    """Resample a single column to the target frequency using mean aggregation."""
    return df[[target_col]].resample(freq).mean().dropna().squeeze()


def infer_sampling_params(series: pd.Series) -> dict:
    """
    Derive seasonal period and chunk size from the series index frequency.
    Must be called after any downsampling.
    """
    deltas           = series.index.to_series().diff().dropna()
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


def check_stationarity(series: np.ndarray, name: str) -> bool:
    result     = adfuller(series, autolag="AIC")
    pvalue     = result[1]
    stationary = pvalue < 0.05
    print(f"      ADF [{name}]: p={pvalue:.4f} -> "
          f"{'STATIONARY' if stationary else 'NON-STATIONARY'}")
    return stationary


def fit_model(
    y_train:      np.ndarray,
    m:            int,
    target:       str,
    freq_label:   str,
    search:       bool,
) -> tuple:
    """
    Fit a SARIMA model on y_train.

    If search=False and a known order exists for (target, freq_label),
    use it directly — skipping the expensive auto_arima grid search.
    If search=True or no known order exists, run auto_arima.

    Returns (fitted_model, order_str).
    """
    key = (target, freq_label)

    if not search and key in KNOWN_ORDERS:
        order, seasonal_order = KNOWN_ORDERS[key]
        print(f"\n[3/5] Fitting SARIMA{order}x{seasonal_order} "
              f"[fixed order — pass --search to re-run grid search]...")
        t0 = time.time()
        model = PmdARIMA(order=order, seasonal_order=seasonal_order)
        model.fit(y_train)
        print(f"      AIC      : {model.aic():.2f}")
        print(f"      Fit time : {time.time() - t0:.1f}s")
        order_str = f"SARIMA{order}x{seasonal_order}"

    else:
        if search:
            print(f"\n[3/5] Running auto_arima order search (m={m})...")
        else:
            print(f"\n[3/5] No known order for ({target}, {freq_label}) — "
                  f"running auto_arima (m={m})...")
            print(f"      Tip: add the result to KNOWN_ORDERS to skip this next time.")
        t0 = time.time()
        model = auto_arima(
            y_train,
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
        print(f"\n      -> To cache this order, add to KNOWN_ORDERS in the script:")
        print(f'         ("{target}", "{freq_label}"): '
              f'({model.order}, {model.seasonal_order}),')
        order_str = f"SARIMA{model.order}x{model.seasonal_order}"

    return model, order_str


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
    target, order_str, freq_label, m,
    rmse, mae, smape, coverage,
    train_series,
):
    """
    Two-panel figure:
      Top    - last 7d of train context + test ground truth + forecast + PI band
      Bottom - residuals bar chart
    """
    fig = plt.figure(figsize=(16, 8))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.08)
    ax_top = fig.add_subplot(gs[0])
    ax_res = fig.add_subplot(gs[1], sharex=ax_top)

    context_steps = min(len(train_series), 24 * 7)  # last 7 days at hourly
    ctx_x  = np.arange(-context_steps, 0)
    ctx_y  = train_series.values[-context_steps:]
    plot_n = min(len(all_trues), 24 * 30)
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
    ax_top.set_ylabel(f"{target}")
    ax_top.set_title(
        f"SARIMA Rolling Forecast  {order_str}  (m={m}, {freq_label})  target={target}\n"
        f"RMSE={rmse:.4f}   MAE={mae:.4f}   sMAPE={smape:.1f}%   "
        f"95% PI coverage={coverage:.1f}%",
        fontsize=10,
    )
    ax_top.legend(loc="upper left", fontsize=8)
    ax_top.grid(True, alpha=0.25)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    residuals = all_trues[:plot_n] - all_preds[:plot_n]
    ax_res.bar(xs, residuals, color="#1f77b4", alpha=0.4, width=0.8)
    ax_res.axhline(0, color="black", linewidth=0.8)
    ax_res.set_ylabel("Residual")
    ax_res.set_xlabel(
        f"Test steps ({freq_label}) — showing first {plot_n} of {len(all_trues)}"
    )
    ax_res.grid(True, alpha=0.25)

    _save(fig, f"{OUT_DIR}/sarima_forecast_{target}.png")


def plot_diagnostics(all_trues: np.ndarray, all_preds: np.ndarray, target: str):
    """2x2 diagnostics: scatter, residual histogram, residuals over time, cumulative AE."""
    residuals = all_trues - all_preds
    n = min(len(residuals), 2000)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Forecast Diagnostics — SARIMA — {target}", fontsize=11, y=1.01)

    ax  = axes[0, 0]
    lo  = min(all_trues[:n].min(), all_preds[:n].min()) * 0.95
    lim = max(all_trues[:n].max(), all_preds[:n].max()) * 1.05
    ax.scatter(all_trues[:n], all_preds[:n], alpha=0.3, s=6, color="#1f77b4")
    ax.plot([lo, lim], [lo, lim], "r--", linewidth=1, label="Perfect forecast")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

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

    ax = axes[1, 0]
    ax.plot(residuals[:n], color="#1f77b4", linewidth=0.8, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(range(n), residuals[:n], alpha=0.15, color="#1f77b4")
    ax.set_xlabel("Test step")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals Over Time")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    ax.plot(np.cumsum(np.abs(residuals[:n])), color="#ff7f0e", linewidth=1.5)
    ax.set_xlabel("Test step")
    ax.set_ylabel("Cumulative |error|")
    ax.set_title("Cumulative Absolute Error")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/sarima_diagnostics_{target}.png")


# ---------------------------------------------------------------------------
# Core workflow
# ---------------------------------------------------------------------------

def run_sarima_rolling(
    series:              pd.Series,
    target:              str,
    sampling:            dict,
    forecast_horizon:    int  = 24,
    max_train:           int  = 500,
    min_seasonal_cycles: int  = 3,
    search:              bool = False,
) -> dict:
    """
    Fit SARIMA on a training slice then evaluate via rolling walk-forward
    validation, generating all result figures on completion.

    forecast_horizon : steps per rolling chunk (default 24 = 1 day at hourly).
                       Smaller = more frequent updates, slower total runtime.

    max_train        : cap on training slice rows (default 500).
                       SARIMA needs 3-5 seasonal cycles; more adds fit time
                       with diminishing returns.

    search           : if True, run auto_arima to find order. If False and a
                       known order exists in KNOWN_ORDERS, use it directly.

    NOTE: this is online filtering — the model is updated with true values
    between each chunk. Metrics reflect that setting, not open-loop forecasting.
    """
    m          = sampling["m_diurnal"]
    freq_label = sampling["label"]

    print(f"\n{'='*60}")
    print(f"SARIMA Rolling Forecast — {target}")
    print(f"  Frequency        : {freq_label}   |   m = {m}")
    print(f"  Forecast horizon : {forecast_horizon} steps per chunk")
    print(f"{'='*60}")

    # 1. Train / test split
    train_size      = int(len(series) * 0.8)
    train_s, test_s = series.iloc[:train_size], series.iloc[train_size:]

    min_rows     = min_seasonal_cycles * m
    desired_rows = max(min_rows, min(max_train, len(train_s)))
    train_slice  = train_s.iloc[-desired_rows:]

    print(f"\n[1/5] Train slice : {len(train_slice)} rows "
          f"({len(train_slice)/m:.1f} seasonal cycles)  |  Test: {len(test_s)} rows")

    # 2. Stationarity check
    # log1p is intentionally omitted — ETTm2 channels contain negative values
    # (OT min=-2.6, HULL min=-29.3). SARIMA d/D handles non-stationarity directly.
    print(f"\n[2/5] Stationarity check (raw values)...")
    y_train = train_slice.values
    check_stationarity(y_train, f"{target} raw")

    # 3. Fit model
    model, order_str = fit_model(y_train, m, target, freq_label, search)

    # 4. Rolling walk-forward validation
    n_chunks = len(test_s) // forecast_horizon
    print(f"\n[4/5] Rolling validation — "
          f"{n_chunks} chunks x {forecast_horizon} steps "
          f"({forecast_horizon / sampling['samples_per_hour']:.1f}h per chunk)...")

    all_preds, all_trues = [], []
    all_lower, all_upper = [], []
    current_model = model
    t_roll = time.time()

    for i in range(n_chunks):
        s, e       = i * forecast_horizon, (i + 1) * forecast_horizon
        true_chunk = test_s.iloc[s:e].values

        preds, conf_int = current_model.predict(
            n_periods=forecast_horizon,
            return_conf_int=True,
            alpha=0.05,
        )
        all_preds.extend(preds)
        all_trues.extend(true_chunk)
        all_lower.extend(conf_int[:, 0])
        all_upper.extend(conf_int[:, 1])

        current_model.update(true_chunk)

        if (i + 1) % max(1, n_chunks // 10) == 0:
            print(f"      chunk {i+1:4d} / {n_chunks}")

    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)
    all_lower = np.array(all_lower)
    all_upper = np.array(all_upper)

    # 5. Metrics + figures
    rmse     = np.sqrt(mean_squared_error(all_trues, all_preds))
    mae      = mean_absolute_error(all_trues, all_preds)
    smape    = np.mean(
        2 * np.abs(all_preds - all_trues)
        / (np.abs(all_trues) + np.abs(all_preds) + 1e-8)
    ) * 100
    coverage = np.mean(
        (all_trues >= all_lower) & (all_trues <= all_upper)
    ) * 100

    elapsed = time.time() - t_roll
    print(f"\n[5/5] Results ({len(all_trues)} steps in {elapsed:.1f}s):")
    print(f"  RMSE            : {rmse:.4f}")
    print(f"  MAE             : {mae:.4f}")
    print(f"  sMAPE           : {smape:.2f}%")
    print(f"  95% PI coverage : {coverage:.1f}%  (ideal ~95%)")

    print(f"\n  Generating figures...")
    plot_forecast(all_trues, all_preds, all_lower, all_upper,
                  target, order_str, freq_label, m,
                  rmse, mae, smape, coverage, train_slice)
    plot_diagnostics(all_trues, all_preds, target)

    return dict(
        target=target, order=order_str,
        rmse=rmse, mae=mae, smape=smape, coverage=coverage,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SARIMA rolling forecast on ETTm2."
    )
    parser.add_argument(
        "--target", type=str, default="OT",
        choices=["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],
        help="Channel to forecast (default: OT)",
    )
    parser.add_argument(
        "--no_downsample", action="store_true",
        help="Skip hourly downsampling — fits at native 15min (m=96, much slower)",
    )
    parser.add_argument(
        "--search", action="store_true",
        help="Run auto_arima order search instead of using cached order (~260s extra)",
    )
    parser.add_argument(
        "--horizon", type=int, default=24,
        help="Rolling chunk size in steps (default: 24 = 1 day at hourly). "
             "Smaller = finer updates but much slower.",
    )
    parser.add_argument(
        "--max_train", type=int, default=500,
        help="Max rows in training slice (default: 500 = ~20 diurnal cycles at 1h)",
    )
    parser.add_argument(
        "--min_seasonal_cycles", type=int, default=3,
        help="Min full seasonal cycles to retain in training slice (default: 3)",
    )
    args = parser.parse_args()

    print(f"[SARIMA] Loading ETTm2...")
    df = load_ettm2(path=ETT_CSV)

    freq_label_for_key = "15min"
    if args.no_downsample:
        series = df[args.target]
        print(f"[SARIMA] Using native 15-min resolution ({len(series):,} rows)")
    else:
        series = downsample(df, args.target, freq="1h")
        freq_label_for_key = "1h"
        print(f"[SARIMA] Downsampled to 1h ({len(series):,} rows) -> m=24")

    sampling = infer_sampling_params(series)
    print(f"[SARIMA] Frequency: {sampling['label']}  |  m={sampling['m_diurnal']}")

    result = run_sarima_rolling(
        series, args.target,
        sampling=sampling,
        forecast_horizon=args.horizon,
        max_train=args.max_train,
        min_seasonal_cycles=args.min_seasonal_cycles,
        search=args.search,
    )

    save_results(result, "results/logs/sarima.csv")
    print(f"\n[Done] Figures -> {OUT_DIR}/  |  Log -> results/logs/sarima.csv\n")