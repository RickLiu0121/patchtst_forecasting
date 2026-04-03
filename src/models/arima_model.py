import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_loader import load_borg, BORG_CSV

CHANNELS = ["cpu_util", "mem_util"]

def run_tutorial_workflow(df: pd.DataFrame, channel: str):
    print(f"\n{'='*60}")
    print(f"Running ARIMA (1,1,1) Workflow for: {channel}")
    print(f"{'='*60}")

    # The tutorial workflow uses 'Close' as the target column
    data = df[[channel]].copy()
    data.columns = ["Close"]

    # ---------------------------------------------------------
    # 1. Finding ARIMA Terms (ACF / PACF)
    # ---------------------------------------------------------
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[1/4] Generating ACF and PACF plots for Differenced {channel}...")
    data['Close_Diff'] = data['Close'].diff()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 4))
    
    # ACF plot
    plot_acf(data['Close_Diff'].dropna(), lags=40, ax=axes[0])
    axes[0].set_title(f'Autocorrelation Function (ACF) - {channel}')
    
    # PACF plot
    plot_pacf(data['Close_Diff'].dropna(), lags=40, ax=axes[1])
    axes[1].set_title(f'Partial Autocorrelation Function (PACF) - {channel}')
    
    plt.tight_layout()
    plt.savefig(f"{out_dir}/acf_pacf_{channel}.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # 2. Train/Test Split (80/20 Workflow)
    # ---------------------------------------------------------
    print(f"[2/4] Splitting data into 80% Train, 20% Test...")
    train_size = int(len(data) * 0.8)
    train, test = data.iloc[:train_size], data.iloc[train_size:]
    print(f"      Train shape: {len(train)} | Test shape: {len(test)}")

    # ---------------------------------------------------------
    # 3. Fit ARIMA(1,1,1) Model
    # ---------------------------------------------------------
    print(f"[3/4] Fitting ARIMA(1,1,1) model on training data...")
    # NOTE: ARIMA fitting can be slow. Keep the max_rows small originally if it hangs!
    model = ARIMA(train["Close"], order=(1,1,1))
    model_fit = model.fit()

    print(f"      AIC: {model_fit.aic:.4f}")
    print(f"      BIC: {model_fit.bic:.4f}")

    # ---------------------------------------------------------
    # 4. Forecast & Visualization
    # ---------------------------------------------------------
    print(f"[4/4] Forecasting {len(test)} steps and calculating MSE...")
    forecast = model_fit.forecast(steps=len(test))
    
    # Ensure forecast matches the exact index of the test set
    if isinstance(forecast, pd.Series):
        forecast.index = test.index
    else:
        forecast = pd.Series(forecast, index=test.index)

    # Plot the results with specified colors
    plt.figure(figsize=(14,7))
    plt.plot(train.index, train["Close"], label='Train', color='#203147', linewidth=1.5)
    plt.plot(test.index, test["Close"], label='Test', color='#01ef63', linewidth=1.5)
    plt.plot(test.index, forecast, label='Forecast', color='orange', linewidth=1.5)
    
    plt.title(f'{channel.upper()} Forecast vs Actual')
    plt.xlabel('Time')
    plt.ylabel(f'{channel} Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    forecast_path = f"{out_dir}/arima_forecast_{channel}.png"
    plt.savefig(forecast_path, dpi=150)
    plt.close()
    print(f"      Saved visualization to {forecast_path}")
    
    forecast = forecast[:len(test)]
    test_target = test["Close"][:len(forecast)]
    rmse = np.sqrt(mean_squared_error(test_target, forecast))
    print(f"      RMSE: {rmse:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run standard 80/20 ARIMA workflow on parsed data.")
    # Default to 3000 rows so statsmodels ARIMA doesn't take 10 hours for the monolithic fit
    parser.add_argument("--max_rows", type=int, default=3000, 
                        help="Number of rows to load from CSV (ARIMA is extremely slow on full sets)")
    args = parser.parse_args()

    print(f"[ARIMA] Loading up to {args.max_rows} rows from dataset...")
    df = load_borg(path=BORG_CSV, max_rows=args.max_rows)
    
    if df.empty:
        print("[!] No data loaded. Exiting.")
        sys.exit(1)
        
    # We must reset the index to the extracted timestamp for statsmodels indexing to behave properly 
    # visually in matplotlib, or just use RangeIndex.
    df.set_index("timestamp", inplace=True)
        
    for ch in CHANNELS:
        try:
            run_tutorial_workflow(df, ch)
        except Exception as e:
            print(f"[!] Error on channel {ch}: {e}")

    print("\n[Done] Successfully completed ARIMA tutorial pipeline.\n")
