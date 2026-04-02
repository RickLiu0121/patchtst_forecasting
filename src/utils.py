"""
utils.py
--------
Shared helpers: metrics, result logging, seeding, plotting.
"""

import os
import random

import numpy as np
import pandas as pd


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_metrics(preds: np.ndarray, trues: np.ndarray):
    """Return (MSE, MAE) over all elements."""
    mse = float(np.mean((preds - trues) ** 2))
    mae = float(np.mean(np.abs(preds - trues)))
    return mse, mae


def save_results(row: dict, path: str):
    """Append a result row to a CSV log (creates the file if needed)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_new = pd.DataFrame([row])
    if os.path.exists(path):
        df_existing = pd.read_csv(path)
        df_out = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_out = df_new
    df_out.to_csv(path, index=False)


def load_all_results() -> pd.DataFrame:
    """Merge ARIMA, LSTM, and PatchTST result logs into one DataFrame."""
    dfs = []
    for model, path in [
        ("AutoARIMA", "results/logs/arima.csv"),
        ("LSTM",      "results/logs/lstm.csv"),
        ("PatchTST",  "results/logs/patchtst.csv"),
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if "model" not in df.columns:
                df["model"] = model
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError("No result logs found. Run all model scripts first.")
    return pd.concat(dfs, ignore_index=True)


def plot_crossover(df: pd.DataFrame, channel: str = "cpu_util",
                   save_path: str = "results/figures/crossover.png"):
    """
    Plot MSE vs look-back window for each model on a single channel.
    The crossover point — where PatchTST beats LSTM — is your main result.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"AutoARIMA": "#888780", "LSTM": "#E85D24", "PatchTST": "#1D9E75"}
    markers = {"AutoARIMA": "s", "LSTM": "o", "PatchTST": "^"}

    ch_df = df[df["channel"] == channel] if "channel" in df.columns else df
    for model, grp in ch_df.groupby("model"):
        grp = grp.sort_values("lookback")
        ax.plot(grp["lookback"], grp["mse"],
                label=model, color=colors.get(model, "gray"),
                marker=markers.get(model, "o"), linewidth=2, markersize=7)

    ax.set_xlabel("Look-back window L", fontsize=12)
    ax.set_ylabel("MSE (lower is better)", fontsize=12)
    ax.set_title(f"Forecasting MSE vs. look-back window — {channel}", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks([24, 48, 96, 192, 336, 512])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"  [plot] Saved to {save_path}")
    plt.close()
