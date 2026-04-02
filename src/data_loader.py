"""
data_loader.py
--------------
Downloads and preprocesses the Google Cluster Workload Traces 2019.
Falls back to the ETT dataset if the cluster trace is unavailable.

Usage:
    python src/data_loader.py                  # uses cluster trace
    python src/data_loader.py --dataset ett    # force ETT fallback
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import requests

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

# ETT fallback URLs (from Autoformer repo — always available)
ETT_URLS = {
    "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "ETTh2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
}

# Google Cluster Trace 2019 BigQuery-exported sample
# NOTE: The full trace requires a GCS bucket. We use a pre-sampled 50k-row CSV
# that can be generated with the BigQuery snippet in README.
CLUSTER_TRACE_URL = (
    "https://storage.googleapis.com/clusterdata_2019_a/"
    "instance_usage/instance_usage.csv.gz"  # replace with your export URL
)


def download_file(url: str, dest: str) -> str:
    """Download a file if not already present."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"  [cache] {dest}")
        return dest
    print(f"  [download] {url}")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    return dest


def load_ett(name: str = "ETTh1") -> pd.DataFrame:
    """Load an ETT dataset and return a DataFrame with cpu_util and mem_util proxies."""
    url = ETT_URLS[name]
    dest = os.path.join(RAW_DIR, f"{name}.csv")
    download_file(url, dest)
    df = pd.read_csv(dest, parse_dates=["date"])
    df = df.rename(columns={"date": "timestamp"})
    # Map ETT columns to our target names for uniform downstream code
    # OT = oil temperature → proxy for CPU util; HUFL → proxy for memory util
    df["cpu_util"] = df["OT"]
    df["mem_util"] = df["HUFL"]
    return df[["timestamp", "cpu_util", "mem_util"]]


def load_cluster_trace() -> pd.DataFrame:
    """
    Load the Google Cluster Workload Trace 2019.

    The full trace lives in GCS/BigQuery. For Colab usage:
      1. Run the BigQuery export in README to get a local CSV.
      2. Place it at data/raw/cluster_usage.csv
    If the local file isn't present, raises FileNotFoundError with instructions.
    """
    local_path = os.path.join(RAW_DIR, "cluster_usage.csv")
    if not os.path.exists(local_path):
        raise FileNotFoundError(
            f"\n[!] Cluster trace not found at {local_path}.\n"
            "    Export it from BigQuery with:\n\n"
            "    SELECT start_time, average_usage.cpus AS cpu_util,\n"
            "           average_usage.memory AS mem_util\n"
            "    FROM `google.com:google-cluster-data.clusterdata_2019_a.instance_usage`\n"
            "    ORDER BY start_time LIMIT 500000\n\n"
            "    Save as data/raw/cluster_usage.csv, or run with --dataset ett"
        )
    df = pd.read_csv(local_path)
    df = df.rename(columns={"start_time": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="us")  # microseconds
    # Aggregate to 5-minute buckets (reduces noise for forecasting)
    df = df.set_index("timestamp").resample("5min").mean().reset_index()
    df = df.dropna()
    return df[["timestamp", "cpu_util", "mem_util"]]


def make_sequences(series: np.ndarray, lookback: int, horizon: int):
    """
    Slide a window across `series` to produce (X, y) pairs.

    Args:
        series:   shape (T,) or (T, C)
        lookback: number of past steps used as input
        horizon:  number of future steps to predict

    Returns:
        X: shape (N, lookback, C)
        y: shape (N, horizon, C)
    """
    if series.ndim == 1:
        series = series[:, None]
    X, y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback : i + lookback + horizon])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def preprocess(df: pd.DataFrame, lookback: int = 336, horizon: int = 96,
               test_frac: float = 0.2, val_frac: float = 0.1):
    """
    Scale + split the DataFrame into train/val/test (X, y) numpy arrays.

    Saves splits to PROCESSED_DIR for reuse.
    Returns a dict with keys: train_X, train_y, val_X, val_y, test_X, test_y, scaler
    """
    targets = ["cpu_util", "mem_util"]
    values = df[targets].values.astype(np.float32)

    n = len(values)
    train_end = int(n * (1 - test_frac - val_frac))
    val_end = int(n * (1 - test_frac))

    scaler = StandardScaler()
    train_vals = scaler.fit_transform(values[:train_end])
    val_vals = scaler.transform(values[train_end:val_end])
    test_vals = scaler.transform(values[val_end:])

    train_X, train_y = make_sequences(train_vals, lookback, horizon)
    val_X, val_y = make_sequences(val_vals, lookback, horizon)
    test_X, test_y = make_sequences(test_vals, lookback, horizon)

    print(f"  Train: {train_X.shape}, Val: {val_X.shape}, Test: {test_X.shape}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    tag = f"L{lookback}_T{horizon}"
    np.save(f"{PROCESSED_DIR}/train_X_{tag}.npy", train_X)
    np.save(f"{PROCESSED_DIR}/train_y_{tag}.npy", train_y)
    np.save(f"{PROCESSED_DIR}/val_X_{tag}.npy", val_X)
    np.save(f"{PROCESSED_DIR}/val_y_{tag}.npy", val_y)
    np.save(f"{PROCESSED_DIR}/test_X_{tag}.npy", test_X)
    np.save(f"{PROCESSED_DIR}/test_y_{tag}.npy", test_y)

    return dict(
        train_X=train_X, train_y=train_y,
        val_X=val_X, val_y=val_y,
        test_X=test_X, test_y=test_y,
        scaler=scaler,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cluster", "ett"], default="cluster")
    parser.add_argument("--ett_name", default="ETTh1")
    args = parser.parse_args()

    print(f"[data_loader] Loading dataset: {args.dataset}")
    if args.dataset == "ett":
        df = load_ett(args.ett_name)
    else:
        try:
            df = load_cluster_trace()
        except FileNotFoundError as e:
            print(e)
            print("[fallback] Using ETTh1 instead.")
            df = load_ett("ETTh1")

    print(f"  Loaded {len(df):,} rows  |  columns: {list(df.columns)}")

    # Preprocess for all look-back windows used in the ablation
    LOOKBACKS = [24, 48, 96, 192, 336, 512]
    HORIZON = 96
    for L in LOOKBACKS:
        print(f"\n[preprocess] L={L}, T={HORIZON}")
        preprocess(df, lookback=L, horizon=HORIZON)

    print("\n[data_loader] Done. Processed arrays saved to data/processed/")
