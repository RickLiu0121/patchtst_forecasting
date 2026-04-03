"""
data_loader.py
--------------
Loads and preprocesses the Google Borg Cluster Workload Trace (2019).

Expected file layout:
    data/raw/borg_traces_data.csv   ← the raw CSV (already present)

Key columns used:
    start_time      – numeric microseconds since cluster epoch
    average_usage   – stringified dict  {'cpus': <float>, 'memory': <float>}

Usage:
    python src/data_loader.py                  # preprocess borg trace
    python src/data_loader.py --max_rows 0     # load ALL rows (slow)
    python src/data_loader.py --lookbacks 96 336 512 --horizon 96
"""

import argparse
import ast
import os
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RAW_DIR       = "data/raw"
PROCESSED_DIR = "data/processed"
BORG_CSV      = os.path.join(RAW_DIR, "borg_traces_data.csv")

# Cluster epoch anchor – treat t=0 as 2019-05-01 00:00 UTC (approximate)
CLUSTER_EPOCH = pd.Timestamp("2019-05-01", tz="UTC")

# Resample bucket for aggregation
RESAMPLE_FREQ = "5min"


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_CPU_RE = re.compile(r"'cpus'\s*:\s*([\d.eE+\-]+)")
_MEM_RE = re.compile(r"'memory'\s*:\s*([\d.eE+\-]+)")


def _parse_usage_col(series: pd.Series) -> pd.DataFrame:
    """
    Extract 'cpus' and 'memory' from a column of stringified dicts.

    Example cell value:
        {'cpus': 0.00466156005859375, 'memory': 0.00592041015625}

    Returns a DataFrame with columns ['cpus', 'memory'] (float32).
    Uses regex for speed (avoids ast.literal_eval on millions of rows).
    """
    cpu = series.str.extract(_CPU_RE.pattern, expand=False).astype("float32")
    mem = series.str.extract(_MEM_RE.pattern, expand=False).astype("float32")
    return pd.DataFrame({"cpus": cpu, "memory": mem})


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_borg(
    path: str = BORG_CSV,
    max_rows: int = 500_000,
    resample: str = RESAMPLE_FREQ,
) -> pd.DataFrame:
    """
    Load borg_traces_data.csv and return a clean DataFrame:
        timestamp  (DatetimeTZDtype UTC, every `resample` bucket)
        cpu_util   (float32, mean average_usage.cpus per bucket)
        mem_util   (float32, mean average_usage.memory per bucket)

    Parameters
    ----------
    path      : path to the raw CSV
    max_rows  : maximum rows to read (0 = all rows)
    resample  : pandas offset alias for time-bucket aggregation
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"\n[!] Borg trace not found at '{path}'.\n"
            "    Place borg_traces_data.csv in data/raw/ and re-run.\n"
        )

    nrows = max_rows if max_rows > 0 else None
    print(f"  [borg] Reading {'all' if nrows is None else f'{nrows:,}'} rows from {path} …")

    # Only load the columns we actually need
    usecols = ["start_time", "average_usage"]
    df = pd.read_csv(path, usecols=usecols, nrows=nrows, low_memory=False)

    print(f"  [borg] Raw shape: {df.shape}")

    # --- Parse average_usage dict string → cpu / memory floats -------------
    usage = _parse_usage_col(df["average_usage"])
    df["cpu_util"] = usage["cpus"]
    df["mem_util"] = usage["memory"]

    # --- Parse start_time (microseconds since cluster epoch) ---------------
    df["timestamp"] = (
        CLUSTER_EPOCH
        + pd.to_timedelta(pd.to_numeric(df["start_time"], errors="coerce"), unit="us")
    )

    # --- Drop rows where we couldn't parse anything ------------------------
    df = df[["timestamp", "cpu_util", "mem_util"]].dropna()

    # --- Sort & resample to uniform time buckets ---------------------------
    df = df.sort_values("timestamp").set_index("timestamp")
    df = df.resample(resample).mean().dropna().reset_index()

    print(f"  [borg] After {resample} resampling: {len(df):,} rows")
    print(f"  [borg] cpu_util  – min={df.cpu_util.min():.4f}  "
          f"max={df.cpu_util.max():.4f}  mean={df.cpu_util.mean():.4f}")
    print(f"  [borg] mem_util  – min={df.mem_util.min():.4f}  "
          f"max={df.mem_util.max():.4f}  mean={df.mem_util.mean():.4f}")

    return df[["timestamp", "cpu_util", "mem_util"]]


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------

def make_sequences(series: np.ndarray, lookback: int, horizon: int):
    """
    Slide a window over `series` to produce (X, y) pairs.

    Args:
        series   : (T,) or (T, C)
        lookback : input window length
        horizon  : forecast horizon length

    Returns:
        X : (N, lookback, C)  float32  — empty array if T is too small
        y : (N, horizon, C)   float32
    """
    if series.ndim == 1:
        series = series[:, None]
    C = series.shape[1]
    T = len(series)
    N = T - lookback - horizon + 1
    if N <= 0:
        return (
            np.empty((0, lookback, C), dtype=np.float32),
            np.empty((0, horizon, C), dtype=np.float32),
        )
    X = np.stack([series[i : i + lookback] for i in range(N)]).astype(np.float32)
    y = np.stack(
        [series[i + lookback : i + lookback + horizon] for i in range(N)]
    ).astype(np.float32)
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing  (scale → split → sequence → save)
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    lookback: int = 336,
    horizon: int  = 96,
    test_frac: float = 0.2,
    val_frac:  float = 0.1,
) -> dict:
    """
    Standard-scale and chronologically split the DataFrame into
    train / val / test (X, y) numpy arrays.

    Saves .npy files to PROCESSED_DIR for reuse by model scripts.

    Returns
    -------
    dict with keys: train_X, train_y, val_X, val_y, test_X, test_y, scaler
    """
    features = ["cpu_util", "mem_util"]
    values   = df[features].values.astype(np.float32)

    n         = len(values)
    train_end = int(n * (1 - test_frac - val_frac))
    val_end   = int(n * (1 - test_frac))

    scaler     = StandardScaler()
    train_vals = scaler.fit_transform(values[:train_end])
    val_vals   = scaler.transform(values[train_end:val_end])
    test_vals  = scaler.transform(values[val_end:])

    train_X, train_y = make_sequences(train_vals, lookback, horizon)
    val_X,   val_y   = make_sequences(val_vals,   lookback, horizon)
    test_X,  test_y  = make_sequences(test_vals,  lookback, horizon)

    def _shape(a): return a.shape if a.size else "(too small – skipped)"
    print(f"  Train: {_shape(train_X)} | Val: {_shape(val_X)} | Test: {_shape(test_X)}")

    if train_X.size == 0:
        print(f"  [!] L={lookback} T={horizon}: train split too small, skipping save.")
        return dict(
            train_X=train_X, train_y=train_y,
            val_X=val_X,     val_y=val_y,
            test_X=test_X,   test_y=test_y,
            scaler=scaler,
        )

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    tag = f"L{lookback}_T{horizon}"
    np.save(f"{PROCESSED_DIR}/train_X_{tag}.npy", train_X)
    np.save(f"{PROCESSED_DIR}/train_y_{tag}.npy", train_y)
    if val_X.size:
        np.save(f"{PROCESSED_DIR}/val_X_{tag}.npy",   val_X)
        np.save(f"{PROCESSED_DIR}/val_y_{tag}.npy",   val_y)
    else:
        print(f"  [!] L={lookback}: val split too small, val arrays not saved.")
    if test_X.size:
        np.save(f"{PROCESSED_DIR}/test_X_{tag}.npy",  test_X)
        np.save(f"{PROCESSED_DIR}/test_y_{tag}.npy",  test_y)
    else:
        print(f"  [!] L={lookback}: test split too small, test arrays not saved.")

    return dict(
        train_X=train_X, train_y=train_y,
        val_X=val_X,     val_y=val_y,
        test_X=test_X,   test_y=test_y,
        scaler=scaler,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and preprocess Borg trace data.")
    parser.add_argument(
        "--csv", default=BORG_CSV,
        help=f"Path to raw CSV (default: {BORG_CSV})"
    )
    parser.add_argument(
        "--max_rows", type=int, default=500_000,
        help="Max rows to read from CSV (0 = all, default: 500000)"
    )
    parser.add_argument(
        "--lookbacks", type=int, nargs="+",
        default=[24, 48, 96],
        help="List of look-back window sizes (default: 24 48 96)"
    )
    parser.add_argument(
        "--horizon", type=int, default=96,
        help="Forecast horizon (default: 96)"
    )
    parser.add_argument(
        "--resample", default=RESAMPLE_FREQ,
        help=f"Pandas resample frequency (default: {RESAMPLE_FREQ})"
    )
    args = parser.parse_args()

    print(f"[data_loader] Loading Borg trace from: {args.csv}")
    df = load_borg(path=args.csv, max_rows=args.max_rows, resample=args.resample)
    print(f"  Loaded {len(df):,} rows | columns: {list(df.columns)}")

    for L in args.lookbacks:
        if L > 96:
            print(f"\n[preprocess] Skipping L={L}: maximum allowed lookback is 96 to ensure valid validation splits.")
            continue
        print(f"\n[preprocess] L={L}, T={args.horizon}")
        preprocess(df, lookback=L, horizon=args.horizon)

    print("\n[data_loader] Done. Processed arrays saved to data/processed/")
