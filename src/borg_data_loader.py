"""
borg_data_loader.py
-------------------
Loads and preprocesses the Google Borg Cluster Workload Trace (2019).

Expected file layout:
    data/raw/borg_traces_data.csv   <- the raw CSV (already present)

Key columns used:
    start_time      – numeric microseconds since cluster epoch
    average_usage   – stringified dict  {'cpus': <float>, 'memory': <float>}

Output layout:
    data/processed/borg/scaler_L{L}_T{T}.pkl
    data/processed/borg/{train,val,test}_{X,y}_L{L}_T{T}.npy

Usage:
    python src/borg_data_loader.py                          # 5-min, L=2016 T=288
    python src/borg_data_loader.py --max_rows 0             # load ALL rows (slow)
    python src/borg_data_loader.py --lookbacks 288 1008 2016  # multiple lookbacks
    python src/borg_data_loader.py --resample 1h            # override to hourly

Resampling note
---------------
Default is 5min. At 5-min resolution:
    lookback=288  == 1 day
    lookback=1008 == 3.5 days
    lookback=2016 == 1 week
The dataset spans ~1 month, so keep lookbacks modest to leave enough
windows for train/val/test splits.
"""

import argparse
import os
import re
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RAW_DIR       = "data/raw"
PROCESSED_DIR = os.path.join("data", "processed", "borg")    # <-- Borg subfolder
BORG_CSV      = os.path.join(RAW_DIR, "borg_traces_data.csv")

# Cluster epoch anchor – treat t=0 as 2019-05-01 00:00 UTC (approximate)
CLUSTER_EPOCH = pd.Timestamp("2019-05-01", tz="UTC")

# Default resample bucket — 5-min to suit the ~1 month Borg trace
# At this resolution: lookback=288 == 1 day, lookback=2016 == 1 week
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
    path: str     = BORG_CSV,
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
    print(f"  [borg] Reading {'all' if nrows is None else f'{nrows:,}'} rows from {path} ...")

    usecols = ["start_time", "average_usage"]
    df = pd.read_csv(path, usecols=usecols, nrows=nrows, low_memory=False)
    print(f"  [borg] Raw shape: {df.shape}")

    # Parse average_usage dict string -> cpu / memory floats
    usage = _parse_usage_col(df["average_usage"])
    df["cpu_util"] = usage["cpus"]
    df["mem_util"] = usage["memory"]

    # Parse start_time (microseconds since cluster epoch)
    df["timestamp"] = (
        CLUSTER_EPOCH
        + pd.to_timedelta(pd.to_numeric(df["start_time"], errors="coerce"), unit="us")
    )

    # Drop rows where we couldn't parse anything
    df = df[["timestamp", "cpu_util", "mem_util"]].dropna()

    # Sort and resample to uniform time buckets
    df = df.sort_values("timestamp").set_index("timestamp")
    df = df.resample(resample).mean().dropna().reset_index()

    print(f"  [borg] After {resample} resampling: {len(df):,} rows")
    print(f"  [borg] cpu_util – min={df.cpu_util.min():.4f}  "
          f"max={df.cpu_util.max():.4f}  mean={df.cpu_util.mean():.4f}")
    print(f"  [borg] mem_util – min={df.mem_util.min():.4f}  "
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
            np.empty((0, horizon,  C), dtype=np.float32),
        )
    X = np.stack([series[i : i + lookback]                     for i in range(N)]).astype(np.float32)
    y = np.stack([series[i + lookback : i + lookback + horizon] for i in range(N)]).astype(np.float32)
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing  (scale -> sequence -> split -> save)
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    lookback:  int   = 2016,   # 1 week at 5-min resolution
    horizon:   int   = 288,    # 1 day  at 5-min resolution
    test_frac: float = 0.2,
    val_frac:  float = 0.1,
    out_dir:   str   = PROCESSED_DIR,
) -> dict:
    """
    Standard-scale and chronologically split the DataFrame into
    train / val / test (X, y) numpy arrays, then save to disk.

    Sequence splitting strategy
    ---------------------------
    The scaler is fit on the train rows only (no leakage), but sequences
    are slid over the FULL scaled series before splitting by index.
    This avoids the cold-start problem where the first val/test windows
    would otherwise have no training-period context in their lookback.

    Saved files (in data/processed/borg/, tagged by L and T):
        scaler_L{L}_T{T}.pkl
        train_X / train_y / val_X / val_y / test_X / test_y  (.npy)

    Returns
    -------
    dict with keys: train_X, train_y, val_X, val_y, test_X, test_y, scaler
    """
    features = ["cpu_util", "mem_util"]
    values   = df[features].values.astype(np.float32)

    n         = len(values)
    train_end = int(n * (1 - test_frac - val_frac))
    val_end   = int(n * (1 - test_frac))

    # Fit scaler on training rows only, then transform each split
    scaler = StandardScaler()
    values_scaled = np.empty_like(values)
    values_scaled[:train_end]        = scaler.fit_transform(values[:train_end])
    values_scaled[train_end:val_end] = scaler.transform(values[train_end:val_end])
    values_scaled[val_end:]          = scaler.transform(values[val_end:])

    # Slide sequences over the full scaled series
    X, y = make_sequences(values_scaled, lookback, horizon)

    if len(X) == 0:
        print(f"  [!] L={lookback} T={horizon}: series too short for any sequences, skipping.")
        empty = lambda: np.empty((0, lookback, len(features)), dtype=np.float32)
        return dict(
            train_X=empty(), train_y=empty(),
            val_X=empty(),   val_y=empty(),
            test_X=empty(),  test_y=empty(),
            scaler=scaler,
        )

    # Split sequence array chronologically by index
    n_seq         = len(X)
    train_end_seq = int(n_seq * (1 - test_frac - val_frac))
    val_end_seq   = int(n_seq * (1 - test_frac))

    train_X, train_y = X[:train_end_seq],            y[:train_end_seq]
    val_X,   val_y   = X[train_end_seq:val_end_seq], y[train_end_seq:val_end_seq]
    test_X,  test_y  = X[val_end_seq:],              y[val_end_seq:]

    print(f"  Train: {train_X.shape} | Val: {val_X.shape} | Test: {test_X.shape}")

    # Warn if val or test are unusually thin
    for split_name, arr in [("val", val_X), ("test", test_X)]:
        if len(arr) < 100:
            print(f"  [!] Warning: {split_name} has only {len(arr)} windows — "
                  f"consider increasing max_rows or reducing val_frac/test_frac.")

    # Save to data/processed/borg/
    os.makedirs(out_dir, exist_ok=True)
    tag = f"L{lookback}_T{horizon}"

    with open(os.path.join(out_dir, f"scaler_{tag}.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    for name, arr in [
        ("train_X", train_X), ("train_y", train_y),
        ("val_X",   val_X),   ("val_y",   val_y),
        ("test_X",  test_X),  ("test_y",  test_y),
    ]:
        np.save(os.path.join(out_dir, f"{name}_{tag}.npy"), arr)

    print(f"  Saved -> {out_dir}/ (tag={tag})")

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
        help=f"Path to raw CSV (default: {BORG_CSV})",
    )
    parser.add_argument(
        "--max_rows", type=int, default=500_000,
        help="Max rows to read from CSV (0 = all, default: 500000)",
    )
    parser.add_argument(
        "--lookbacks", type=int, nargs="+",
        default=[288, 1008, 2016],
        help="Lookback window sizes to preprocess (default: 288 1008 2016 → 1d/3.5d/1w at 5min)",
    )
    parser.add_argument(
        "--horizon", type=int, default=288,
        help="Forecast horizon in steps (default: 288 = 1 day at 5min)",
    )
    parser.add_argument(
        "--resample", default=RESAMPLE_FREQ,
        help=f"Pandas resample frequency (default: {RESAMPLE_FREQ}). "
             "At 5min: lookback=288 == 1 day, lookback=2016 == 1 week. "
             "At 1h: lookback=168 == 1 week.",
    )
    parser.add_argument(
        "--val_frac", type=float, default=0.1,
        help="Fraction of sequences for validation (default: 0.1)",
    )
    parser.add_argument(
        "--test_frac", type=float, default=0.2,
        help="Fraction of sequences for test (default: 0.2)",
    )
    parser.add_argument(
        "--out_dir", default=PROCESSED_DIR,
        help=f"Output directory for processed arrays (default: {PROCESSED_DIR})",
    )
    args = parser.parse_args()

    # Warn if resample and lookback combination looks mismatched
    try:
        freq_hours = pd.tseries.frequencies.to_offset(args.resample).nanos / 3.6e12
        for L in args.lookbacks:
            context_hours = L * freq_hours
            if context_hours < 24:
                print(f"  [!] Warning: L={L} at {args.resample} = {context_hours:.1f}h context "
                      f"(less than 1 diurnal cycle — consider larger lookback or coarser resample)")
            elif context_hours > 24 * 14:
                print(f"  [!] Warning: L={L} at {args.resample} = {context_hours/24:.1f} days context "
                      f"(very long — BPTT may struggle)")
    except Exception:
        pass  # offset parsing failed for unusual freq strings, skip warning

    print(f"[borg_data_loader] Loading Borg trace from: {args.csv}")
    df = load_borg(path=args.csv, max_rows=args.max_rows, resample=args.resample)
    print(f"  Loaded {len(df):,} rows | columns: {list(df.columns)}")

    for L in args.lookbacks:
        print(f"\n[preprocess] L={L}, T={args.horizon}")
        preprocess(
            df,
            lookback=L,
            horizon=args.horizon,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            out_dir=args.out_dir,
        )

    print(f"\n[borg_data_loader] Done. Processed arrays saved to {args.out_dir}/")