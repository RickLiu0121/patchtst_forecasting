"""
ett_data_loader.py
------------------
Loads and preprocesses the ETTm2 (Electricity Transformer Temperature) dataset.

Expected file layout:
    data/raw/ETTm2.csv

Column schema:
    date    – ISO timestamp string (15-minute intervals)
    HUFL    – High UseFul Load
    HULL    – High UseLess Load
    MUFL    – Middle UseFul Load
    MULL    – Middle UseLess Load
    LUFL    – Low UseFul Load
    LULL    – Low UseLess Load
    OT      – Oil Temperature (primary target in most benchmarks)

Dataset facts:
    ~69,680 rows  |  15-min sampling  |  ~2 years (Jul 2016 – Jun 2018)
    Standard benchmark splits: 70% train / 10% val / 20% test

Output layout:
    data/processed/ettm2/scaler_L{L}_T{T}.pkl
    data/processed/ettm2/{train,val,test}_{X,y}_L{L}_T{T}.npy

Usage:
    python src/ett_data_loader.py                         # default L=96 T=96
    python src/ett_data_loader.py --lookbacks 96 192 336  # multiple lookbacks
    python src/ett_data_loader.py --lookbacks 96 --horizon 336
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

RAW_DIR       = "data/raw"
PROCESSED_DIR = os.path.join("data", "processed", "ettm2")   # <-- ETTm2 subfolder
ETT_CSV       = os.path.join(RAW_DIR, "ETTm2.csv")

# All 7 feature columns (OT is the standard single-channel forecast target)
FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]

# Standard benchmark train / val / test fractions
TRAIN_FRAC = 0.7
VAL_FRAC   = 0.1
TEST_FRAC  = 0.2


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_ettm2(path: str = ETT_CSV) -> pd.DataFrame:
    """
    Load ETTm2.csv and return a clean DataFrame with a DatetimeIndex.

    Returns
    -------
    DataFrame with columns: date (index), HUFL, HULL, MUFL, MULL, LUFL, LULL, OT
    Sampling frequency: 15 minutes.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"\n[!] ETTm2 not found at '{path}'.\n"
            "    Download from: https://github.com/zhouhaoyi/ETDataset\n"
            "    and place ETTm2.csv in data/raw/\n"
        )

    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date").sort_index()

    # Validate columns
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df = df[FEATURES].astype(np.float32)

    print(f"  [ETTm2] Loaded {len(df):,} rows  "
          f"({df.index[0]} → {df.index[-1]})")
    for col in FEATURES:
        print(f"  [ETTm2] {col:6s}  min={df[col].min():8.3f}  "
              f"max={df[col].max():8.3f}  mean={df[col].mean():8.3f}")

    return df


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------

def make_sequences(
    series: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slide a window over `series` to produce (X, y) pairs.

    Args:
        series   : (T, C)   float32
        lookback : input window length L
        horizon  : forecast horizon T

    Returns:
        X : (N, L, C)  float32
        y : (N, T, C)  float32
    """
    if series.ndim == 1:
        series = series[:, None]
    T, C = series.shape
    N = T - lookback - horizon + 1
    if N <= 0:
        return (
            np.empty((0, lookback, C), dtype=np.float32),
            np.empty((0, horizon,  C), dtype=np.float32),
        )
    X = np.stack([series[i           : i + lookback]           for i in range(N)]).astype(np.float32)
    y = np.stack([series[i + lookback : i + lookback + horizon] for i in range(N)]).astype(np.float32)
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    lookback:   int   = 96,
    horizon:    int   = 96,
    train_frac: float = TRAIN_FRAC,
    val_frac:   float = VAL_FRAC,
    test_frac:  float = TEST_FRAC,
    out_dir:    str   = PROCESSED_DIR,
) -> dict:
    """
    StandardScale → slide sequences over full series → split by index → save.

    Splitting strategy
    ------------------
    The scaler is fit on raw training rows only (no leakage). Sequences are
    slid over the FULL scaled series before splitting by index so that val/test
    windows have proper lookback context from the preceding period — avoiding
    the cold-start problem that arises when splitting raw rows first.

    Saved files (in data/processed/ettm2/, tagged by L and T):
        scaler_L{L}_T{T}.pkl
        train_X / train_y / val_X / val_y / test_X / test_y  (.npy)

    Returns
    -------
    dict with all arrays and the fitted scaler.
    """
    values = df[FEATURES].values.astype(np.float32)
    n = len(values)

    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))

    # Fit scaler on training rows only
    scaler        = StandardScaler()
    scaled        = np.empty_like(values)
    scaled[:train_end]        = scaler.fit_transform(values[:train_end])
    scaled[train_end:val_end] = scaler.transform(values[train_end:val_end])
    scaled[val_end:]          = scaler.transform(values[val_end:])

    # Slide sequences over full scaled series
    X, y = make_sequences(scaled, lookback, horizon)

    if len(X) == 0:
        raise RuntimeError(
            f"L={lookback} T={horizon}: series too short ({n} rows) "
            "to produce any sequences."
        )

    # Split sequence index chronologically
    n_seq         = len(X)
    train_end_seq = int(n_seq * train_frac)
    val_end_seq   = int(n_seq * (train_frac + val_frac))

    train_X, train_y = X[:train_end_seq],            y[:train_end_seq]
    val_X,   val_y   = X[train_end_seq:val_end_seq], y[train_end_seq:val_end_seq]
    test_X,  test_y  = X[val_end_seq:],              y[val_end_seq:]

    print(f"  [L={lookback} T={horizon}]  "
          f"train={train_X.shape}  val={val_X.shape}  test={test_X.shape}")

    for split_name, arr in [("val", val_X), ("test", test_X)]:
        if len(arr) < 200:
            print(f"  [!] Warning: {split_name} has only {len(arr)} windows.")

    # Save to data/processed/ettm2/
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
    parser = argparse.ArgumentParser(
        description="Load and preprocess the ETTm2 dataset."
    )
    parser.add_argument(
        "--csv", default=ETT_CSV,
        help=f"Path to ETTm2.csv (default: {ETT_CSV})",
    )
    parser.add_argument(
        "--lookbacks", type=int, nargs="+", default=[96],
        help="Lookback window sizes to preprocess (default: 96)",
    )
    parser.add_argument(
        "--horizon", type=int, default=96,
        help="Forecast horizon in steps (default: 96 = 1 day at 15min)",
    )
    parser.add_argument(
        "--out_dir", default=PROCESSED_DIR,
        help=f"Output directory for processed arrays (default: {PROCESSED_DIR})",
    )
    args = parser.parse_args()

    print(f"[ett_data_loader] Loading ETTm2 from: {args.csv}")
    df = load_ettm2(path=args.csv)
    print(f"  {len(df):,} rows | {len(FEATURES)} channels: {FEATURES}\n")

    for L in args.lookbacks:
        print(f"[preprocess] L={L}  T={args.horizon}")
        preprocess(df, lookback=L, horizon=args.horizon, out_dir=args.out_dir)
        print()

    print(f"[ett_data_loader] Done. Arrays saved to {args.out_dir}/")