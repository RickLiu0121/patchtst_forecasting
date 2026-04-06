"""
lstm_forecaster.py
------------------
LSTM baseline forecaster on ETTm2 (pure PyTorch).

Architecture : encoder LSTM with soft attention over hidden states
               → dropout → linear projection head.
               Channel-independent (one model per channel).

Changes vs. original
---------------------
* Adam  → AdamW  (weight_decay=1e-4)          — L2 regularisation
* lr    1e-3 → 3e-4                            — slower start, prevents epoch-1 overfit
* dropout 0.2 → 0.3                            — more regularisation for LL channels
* scheduler patience 3 → 5                    — gives LR more room before halving
* early-stop removed                           — always runs full epoch count
* hidden_size 128 → 256                        — more capacity for high-variance FL channels
* lookback 96 → 168                            — one full week at hourly resolution
* safe sMAPE (handles negative-mean channels)
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from new_data_loader import load_ettm2, ETT_CSV, FEATURES
from utils import save_results

OUT_DIR   = "results/figures"
CKPT_DIR  = "results/checkpoints"
LOG_DIR   = "results/logs"
for d in (OUT_DIR, CKPT_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """Seq-to-vec LSTM with optional soft attention over all hidden states."""

    def __init__(
        self,
        input_size:  int = 1,
        hidden_size: int = 256,   # ← was 128
        num_layers:  int = 2,
        horizon:     int = 96,
        dropout:     float = 0.3, # ← was 0.2
        use_attention: bool = True,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.hidden_size   = hidden_size

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_fc  = nn.Linear(hidden_size, 1)
        self.dropout  = nn.Dropout(dropout)
        self.head     = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, L, 1)
        out, _ = self.lstm(x)           # (B, L, H)

        if self.use_attention:
            scores  = self.attn_fc(out).squeeze(-1)     # (B, L)
            weights = torch.softmax(scores, dim=-1)      # (B, L)
            context = (weights.unsqueeze(-1) * out).sum(dim=1)  # (B, H)
        else:
            context = out[:, -1, :]     # last hidden state

        return self.head(self.dropout(context))          # (B, T)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class ZScoreScaler:
    """Per-channel zero-mean unit-variance scaler (fit on training data only)."""

    def __init__(self):
        self.mean: float = 0.0
        self.std:  float = 1.0

    def fit(self, arr: np.ndarray) -> "ZScoreScaler":
        self.mean = float(arr.mean())
        self.std  = float(arr.std()) or 1.0
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.mean) / self.std

    def inverse(self, arr: np.ndarray) -> np.ndarray:
        return arr * self.std + self.mean


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def make_windows(
    series: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window split: X=(N,L,1) float32, y=(N,T) float32."""
    X, y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback : i + lookback + horizon])
    X = np.array(X, dtype=np.float32)[:, :, None]
    y = np.array(y, dtype=np.float32)
    return X, y


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def safe_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Symmetric MAPE that handles zero/negative denominators.
    Returns NaN when the series is degenerate (all zeros).
    """
    denom = np.abs(y_true) + np.abs(y_pred)
    mask  = denom > 1e-8
    if not mask.any():
        return float("nan")
    return float(np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_lstm(
    series:      pd.Series,
    channel:     str,
    lookback:    int   = 168,  # ← was 96 — one full week at 1h resolution
    horizon:     int   = 96,
    hidden_size: int   = 256,  # ← was 128
    num_layers:  int   = 2,
    dropout:     float = 0.3,  # ← was 0.2
    use_attention: bool = True,
    lr:          float = 3e-4, # ← was 1e-3
    epochs:      int   = 50,
    batch_size:  int   = 128,
    val_frac:    float = 0.1,
    test_frac:   float = 0.2,
    device:      str   = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:

    print(f"\n  [LSTM] ch={channel}  device={device}  L={lookback}  T={horizon}"
          f"  hidden={hidden_size}  layers={num_layers}  attention={use_attention}")

    # ── Splits ───────────────────────────────────────────────────────────────
    vals  = series.values.astype(np.float64)
    n     = len(vals)
    n_test = int(n * test_frac)
    n_val  = int(n * val_frac)
    n_train = n - n_test - n_val

    train_raw = vals[:n_train]
    val_raw   = vals[n_train : n_train + n_val]
    test_raw  = vals[n_train + n_val :]

    scaler = ZScoreScaler().fit(train_raw)
    train_s = scaler.transform(train_raw)
    val_s   = scaler.transform(val_raw)
    test_s  = scaler.transform(test_raw)

    # ── Windows ──────────────────────────────────────────────────────────────
    train_X, train_y = make_windows(train_s, lookback, horizon)
    val_X,   val_y   = make_windows(val_s,   lookback, horizon)
    test_X,  test_y  = make_windows(test_s,  lookback, horizon)

    num_workers = min(4, os.cpu_count() or 1)
    train_dl = DataLoader(
        TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )
    val_dl = DataLoader(
        TensorDataset(torch.from_numpy(val_X), torch.from_numpy(val_y)),
        batch_size=batch_size,
        num_workers=num_workers, pin_memory=(device == "cuda"),
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = LSTMForecaster(
        hidden_size=hidden_size,
        num_layers=num_layers,
        horizon=horizon,
        dropout=dropout,
        use_attention=use_attention,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Parameters : {n_params:,}  |  train windows: {len(train_X)}")

    criterion = nn.MSELoss()

    # AdamW replaces Adam — built-in weight decay decoupled from LR
    optimizer = torch.optim.AdamW(     # ← was Adam
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,             # ← new: L2 regularisation
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,                    # ← was 3
        min_lr=1e-6,
    )

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_loss    = float("inf")
    best_epoch       = 1
    best_state       = None
    train_losses, val_losses, lr_history = [], [], []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item()
        val_loss /= len(val_dl)

        current_lr = optimizer.param_groups[0]["lr"]
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        lr_history.append(current_lr)
        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"    epoch {epoch:3d}  train={train_loss:.4f}  "
                  f"val={val_loss:.4f}  lr={current_lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best checkpoint
    model.load_state_dict(best_state)
    ckpt_path = os.path.join(CKPT_DIR, f"lstm_{channel}_L{lookback}_T{horizon}.pt")
    torch.save({"state_dict": best_state, "epoch": best_epoch}, ckpt_path)
    print(f"    Checkpoint -> {ckpt_path}")

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.eval()
    preds_s, truth_s = [], []
    test_dl = DataLoader(
        TensorDataset(torch.from_numpy(test_X), torch.from_numpy(test_y)),
        batch_size=batch_size,
    )
    with torch.no_grad():
        for xb, yb in test_dl:
            preds_s.append(model(xb.to(device)).cpu().numpy())
            truth_s.append(yb.numpy())

    preds_s = np.concatenate(preds_s)
    truth_s = np.concatenate(truth_s)

    # Inverse-scale to original units
    preds = scaler.inverse(preds_s)
    truth = scaler.inverse(truth_s)

    rmse  = float(np.sqrt(np.mean((truth - preds) ** 2)))
    mae   = float(np.mean(np.abs(truth - preds)))
    smape = safe_smape(truth, preds)   # safe for negative-mean channels
    elapsed = time.time() - t0

    print(f"\n    Test RMSE={rmse:.4f}  MAE={mae:.4f}  sMAPE={smape:.2f}%  ({elapsed:.1f}s)")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("    Generating figures...")
    _plot_training(train_losses, val_losses, lr_history, best_epoch, channel)
    _plot_forecast(truth, preds, channel, rmse, mae)
    _plot_diagnostics(truth, preds, channel)

    return {
        "channel":    channel,
        "rmse":       rmse,
        "mae":        mae,
        "smape":      smape,
        "best_epoch": best_epoch,
        "elapsed_s":  elapsed,
        "lookback":   lookback,
        "horizon":    horizon,
        "hidden":     hidden_size,
        "dropout":    dropout,
        "lr":         lr,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_training(train_losses, val_losses, lr_history, best_epoch, channel):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, label="train")
    ax1.plot(epochs, val_losses,   label="val")
    ax1.axvline(best_epoch, color="red", lw=1, ls="--", label=f"best epoch={best_epoch}")
    ax1.set_ylabel("MSE loss")
    ax1.legend(fontsize=8)
    ax1.set_title(f"Training — {channel}")

    ax2.plot(epochs, lr_history, color="orange")
    ax2.set_ylabel("Learning rate")
    ax2.set_xlabel("Epoch")
    ax2.set_yscale("log")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"lstm_training_{channel}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def _plot_forecast(truth, preds, channel, rmse, mae):
    fig, ax = plt.subplots(figsize=(14, 4))
    flat_truth = truth.ravel()
    flat_preds = preds.ravel()
    n = min(len(flat_truth), 2000)
    ax.plot(flat_truth[:n], label="truth",    lw=0.8, color="steelblue")
    ax.plot(flat_preds[:n], label="forecast", lw=0.8, color="tomato", alpha=0.85)
    ax.set_title(f"Forecast — {channel}   RMSE={rmse:.4f}  MAE={mae:.4f}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"lstm_forecast_{channel}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def _plot_diagnostics(truth, preds, channel):
    residuals = truth.ravel() - preds.ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(residuals, bins=60, color="steelblue", edgecolor="none")
    axes[0].axvline(0, color="red", lw=1)
    axes[0].set_title(f"Residual distribution — {channel}")

    axes[1].scatter(preds.ravel()[:2000], residuals[:2000], s=2, alpha=0.3)
    axes[1].axhline(0, color="red", lw=1)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals vs. predicted")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"lstm_diagnostics_{channel}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def _plot_summary(results: list[dict]):
    channels = [r["channel"] for r in results]
    rmses    = [r["rmse"]    for r in results]
    maes     = [r["mae"]     for r in results]

    x = np.arange(len(channels))
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.35
    ax.bar(x - w/2, rmses, w, label="RMSE", color="steelblue")
    ax.bar(x + w/2, maes,  w, label="MAE",  color="tomato")
    ax.set_xticks(x)
    ax.set_xticklabels(channels)
    ax.set_title("LSTM — all channels")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "lstm_summary.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LSTM forecaster for ETTm2")
    parser.add_argument("--channels",    nargs="+", default=FEATURES)
    parser.add_argument("--lookback",    type=int,   default=168)   # ← was 96
    parser.add_argument("--horizon",     type=int,   default=96)
    parser.add_argument("--hidden",      type=int,   default=256)   # ← was 128
    parser.add_argument("--layers",      type=int,   default=2)
    parser.add_argument("--dropout",     type=float, default=0.3)   # ← was 0.2
    parser.add_argument("--lr",          type=float, default=3e-4)  # ← was 1e-3
    parser.add_argument("--epochs",      type=int,   default=50)
    parser.add_argument("--batch_size",  type=int,   default=128)
    parser.add_argument("--no_attention",action="store_true")
    parser.add_argument("--csv",         default=ETT_CSV)
    args = parser.parse_args()

    print(f"[LSTM] Loading ETTm2 from {args.csv}")
    df = load_ettm2(path=args.csv)

    results = []
    for ch in args.channels:
        print(f"\n[LSTM] channel={ch}  L={args.lookback}  T={args.horizon}")
        r = train_lstm(
            series       = df[ch],
            channel      = ch,
            lookback     = args.lookback,
            horizon      = args.horizon,
            hidden_size  = args.hidden,
            num_layers   = args.layers,
            dropout      = args.dropout,
            use_attention= not args.no_attention,
            lr           = args.lr,
            epochs       = args.epochs,
            batch_size   = args.batch_size,
        )
        results.append(r)

    if len(results) > 1:
        _plot_summary(results)

    print("\n" + "=" * 60)
    print("Final Summary")
    print("=" * 60)
    for r in results:
        smape_str = f"{r['smape']:.1f}%" if not np.isnan(r["smape"]) else "n/a*"
        print(f"  {r['channel']:<6}  RMSE={r['rmse']:.4f}  MAE={r['mae']:.4f}"
              f"  sMAPE={smape_str}  best_epoch={r['best_epoch']}")
    if any(np.isnan(r["smape"]) for r in results):
        print("  * sMAPE undefined for channels with zero/near-zero mean")

    log_path = os.path.join(LOG_DIR, "lstm.csv")
    save_results(results, log_path)
    print(f"\n[Done] Logs -> {log_path}  |  Figures -> {OUT_DIR}/")


if __name__ == "__main__":
    main()