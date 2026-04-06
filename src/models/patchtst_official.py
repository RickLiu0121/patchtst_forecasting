"""
patchtst_official.py
--------------------
Trains the official PatchTST supervised model (yuqinie98/PatchTST) on ETTm2
in **multivariate** mode: all 7 channels are predicted simultaneously in a
single forward pass.

Architecture highlights (vs. hand-rolled patchtst_model.py):
  - Residual attention across Transformer layers
  - Learnable positional encodings (uniform-random initialised)
  - RevIN with subtract_last support
  - BatchNorm (more stable than LayerNorm for TS) per encoder layer
  - Optional series decomposition (off by default)

Usage:
    python src/models/patchtst_official.py
    python src/models/patchtst_official.py --lookback 336 --horizon 96
    python src/models/patchtst_official.py --epochs 100 --d_model 128 --n_heads 16
"""

import argparse
import os
import sys
import time
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Path setup — allow running from repo root
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))          # src/
sys.path.insert(0, os.path.join(_HERE, "..", ".."))    # repo root

from ett_data_loader import load_ettm2, preprocess, ETT_CSV, FEATURES
from patchtst.PatchTST import Model as PatchTSTModel

OUT_DIR  = "results/figures"
CKPT_DIR = "results/checkpoints"
LOG_DIR  = "results/logs"
for _d in (OUT_DIR, CKPT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def make_configs(args) -> types.SimpleNamespace:
    """Convert CLI args into the namespace that PatchTST Model() expects."""
    cfg = types.SimpleNamespace(
        # data
        enc_in       = len(FEATURES),   # 7 channels
        seq_len      = args.lookback,
        pred_len     = args.horizon,
        # transformer
        e_layers     = args.n_layers,
        n_heads      = args.n_heads,
        d_model      = args.d_model,
        d_ff         = args.d_ff if args.d_ff else args.d_model * 4,
        dropout      = args.dropout,
        fc_dropout   = args.fc_dropout,
        head_dropout = args.head_dropout,
        # patching
        patch_len    = args.patch_len,
        stride       = args.stride,
        padding_patch = 'end',          # pads so all patches are full-length
        # RevIN
        revin        = True,
        affine       = True,
        subtract_last = False,
        # head
        individual   = False,           # shared projection head across channels
        # decomposition (off by default)
        decomposition = False,
        kernel_size  = 25,
    )
    return cfg


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_patchtst_official(args) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg    = make_configs(args)

    print(f"\n[PatchTST-Official]  device={device}  L={args.lookback}  T={args.horizon}"
          f"  d_model={args.d_model}  n_heads={args.n_heads}  n_layers={args.n_layers}"
          f"  patch={args.patch_len}/{args.stride}")

    # ── Data ──────────────────────────────────────────────────────────────────
    tag  = f"L{args.lookback}_T{args.horizon}"
    proc = "data/processed/ettm2"

    # Attempt to load cached arrays; if missing, preprocess on the fly
    train_X_path = f"{proc}/train_X_{tag}.npy"
    if not os.path.exists(train_X_path):
        print("    [preprocess] cached arrays not found — running preprocess() …")
        df = load_ettm2(path=args.csv)
        preprocess(df, lookback=args.lookback, horizon=args.horizon)

    # Shape: (N, L, C) and (N, T, C)  — all 7 channels
    train_X = torch.from_numpy(np.load(f"{proc}/train_X_{tag}.npy"))   # float32
    train_y = torch.from_numpy(np.load(f"{proc}/train_y_{tag}.npy"))
    val_X   = torch.from_numpy(np.load(f"{proc}/val_X_{tag}.npy"))
    val_y   = torch.from_numpy(np.load(f"{proc}/val_y_{tag}.npy"))
    test_X  = torch.from_numpy(np.load(f"{proc}/test_X_{tag}.npy"))
    test_y  = torch.from_numpy(np.load(f"{proc}/test_y_{tag}.npy"))

    print(f"    train={train_X.shape}  val={val_X.shape}  test={test_X.shape}")

    num_workers = min(4, os.cpu_count() or 1)
    train_dl = DataLoader(
        TensorDataset(train_X, train_y),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_dl = DataLoader(
        TensorDataset(val_X, val_y),
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = PatchTSTModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    Parameters: {n_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
    )

    # ── Training loop (no early stopping) ─────────────────────────────────────
    best_val_loss = float("inf")
    best_epoch    = 1
    best_state    = None
    train_losses, val_losses, lr_history = [], [], []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        # train
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)                    # (B, T, C)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # validate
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

    # ── Test ───────────────────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    ckpt_path = os.path.join(CKPT_DIR, f"patchtst_official_L{args.lookback}_T{args.horizon}.pt")
    torch.save({"state_dict": best_state, "epoch": best_epoch, "cfg": cfg}, ckpt_path)
    print(f"    Checkpoint → {ckpt_path}")

    model.eval()
    test_dl = DataLoader(
        TensorDataset(test_X), batch_size=args.batch_size
    )
    preds_list, truth_list = [], []
    with torch.no_grad():
        for (xb,) in test_dl:
            preds_list.append(model(xb.to(device)).cpu().numpy())
    preds = np.concatenate(preds_list)   # (N, T, C)
    truth = test_y.numpy()               # (N, T, C)

    mse = float(np.mean((preds - truth) ** 2))
    mae = float(np.mean(np.abs(preds - truth)))
    elapsed = time.time() - t0

    print(f"\n    Test  MSE={mse:.4f}  MAE={mae:.4f}  ({elapsed:.1f}s)  best_epoch={best_epoch}")

    # Per-channel metrics
    print("\n    Per-channel test metrics:")
    for i, ch in enumerate(FEATURES):
        ch_mse = float(np.mean((preds[:, :, i] - truth[:, :, i]) ** 2))
        ch_mae = float(np.mean(np.abs(preds[:, :, i] - truth[:, :, i])))
        print(f"      {ch:6s}  MSE={ch_mse:.4f}  MAE={ch_mae:.4f}")

    # ── Figures ────────────────────────────────────────────────────────────────
    _plot_training(train_losses, val_losses, lr_history, best_epoch, args)
    _plot_forecast(truth, preds, args)

    return {
        "mse": mse, "mae": mae,
        "best_epoch": best_epoch,
        "elapsed_s": elapsed,
        "lookback": args.lookback,
        "horizon": args.horizon,
        "n_params": n_params,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_training(train_losses, val_losses, lr_history, best_epoch, args):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    epochs_ax = range(1, len(train_losses) + 1)

    ax1.plot(epochs_ax, train_losses, label="train")
    ax1.plot(epochs_ax, val_losses,   label="val")
    ax1.axvline(best_epoch, color="red", lw=1, ls="--", label=f"best={best_epoch}")
    ax1.set_ylabel("MSE loss")
    ax1.legend(fontsize=8)
    ax1.set_title(f"PatchTST-Official training — L={args.lookback} T={args.horizon}")

    ax2.plot(epochs_ax, lr_history, color="orange")
    ax2.set_ylabel("Learning rate")
    ax2.set_xlabel("Epoch")
    ax2.set_yscale("log")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"patchtst_official_training_L{args.lookback}_T{args.horizon}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {path}")


def _plot_forecast(truth, preds, args):
    """One subplot per channel showing the full test set — truth vs forecast."""
    n_channels = len(FEATURES)
    n_pts = truth.shape[0] * truth.shape[1]

    fig, axes = plt.subplots(n_channels, 1, figsize=(14, 3 * n_channels), sharex=True)
    fig.suptitle(
        f"PatchTST-Official forecast — L={args.lookback} T={args.horizon}",
        fontsize=12, y=1.002,
    )

    for i, (ch, ax) in enumerate(zip(FEATURES, axes)):
        flat_truth = truth[:, :, i].ravel()[:n_pts]
        flat_preds = preds[:, :, i].ravel()[:n_pts]
        ch_mse = float(np.mean((flat_truth - flat_preds) ** 2))
        ch_mae = float(np.mean(np.abs(flat_truth - flat_preds)))

        ax.plot(flat_truth, label="truth",    lw=0.7, color="steelblue")
        ax.plot(flat_preds, label="forecast", lw=0.7, color="tomato", alpha=0.85)
        ax.set_ylabel(ch, fontsize=8)
        ax.set_title(f"{ch}  MSE={ch_mse:.4f}  MAE={ch_mae:.4f}", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel("Time step")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, f"patchtst_official_forecast_L{args.lookback}_T{args.horizon}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Official PatchTST (multivariate) on ETTm2"
    )
    # Data
    parser.add_argument("--csv",        default=ETT_CSV)
    parser.add_argument("--lookback",   type=int,   default=336)
    parser.add_argument("--horizon",    type=int,   default=96)
    # Model
    parser.add_argument("--d_model",    type=int,   default=128)
    parser.add_argument("--n_heads",    type=int,   default=16)
    parser.add_argument("--n_layers",   type=int,   default=3)
    parser.add_argument("--d_ff",       type=int,   default=None,
                        help="Feed-forward dim (default: 4 × d_model)")
    parser.add_argument("--patch_len",  type=int,   default=16)
    parser.add_argument("--stride",     type=int,   default=8)
    parser.add_argument("--dropout",    type=float, default=0.2)
    parser.add_argument("--fc_dropout", type=float, default=0.2)
    parser.add_argument("--head_dropout", type=float, default=0.0)
    # Training
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=128)
    parser.add_argument("--lr",         type=float, default=1e-4)
    args = parser.parse_args()

    results = train_patchtst_official(args)

    # Append to log
    import pandas as pd
    log_path = os.path.join(LOG_DIR, "patchtst_official.csv")
    row = {"model": "PatchTST-Official", **results}
    df_new = pd.DataFrame([row])
    if os.path.exists(log_path):
        df_new = pd.concat([pd.read_csv(log_path), df_new], ignore_index=True)
    df_new.to_csv(log_path, index=False)
    print(f"\n[Done] Log → {log_path}  |  Figures → {OUT_DIR}/")


if __name__ == "__main__":
    main()
