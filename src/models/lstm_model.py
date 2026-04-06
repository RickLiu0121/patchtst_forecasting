"""
LSTM baseline forecaster (pure PyTorch).

Architecture: encoder LSTM with soft attention over hidden states
→ dropout → linear projection head.
Channel-independent (matches PatchTST setting for fair comparison).

Improvements over v1:
  - Uses StandardScaler from data_loader.py (loaded from scaler_{tag}.pkl)
  - Soft attention pooling over all LSTM hidden states (not just last step)
  - Orthogonal initialisation on LSTM recurrent weights
  - ReduceLROnPlateau scheduler
  - num_workers on DataLoaders
  - Best-state checkpoint saved to disk
  - RMSE reported alongside MAE (consistent with SARIMA baseline)
  - Full figure suite: training curves, forecast overlay, diagnostics
  - compute_metrics called with (trues, preds) — conventional order

Tuned defaults (small dataset — ~470 train windows at hourly Borg):
  lookback     48   (2 diurnal cycles; 168 causes BPTT collapse at this data size)
  horizon      24   (1 day ahead — beyond this direct LSTM error compounds)
  hidden       32   (~4k params; matched to dataset size — 256 causes mean-prediction collapse)
  layers        1   (single layer avoids gradient attenuation on short sequences)
  batch_size   32   (14 gradient steps/epoch vs 7 at batch=64; more signal per epoch)
  lr          1e-3  (aggressive start needed to escape mean-prediction basin)
  patience     15   (allows multiple LR drops before early stop)
  dropout     0.0   (no regularisation needed at this model/data scale)
  attention   off   (attention init to uniform weights causes zero-context at small hidden)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_squared_error, mean_absolute_error

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import compute_metrics, save_results, set_seed

OUT_DIR   = "results/figures"
CKPT_DIR  = "results/checkpoints"
CH_NAMES  = ["cpu_util", "mem_util"]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """
    Encoder LSTM with optional soft attention pooling.

    use_attention=True  : weighted sum over all hidden states — better for
                          long lookbacks with large hidden size (>=128).
    use_attention=False : use only the final hidden state — more stable for
                          small datasets / small hidden sizes where attention
                          initialises to uniform weights and produces a
                          near-zero context vector that stalls training.

    Input:  (B, L, 1)
    Output: (B, T)
    """

    def __init__(
        self,
        input_size:    int   = 1,
        hidden_size:   int   = 32,
        num_layers:    int   = 1,
        horizon:       int   = 24,
        dropout:       float = 0.0,
        use_attention: bool  = False,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        if use_attention:
            self.attn = nn.Linear(hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_size, horizon)

        self._init_weights()

    def _init_weights(self):
        """Orthogonal init on recurrent weights; Xavier on input weights."""
        for name, param in self.lstm.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 1)
        hidden, _ = self.lstm(x)               # (B, L, hidden)
        if self.use_attention:
            scores  = self.attn(hidden).squeeze(-1)          # (B, L)
            weights = F.softmax(scores, dim=1)               # (B, L)
            context = (hidden * weights.unsqueeze(-1)).sum(dim=1)  # (B, hidden)
        else:
            context = hidden[:, -1, :]         # (B, hidden) — last step only
        return self.head(self.dropout(context))              # (B, T)


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_training_curves(
    train_losses: list,
    val_losses:   list,
    lr_history:   list,
    channel:      str,
    best_epoch:   int,
):
    """Loss curves + LR schedule on a shared time axis."""
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(epochs, train_losses, label="Train loss", color="#1f77b4")
    ax1.plot(epochs, val_losses,   label="Val loss",   color="#ff7f0e")
    ax1.axvline(best_epoch, color="green", linewidth=0.8,
                linestyle="--", label=f"Best epoch ({best_epoch})")
    ax1.set_ylabel("MSE Loss")
    ax1.set_title(f"Training Curves — LSTM — {channel}")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.25)

    ax2.semilogy(epochs, lr_history, color="#9467bd")
    ax2.set_ylabel("Learning Rate (log)")
    ax2.set_xlabel("Epoch")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/lstm_training_{channel}.png")


def plot_forecast(
    trues:    np.ndarray,
    preds:    np.ndarray,
    channel:  str,
    rmse:     float,
    mae:      float,
    smape:    float,
):
    """
    Two-panel forecast figure:
      Top    - ground truth vs prediction overlay (first 500 horizon steps)
      Bottom - residuals bar chart
    """
    n = min(len(trues.ravel()), 500)
    t = trues.ravel()[:n]
    p = preds.ravel()[:n]
    r = t - p

    fig = plt.figure(figsize=(14, 7))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.08)
    ax_top = fig.add_subplot(gs[0])
    ax_res = fig.add_subplot(gs[1], sharex=ax_top)

    ax_top.plot(t, color="#1f77b4", linewidth=1.2, label="Ground Truth")
    ax_top.plot(p, color="#ff7f0e", linewidth=1.2,
                linestyle="--", label="LSTM Forecast")
    ax_top.set_ylabel(f"{channel} utilisation (normalised)")
    ax_top.set_title(
        f"LSTM Forecast vs Ground Truth — {channel}\n"
        f"RMSE={rmse:.4f}   MAE={mae:.4f}   sMAPE={smape:.1f}%",
        fontsize=10,
    )
    ax_top.legend(fontsize=8)
    ax_top.grid(True, alpha=0.25)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_res.bar(range(n), r, color="#1f77b4", alpha=0.4, width=0.8)
    ax_res.axhline(0, color="black", linewidth=0.8)
    ax_res.set_ylabel("Residual")
    ax_res.set_xlabel(f"Flattened test steps (first {n} shown)")
    ax_res.grid(True, alpha=0.25)

    _save(fig, f"{OUT_DIR}/lstm_forecast_{channel}.png")


def plot_diagnostics(
    trues:   np.ndarray,
    preds:   np.ndarray,
    channel: str,
):
    """2x2 diagnostics: scatter, residual histogram, residuals over time, cumulative AE."""
    t = trues.ravel()
    p = preds.ravel()
    r = t - p
    n = min(len(r), 2000)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Forecast Diagnostics — LSTM — {channel}", fontsize=11, y=1.01)

    # Predicted vs actual
    ax  = axes[0, 0]
    lim = max(t[:n].max(), p[:n].max()) * 1.05
    ax.scatter(t[:n], p[:n], alpha=0.2, s=5, color="#1f77b4")
    ax.plot([t[:n].min(), lim], [t[:n].min(), lim],
            "r--", linewidth=1, label="Perfect forecast")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Residual histogram
    ax = axes[0, 1]
    ax.hist(r[:n], bins=60, color="#ff7f0e", alpha=0.7, density=True)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(r[:n].mean(), color="red", linewidth=1, linestyle="--",
               label=f"Mean={r[:n].mean():.4f}")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

    # Residuals over time
    ax = axes[1, 0]
    ax.plot(r[:n], color="#1f77b4", linewidth=0.7, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.fill_between(range(n), r[:n], alpha=0.12, color="#1f77b4")
    ax.set_xlabel("Test step")
    ax.set_ylabel("Residual")
    ax.set_title("Residuals Over Time")
    ax.grid(True, alpha=0.25)

    # Cumulative absolute error
    ax = axes[1, 1]
    ax.plot(np.cumsum(np.abs(r[:n])), color="#ff7f0e", linewidth=1.5)
    ax.set_xlabel("Test step")
    ax.set_ylabel("Cumulative |error|")
    ax.set_title("Cumulative Absolute Error")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/lstm_diagnostics_{channel}.png")


def plot_summary_bar(results: list):
    """Compare RMSE / MAE / MAPE across all channels."""
    if not results:
        return

    channels = [r["channel"] for r in results]
    specs = [
        ("rmse",  "RMSE",      "#1f77b4"),
        ("mae",   "MAE",       "#ff7f0e"),
        ("smape", "sMAPE (%)", "#2ca02c"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle("Channel Comparison — LSTM Forecast", fontsize=11)

    for ax, (key, label, color) in zip(axes, specs):
        vals = [r[key] for r in results]
        bars = ax.bar(channels, vals, color=color, alpha=0.8, width=0.5)
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
        ax.set_title(label)
        ax.set_ylabel(label)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save(fig, f"{OUT_DIR}/lstm_summary.png")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_lstm(
    lookback:      int   = 48,     # 2 diurnal cycles at hourly resolution
    horizon:       int   = 24,     # 1 day ahead
    channel:       int   = 0,
    hidden_size:   int   = 32,     # ~4k params — matched to ~470 train windows
    num_layers:    int   = 1,      # single layer; avoids gradient attenuation
    epochs:        int   = 100,
    batch_size:    int   = 32,     # 14 gradient steps/epoch — more signal
    lr:            float = 1e-3,   # aggressive start to escape mean-prediction
    patience:      int   = 15,     # allows multiple LR halvings before stopping
    dropout:       float = 0.0,    # no regularisation needed at this scale
    use_attention: bool  = False,  # disabled — causes collapse at hidden=32
    device:        str   = "auto",
) -> dict:
    """Train the LSTM on one channel and return test metrics + figures."""
    set_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ch_name = CH_NAMES[channel]
    tag     = f"L{lookback}_T{horizon}"
    proc    = "data/processed"

    print(f"\n  [LSTM] ch={ch_name}  device={device}  L={lookback}  T={horizon}  "
          f"hidden={hidden_size}  layers={num_layers}  attention={use_attention}")

    # ------------------------------------------------------------------ #
    # Load data                                                            #
    # ------------------------------------------------------------------ #
    train_X = np.load(f"{proc}/train_X_{tag}.npy")[:, :, channel:channel+1].astype(np.float32)
    train_y = np.load(f"{proc}/train_y_{tag}.npy")[:, :, channel].astype(np.float32)
    val_X   = np.load(f"{proc}/val_X_{tag}.npy")[:, :, channel:channel+1].astype(np.float32)
    val_y   = np.load(f"{proc}/val_y_{tag}.npy")[:, :, channel].astype(np.float32)
    test_X  = np.load(f"{proc}/test_X_{tag}.npy")[:, :, channel:channel+1].astype(np.float32)
    test_y  = np.load(f"{proc}/test_y_{tag}.npy")[:, :, channel].astype(np.float32)

    # ------------------------------------------------------------------ #
    # Load original data_loader Standard Scaler                            #
    # ------------------------------------------------------------------ #
    import pickle
    with open(f"{proc}/scaler_{tag}.pkl", "rb") as f:
        global_scaler = pickle.load(f)

    # ------------------------------------------------------------------ #
    # DataLoaders                                                          #
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # Model, optimiser, scheduler                                          #
    # ------------------------------------------------------------------ #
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
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )

    # ------------------------------------------------------------------ #
    # Training loop                                                        #
    # ------------------------------------------------------------------ #
    best_val_loss    = float("inf")
    best_epoch       = 1
    patience_counter = 0
    best_state       = None
    train_losses, val_losses, lr_history = [], [], []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # Train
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

        # Validate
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
            best_val_loss    = val_loss
            best_epoch       = epoch
            patience_counter = 0
            best_state       = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    [early stop] epoch {epoch}  best_epoch={best_epoch}")
                break

    # ------------------------------------------------------------------ #
    # Checkpoint best state to disk                                        #
    # ------------------------------------------------------------------ #
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = f"{CKPT_DIR}/lstm_{ch_name}_{tag}.pt"
    torch.save(best_state, ckpt_path)
    print(f"    Checkpoint -> {ckpt_path}")

    # ------------------------------------------------------------------ #
    # Test evaluation (inverse-transform back to original raw bounds)      #
    # ------------------------------------------------------------------ #
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds_norm = model(torch.from_numpy(test_X).to(device)).cpu().numpy()

    ch_mean  = global_scaler.mean_[channel]
    ch_scale = global_scaler.scale_[channel]

    preds = (preds_norm * ch_scale) + ch_mean
    trues = (test_y    * ch_scale) + ch_mean

    rmse = np.sqrt(mean_squared_error(trues.ravel(), preds.ravel()))
    mae  = mean_absolute_error(trues.ravel(), preds.ravel())

    # sMAPE — symmetric, bounded 0-200%, safe near zero actuals
    smape = np.mean(
        2 * np.abs(preds.ravel() - trues.ravel())
        / (np.abs(trues.ravel()) + np.abs(preds.ravel()) + 1e-8)
    ) * 100

    elapsed = time.time() - t0
    print(f"\n    Test RMSE={rmse:.4f}  MAE={mae:.4f}  sMAPE={smape:.2f}%  ({elapsed:.1f}s)")

    # ------------------------------------------------------------------ #
    # Figures                                                              #
    # ------------------------------------------------------------------ #
    print(f"    Generating figures...")
    plot_training_curves(train_losses, val_losses, lr_history,
                         ch_name, best_epoch)
    plot_forecast(trues, preds, ch_name, rmse, mae, smape)
    plot_diagnostics(trues, preds, ch_name)

    return dict(
        channel=ch_name,
        rmse=rmse, mae=mae, smape=smape,
        elapsed_s=elapsed,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LSTM forecaster baseline on Borg trace data."
    )
    parser.add_argument("--lookback",    type=int,   default=48,   help="Lookback window (default: 48 = 2 days hourly)")
    parser.add_argument("--horizon",     type=int,   default=24,   help="Forecast horizon (default: 24 = 1 day hourly)")
    parser.add_argument("--hidden",      type=int,   default=32,   help="LSTM hidden size (default: 32)")
    parser.add_argument("--layers",      type=int,   default=1,    help="LSTM layer count (default: 1)")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--dropout",     type=float, default=0.0)
    parser.add_argument("--attention",   action="store_true", default=False,
                        help="Enable soft attention pooling (default: off — unstable at small hidden size)")
    parser.add_argument("--device",      type=str,   default="auto")
    args = parser.parse_args()

    results = []
    for ch_idx, ch_name in enumerate(CH_NAMES):
        print(f"\n[LSTM] channel={ch_name}  L={args.lookback}  T={args.horizon}")
        res = train_lstm(
            lookback=args.lookback,
            horizon=args.horizon,
            channel=ch_idx,
            hidden_size=args.hidden,
            num_layers=args.layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            dropout=args.dropout,
            use_attention=args.attention,
            device=args.device,
        )
        results.append(res)
        save_results(
            {"model": "LSTM", "lookback": args.lookback,
             "horizon": args.horizon, **res},
            "results/logs/lstm.csv",
        )

    if results:
        plot_summary_bar(results)
        print(f"\n{'='*55}")
        print("Final Summary")
        print(f"{'='*55}")
        for r in results:
            print(f"  {r['channel']:12s}  RMSE={r['rmse']:.4f}  "
                  f"MAE={r['mae']:.4f}  sMAPE={r['smape']:.1f}%  "
                  f"best_epoch={r['best_epoch']}")

    print(f"\n[Done] Logs -> results/logs/lstm.csv  |  Figures -> {OUT_DIR}/\n")