"""
models/lstm_model.py  —  Week 2
---------------------------------
Seq2Seq LSTM baseline.

Architecture: encoder LSTM → linear projection head.
Channel-independent (matches PatchTST's channel-independent setting for fair comparison).

Usage (via scripts/week2_lstm.sh):
    python src/models/lstm_model.py --lookback 96 --horizon 96
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import compute_metrics, save_results, set_seed


class LSTMForecaster(nn.Module):
    """
    Simple encoder-only LSTM with a linear projection head.

    Input shape:  (batch, lookback, 1)   — one channel at a time
    Output shape: (batch, horizon)
    """

    def __init__(self, input_size: int = 1, hidden_size: int = 128,
                 num_layers: int = 2, horizon: int = 96, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, horizon)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, L, 1)
        out, _ = self.lstm(x)          # (B, L, hidden)
        last = out[:, -1, :]           # (B, hidden) — take final hidden state
        last = self.dropout(last)
        return self.head(last)         # (B, T)


def train_lstm(lookback: int, horizon: int, channel: int = 0,
               hidden_size: int = 128, num_layers: int = 2,
               epochs: int = 50, batch_size: int = 64,
               lr: float = 1e-3, patience: int = 7,
               device: str = "auto") -> dict:
    """
    Train the LSTM on one channel and return test metrics.

    Args:
        lookback:   look-back window L
        horizon:    forecast horizon T
        channel:    0 = cpu_util, 1 = mem_util
        hidden_size, num_layers: LSTM hyperparameters
        epochs, batch_size, lr: training hyperparameters
        patience:   early-stopping patience (in epochs)
        device:     'auto', 'cpu', or 'cuda'
    """
    set_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  [LSTM] device={device}  L={lookback}  T={horizon}  ch={channel}")

    tag = f"L{lookback}_T{horizon}"
    processed = "data/processed"
    train_X = torch.from_numpy(np.load(f"{processed}/train_X_{tag}.npy")[:, :, channel:channel+1])
    train_y = torch.from_numpy(np.load(f"{processed}/train_y_{tag}.npy")[:, :, channel].squeeze(-1))
    val_X   = torch.from_numpy(np.load(f"{processed}/val_X_{tag}.npy")[:, :, channel:channel+1])
    val_y   = torch.from_numpy(np.load(f"{processed}/val_y_{tag}.npy")[:, :, channel].squeeze(-1))
    test_X  = torch.from_numpy(np.load(f"{processed}/test_X_{tag}.npy")[:, :, channel:channel+1])
    test_y  = torch.from_numpy(np.load(f"{processed}/test_y_{tag}.npy")[:, :, channel].squeeze(-1))

    train_dl = DataLoader(TensorDataset(train_X, train_y), batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(TensorDataset(val_X, val_y),   batch_size=batch_size)

    model = LSTMForecaster(hidden_size=hidden_size, num_layers=num_layers, horizon=horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # ---- validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item()
        val_loss /= len(val_dl)

        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  train={train_loss:.4f}  val={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    [early stop] epoch {epoch}")
                break

    # ---- test ----
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(test_X.to(device)).cpu().numpy()
    trues = test_y.numpy()
    mse, mae = compute_metrics(preds, trues)
    elapsed = time.time() - t0
    print(f"    Test MSE={mse:.4f}  MAE={mae:.4f}  ({elapsed:.1f}s)")
    return {"mse": mse, "mae": mae, "elapsed_s": elapsed, "best_val_loss": best_val_loss}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    ch_names = ["cpu_util", "mem_util"]
    rows = []
    for ch_idx, ch_name in enumerate(ch_names):
        print(f"\n[Week 2] LSTM  channel={ch_name}  L={args.lookback}  T={args.horizon}")
        res = train_lstm(args.lookback, args.horizon, channel=ch_idx,
                         hidden_size=args.hidden, num_layers=args.layers,
                         epochs=args.epochs)
        row = {
            "model": "LSTM",
            "channel": ch_name,
            "lookback": args.lookback,
            "horizon": args.horizon,
            **res,
        }
        save_results(row, "results/logs/lstm.csv")
        rows.append(row)

    print("\n[done] Results appended to results/logs/lstm.csv")
