"""
models/patchtst_model.py  —  Week 3
--------------------------------------
PatchTST forecaster using the official Hugging Face Transformers implementation.
Model: ibm-granite/granite-timeseries-patchtst (616K params, Apache-2.0)

Channel-independent: each channel is passed separately (same as the paper).

Usage (via scripts/week3_patchtst.sh):
    python src/models/patchtst_model.py --lookback 336 --horizon 96
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    PatchTSTConfig,
    PatchTSTForPrediction,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import compute_metrics, save_results, set_seed


def build_patchtst(lookback: int, horizon: int,
                   patch_len: int = 16, stride: int = 8,
                   d_model: int = 128, n_heads: int = 16,
                   n_layers: int = 3, dropout: float = 0.2) -> PatchTSTForPrediction:
    """
    Build a PatchTST model from scratch using the HF config.

    Key config choices (matching the paper's PatchTST/42 defaults):
        patch_length = 16, stride = 8 → N ≈ L/8 patches
        d_model = 128, num_attention_heads = 16, num_hidden_layers = 3
        channel_attention = False  ← channel-independent

    To use the IBM pre-trained checkpoint instead:
        model = PatchTSTForPrediction.from_pretrained(
            "ibm-granite/granite-timeseries-patchtst",
            prediction_length=horizon,
            context_length=lookback,
            ignore_mismatched_sizes=True,
        )
    """
    config = PatchTSTConfig(
        num_input_channels=1,       # channel-independent: 1 channel at a time
        context_length=lookback,
        patch_length=patch_len,
        stride=stride,
        prediction_length=horizon,
        d_model=d_model,
        num_attention_heads=n_heads,
        num_hidden_layers=n_layers,
        ffn_dim=d_model * 2,
        dropout=dropout,
        attention_dropout=dropout,
        channel_attention=False,    # channel-independent (paper default)
        norm="batchnorm",           # BatchNorm outperforms LayerNorm for TS
        pre_norm=True,
        positional_encoding_type="sincos",
        use_cls_token=False,
        distribution_output="student_t",  # allows probabilistic output later
        loss="mse",
    )
    return PatchTSTForPrediction(config)


def train_patchtst(lookback: int, horizon: int, channel: int = 0,
                   patch_len: int = 16, stride: int = 8,
                   epochs: int = 50, batch_size: int = 64,
                   lr: float = 1e-4, patience: int = 10,
                   use_pretrained: bool = False,
                   device: str = "auto") -> dict:
    """
    Train PatchTST on one channel and return test metrics.

    Args:
        use_pretrained: if True, load IBM granite checkpoint as starting point
    """
    set_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ch_name = ["cpu_util", "mem_util"][channel]
    print(f"  [PatchTST] device={device}  L={lookback}  T={horizon}  ch={ch_name}")

    tag = f"L{lookback}_T{horizon}"
    processed = "data/processed"

    # Load preprocessed data — shape (N, L, 1) for HF PatchTST
    train_X = torch.from_numpy(np.load(f"{processed}/train_X_{tag}.npy")[:, :, channel:channel+1])
    train_y = torch.from_numpy(np.load(f"{processed}/train_y_{tag}.npy")[:, :, channel:channel+1])
    val_X   = torch.from_numpy(np.load(f"{processed}/val_X_{tag}.npy")[:, :, channel:channel+1])
    val_y   = torch.from_numpy(np.load(f"{processed}/val_y_{tag}.npy")[:, :, channel:channel+1])
    test_X  = torch.from_numpy(np.load(f"{processed}/test_X_{tag}.npy")[:, :, channel:channel+1])
    test_y  = torch.from_numpy(np.load(f"{processed}/test_y_{tag}.npy")[:, :, channel:channel+1])

    # HF PatchTST expects (batch, time, channels) — already in that shape
    train_dl = DataLoader(TensorDataset(train_X, train_y), batch_size=batch_size, shuffle=True)
    val_dl   = DataLoader(TensorDataset(val_X, val_y),   batch_size=batch_size)

    # Build or load model
    if use_pretrained:
        print("    Loading IBM granite-timeseries-patchtst checkpoint ...")
        model = PatchTSTForPrediction.from_pretrained(
            "ibm-granite/granite-timeseries-patchtst",
            prediction_length=horizon,
            context_length=lookback,
            num_input_channels=1,
            ignore_mismatched_sizes=True,
        )
    else:
        model = build_patchtst(lookback, horizon, patch_len, stride)

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=len(train_dl), epochs=epochs
    )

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
            # HF PatchTST: pass past_values=(B,L,C) and future_values=(B,T,C)
            out = model(past_values=xb, future_values=yb)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # ---- validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += model(past_values=xb, future_values=yb).loss.item()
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
        # Inference: no future_values needed — model generates predictions
        out = model(past_values=test_X.to(device))
        # out.prediction_outputs: (B, T, C) point forecasts
        preds = out.prediction_outputs.cpu().numpy()[:, :, 0]

    trues = test_y.numpy()[:, :, 0]
    mse, mae = compute_metrics(preds, trues)
    elapsed = time.time() - t0
    print(f"    Test MSE={mse:.4f}  MAE={mae:.4f}  ({elapsed:.1f}s)")
    return {"mse": mse, "mae": mae, "elapsed_s": elapsed, "best_val_loss": best_val_loss,
            "n_params": n_params}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int, default=336)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--pretrained", action="store_true",
                        help="Start from IBM granite checkpoint")
    args = parser.parse_args()

    ch_names = ["cpu_util", "mem_util"]
    for ch_idx, ch_name in enumerate(ch_names):
        print(f"\n[Week 3] PatchTST  channel={ch_name}  L={args.lookback}  T={args.horizon}")
        res = train_patchtst(
            args.lookback, args.horizon, channel=ch_idx,
            patch_len=args.patch_len, stride=args.stride,
            epochs=args.epochs, use_pretrained=args.pretrained,
        )
        row = {
            "model": "PatchTST",
            "channel": ch_name,
            "lookback": args.lookback,
            "horizon": args.horizon,
            **res,
        }
        save_results(row, "results/logs/patchtst.csv")

    print("\n[done] Results appended to results/logs/patchtst.csv")
