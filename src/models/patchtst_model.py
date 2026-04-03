"""
models/patchtst_model.py  —  Week 3
--------------------------------------
Pure-PyTorch implementation of PatchTST for univariate time-series forecasting.

Architecture (channel-independent, following the paper):
  1. RevIN  — instance normalisation (learnable affine, applied per channel)
  2. Patching — unfold the look-back window into overlapping patches of size P
  3. Patch projection — linear: (B, N, P) → (B, N, d_model)
  4. Positional encoding — sinusoidal, added to patch embeddings
  5. Transformer encoder — num_layers × (MHA + FFN) with pre-norm
  6. Flatten + linear head — (B, N, d_model) → (B, T)

Reference: Nie et al., "A Time Series is Worth 64 Words", ICLR 2023.

Usage (via scripts/week3_patchtst.sh):
    python src/models/patchtst_model.py --lookback 336 --horizon 96
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import compute_metrics, save_results, set_seed


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class RevIN(nn.Module):
    """
    Reversible Instance Normalisation (Kim et al., 2022).
    Normalises each instance independently; denormalises at output.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias   = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode: str):
        """
        x: (B, L, C)
        mode: 'norm' — compute & store stats, apply normalisation
              'denorm' — reverse the normalisation
        """
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True)          # (B, 1, C)
            self._std  = x.std(dim=1, keepdim=True) + self.eps
            x = (x - self._mean) / self._std
            if self.affine:
                x = x * self.weight + self.bias
        elif mode == "denorm":
            if self.affine:
                x = (x - self.bias) / (self.weight + self.eps)
            x = x * self._std + self._mean
        return x


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)                    # (max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)      # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))            # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, N, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    """
    Splits a univariate time series into overlapping patches and projects
    each patch linearly into d_model dimensions.

    Input:  (B, L)
    Output: (B, N_patches, d_model)
    """

    def __init__(self, patch_len: int, stride: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, L)
        # unfold creates overlapping windows: (B, N, patch_len)
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        x = self.proj(x)       # (B, N, d_model)
        return self.dropout(x)

    @staticmethod
    def num_patches(seq_len: int, patch_len: int, stride: int) -> int:
        return (seq_len - patch_len) // stride + 1


class PatchTST(nn.Module):
    """
    PatchTST — channel-independent patch-based time-series transformer.

    Args:
        context_length: look-back window L
        prediction_length: forecast horizon T
        patch_len: patch size P (default 16)
        stride: patch stride S (default 8)
        d_model: embedding dimension (default 128)
        n_heads: number of attention heads (default 16)
        n_layers: number of transformer encoder layers (default 3)
        d_ff: feed-forward hidden dim (default 256)
        dropout: dropout rate (default 0.2)
    """

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 16,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.context_length   = context_length
        self.prediction_length = prediction_length

        # Pad the input so it aligns to full patches
        n_patches = PatchEmbedding.num_patches(context_length, patch_len, stride)
        self.n_patches = n_patches

        self.revin = RevIN(num_features=1)

        self.patch_embed = PatchEmbedding(patch_len, stride, d_model, dropout)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=n_patches + 1, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,   # (B, N, d_model)
            norm_first=True,    # pre-norm (more stable)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Flatten all patch representations → prediction
        self.head = nn.Linear(n_patches * d_model, prediction_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (B, L, 1)  — one channel at a time (channel-independent)
        Returns:
            (B, T)
        """
        # RevIN normalise
        x = self.revin(x, "norm")          # (B, L, 1)

        # Squeeze channel → (B, L), patch, encode
        z = x.squeeze(-1)                  # (B, L)
        z = self.patch_embed(z)            # (B, N, d_model)
        z = self.pos_enc(z)                # (B, N, d_model)
        z = self.encoder(z)                # (B, N, d_model)

        # Flatten and project to forecast
        z = self.dropout(z.flatten(1))     # (B, N*d_model)
        out = self.head(z)                 # (B, T)

        # RevIN denormalise: expand (B, T) → (B, T, 1) then squeeze back
        out = out.unsqueeze(-1)                       # (B, T, 1)
        # Repeat mean/std to match forecast horizon
        orig_mean = self.revin._mean                  # (B, 1, 1)
        orig_std  = self.revin._std                   # (B, 1, 1)
        if hasattr(self.revin, "affine") and self.revin.affine:
            out = (out - self.revin.bias) / (self.revin.weight + self.revin.eps)
        out = out * orig_std + orig_mean              # (B, T, 1)
        out = out.squeeze(-1)                         # (B, T)

        return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_patchtst(
    lookback: int,
    horizon: int,
    channel: int = 0,
    patch_len: int = 16,
    stride: int = 8,
    d_model: int = 128,
    n_heads: int = 16,
    n_layers: int = 3,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 1e-4,
    patience: int = 10,
    device: str = "auto",
) -> dict:
    """
    Train PatchTST on one channel and return test metrics.

    Args:
        channel: 0 = cpu_util, 1 = mem_util
    """
    set_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ch_name = ["cpu_util", "mem_util"][channel]
    print(f"  [PatchTST] device={device}  L={lookback}  T={horizon}  ch={ch_name}")

    tag = f"L{lookback}_T{horizon}"
    proc = "data/processed"

    # Load data — shape (N, L, 1) for channel-independent processing
    train_X = torch.from_numpy(np.load(f"{proc}/train_X_{tag}.npy")[:, :, channel:channel+1])
    train_y = torch.from_numpy(np.load(f"{proc}/train_y_{tag}.npy")[:, :, channel].squeeze(-1) if False
                               else np.load(f"{proc}/train_y_{tag}.npy")[:, :, channel])
    val_X   = torch.from_numpy(np.load(f"{proc}/val_X_{tag}.npy")[:, :, channel:channel+1])
    val_y   = torch.from_numpy(np.load(f"{proc}/val_y_{tag}.npy")[:, :, channel])
    test_X  = torch.from_numpy(np.load(f"{proc}/test_X_{tag}.npy")[:, :, channel:channel+1])
    test_y  = torch.from_numpy(np.load(f"{proc}/test_y_{tag}.npy")[:, :, channel])

    train_dl = DataLoader(TensorDataset(train_X, train_y), batch_size=batch_size, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(TensorDataset(val_X,   val_y),   batch_size=batch_size, shuffle=False, num_workers=0)

    model = PatchTST(
        context_length=lookback,
        prediction_length=horizon,
        patch_len=patch_len,
        stride=stride,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_model * 2,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")

    criterion = nn.MSELoss()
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
            pred = model(xb)                                # (B, T)
            loss = criterion(pred, yb)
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
        # Run in batches to avoid OOM on large test sets
        preds_list = []
        test_dl = DataLoader(TensorDataset(test_X), batch_size=batch_size)
        for (xb,) in test_dl:
            preds_list.append(model(xb.to(device)).cpu())
        preds = torch.cat(preds_list).numpy()

    trues = test_y.numpy()
    mse, mae = compute_metrics(preds, trues)
    elapsed = time.time() - t0
    print(f"    Test MSE={mse:.4f}  MAE={mae:.4f}  ({elapsed:.1f}s)")
    return {"mse": mse, "mae": mae, "elapsed_s": elapsed,
            "best_val_loss": best_val_loss, "n_params": n_params}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback",   type=int,   default=336)
    parser.add_argument("--horizon",    type=int,   default=96)
    parser.add_argument("--patch_len",  type=int,   default=16)
    parser.add_argument("--stride",     type=int,   default=8)
    parser.add_argument("--d_model",    type=int,   default=128)
    parser.add_argument("--n_heads",    type=int,   default=16)
    parser.add_argument("--n_layers",   type=int,   default=3)
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-4)
    args = parser.parse_args()

    ch_names = ["cpu_util", "mem_util"]
    for ch_idx, ch_name in enumerate(ch_names):
        print(f"\n[Week 3] PatchTST  channel={ch_name}  L={args.lookback}  T={args.horizon}")
        res = train_patchtst(
            lookback=args.lookback,
            horizon=args.horizon,
            channel=ch_idx,
            patch_len=args.patch_len,
            stride=args.stride,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        row = {"model": "PatchTST", "channel": ch_name,
               "lookback": args.lookback, "horizon": args.horizon, **res}
        save_results(row, "results/logs/patchtst.csv")

    print("\n[done] Results appended to results/logs/patchtst.csv")
