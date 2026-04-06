"""
models/patchtst_model.py  —  Week 3  (Enhanced)
-------------------------------------------------
Pure-PyTorch PatchTST with four novelty upgrades over the baseline:

  1. Multi-Scale Patch Embedding  — two patch granularities fused before the encoder
                                    captures both local wiggles and global trends
  2. Learnable Positional Encoding — replaces fixed sinusoidal; adapts to data
  3. Attention-Weighted Patch Head — soft attention pool over patches before projection
                                    instead of a dumb flatten+linear
  4. Masked Patch Augmentation     — randomly zeros out patches during training
                                    (inspired by MAE) as an implicit regulariser
  + Huber loss                     — more robust to spike-heavy cpu/mem utilisation

Architecture pipeline:
  x (B,L,1)
  → RevIN norm
  → MultiScalePatchEmbed  [scale_1(P1,S1) + scale_2(P2,S2) → concat → project]
  → LearnablePositionalEncoding
  → TransformerEncoder (pre-norm)
  → AttentionWeightedHead → (B, T)
  → RevIN denorm

Reference: Nie et al., "A Time Series is Worth 64 Words", ICLR 2023.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
        x    : (B, L, C)
        mode : 'norm'   — compute & cache stats, apply normalisation
               'denorm' — reverse the normalisation using cached stats
        """
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True)       # (B, 1, C)
            self._std  = x.std(dim=1, keepdim=True) + self.eps
            x = (x - self._mean) / self._std
            if self.affine:
                x = x * self.weight + self.bias
        elif mode == "denorm":
            if self.affine:
                x = (x - self.bias) / (self.weight + self.eps)
            x = x * self._std + self._mean
        return x


# ---------------------------------------------------------------------------
# Novelty 1 — Multi-Scale Patch Embedding
# ---------------------------------------------------------------------------

class MultiScalePatchEmbedding(nn.Module):
    """
    Projects a univariate series at TWO patch granularities and fuses them.

    Scale 1 (fine)  : small patch_len → captures high-freq / local detail
    Scale 2 (coarse): large patch_len → captures low-freq / global trend

    Both scales produce N_fine patches (the coarser scale is interpolated to
    the same sequence length with a 1-D linear interpolation so the Transformer
    sees a single uniform token sequence).

    Input : (B, L)
    Output: (B, N_fine, d_model)
    """

    def __init__(
        self,
        seq_len: int,
        patch_len_fine: int,
        patch_len_coarse: int,
        stride: int,
        d_model: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len_fine   = patch_len_fine
        self.patch_len_coarse = patch_len_coarse
        self.stride           = stride

        self.n_fine   = (seq_len - patch_len_fine)   // stride + 1
        self.n_coarse = (seq_len - patch_len_coarse) // stride + 1

        # Each scale projects to d_model/2; concatenated → d_model
        half = d_model // 2
        self.proj_fine   = nn.Linear(patch_len_fine,   half)
        self.proj_coarse = nn.Linear(patch_len_coarse, half)

        # Fuse: concat(fine, coarse-interpolated) → d_model
        self.fuse = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    @property
    def num_patches(self) -> int:
        return self.n_fine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        fine   = x.unfold(1, self.patch_len_fine,   self.stride)  # (B, N_fine, P1)
        coarse = x.unfold(1, self.patch_len_coarse, self.stride)  # (B, N_coarse, P2)

        fine_emb   = self.proj_fine(fine)    # (B, N_fine,   d/2)
        coarse_emb = self.proj_coarse(coarse)  # (B, N_coarse, d/2)

        # Align coarse to fine length via linear interpolation along token dim
        if self.n_coarse != self.n_fine:
            coarse_emb = coarse_emb.permute(0, 2, 1)           # (B, d/2, N_coarse)
            coarse_emb = F.interpolate(
                coarse_emb, size=self.n_fine, mode="linear", align_corners=False
            )
            coarse_emb = coarse_emb.permute(0, 2, 1)           # (B, N_fine, d/2)

        z = torch.cat([fine_emb, coarse_emb], dim=-1)          # (B, N_fine, d)
        z = self.norm(self.fuse(z))
        return self.drop(z)


# ---------------------------------------------------------------------------
# Novelty 2 — Learnable Positional Encoding
# ---------------------------------------------------------------------------

class LearnablePositionalEncoding(nn.Module):
    """
    Fully learnable positional embedding (one vector per position).
    Unlike sinusoidal PE, parameters are updated by gradient descent and
    can adapt to the statistical structure of the patch sequence.
    """

    def __init__(self, max_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pe  = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.pe.weight, std=0.02)   # small init, like BERT

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d_model)
        N = x.size(1)
        positions = torch.arange(N, device=x.device)
        return self.drop(x + self.pe(positions))


# ---------------------------------------------------------------------------
# Novelty 3 — Attention-Weighted Patch Head
# ---------------------------------------------------------------------------

class AttentionWeightedHead(nn.Module):
    """
    Instead of flattening all patch representations and pushing through one
    large linear layer, we first compute a soft attention score over the N
    patch tokens, take a weighted sum (→ (B, d_model)), then project to T.

    This lets the model focus on the most forecast-relevant patches.

    Input : (B, N, d_model)
    Output: (B, prediction_length)
    """

    def __init__(self, n_patches: int, d_model: int, prediction_length: int, dropout: float = 0.1):
        super().__init__()
        # Score each patch with a learned query vector
        self.attn_score = nn.Linear(d_model, 1, bias=False)
        self.proj       = nn.Linear(d_model, prediction_length)
        self.drop       = nn.Dropout(dropout)
        self.norm       = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, N, d_model)
        weights = torch.softmax(self.attn_score(z), dim=1)   # (B, N, 1)
        pooled  = (weights * z).sum(dim=1)                   # (B, d_model)
        pooled  = self.norm(pooled)
        pooled  = self.drop(pooled)
        return self.proj(pooled)                              # (B, T)


# ---------------------------------------------------------------------------
# Novelty 4 — Masked Patch Augmentation
# ---------------------------------------------------------------------------

class MaskedPatchAugmentation(nn.Module):
    """
    Randomly zeros out entire patch tokens during training (mask_ratio of them).
    Inspired by Masked Autoencoders (He et al., 2022).  Acts as strong
    regularisation and forces the model to use context rather than memorising
    individual patch positions.

    At inference (eval mode) no masking is applied.
    """

    def __init__(self, mask_ratio: float = 0.15):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, N, d_model)
        if not self.training or self.mask_ratio == 0.0:
            return z
        B, N, D = z.shape
        n_mask  = max(1, int(N * self.mask_ratio))
        # Sample random patch indices to mask per batch element
        noise   = torch.rand(B, N, device=z.device)
        ids     = noise.argsort(dim=1)[:, :n_mask]            # (B, n_mask)
        mask    = torch.zeros(B, N, device=z.device)
        mask.scatter_(1, ids, 1.0)                             # 1 = masked
        z = z * (1 - mask.unsqueeze(-1))                       # zero out masked tokens
        return z


# ---------------------------------------------------------------------------
# Full Enhanced PatchTST
# ---------------------------------------------------------------------------

class PatchTST(nn.Module):
    """
    Enhanced PatchTST with multi-scale patching, learnable PE,
    attention-weighted head, and masked patch augmentation.

    Args:
        context_length    : look-back window L
        prediction_length : forecast horizon T
        patch_len         : fine patch size P1 (default 16)
        patch_len_coarse  : coarse patch size P2 (default 32)
        stride            : patch stride shared across scales (default 8)
        d_model           : embedding dimension (default 128)
        n_heads           : number of attention heads (default 8)
        n_layers          : transformer encoder depth (default 3)
        d_ff              : feed-forward hidden dim (default 256)
        dropout           : dropout rate (default 0.2)
        mask_ratio        : fraction of patches masked during training (default 0.15)
    """

    def __init__(
        self,
        context_length: int,
        prediction_length: int,
        patch_len: int        = 16,
        patch_len_coarse: int = 32,
        stride: int           = 8,
        d_model: int          = 128,
        n_heads: int          = 8,
        n_layers: int         = 3,
        d_ff: int             = 256,
        dropout: float        = 0.2,
        mask_ratio: float     = 0.15,
    ):
        super().__init__()
        self.context_length    = context_length
        self.prediction_length = prediction_length

        self.revin = RevIN(num_features=1)

        # Novelty 1: multi-scale patch embedding
        self.patch_embed = MultiScalePatchEmbedding(
            seq_len=context_length,
            patch_len_fine=patch_len,
            patch_len_coarse=patch_len_coarse,
            stride=stride,
            d_model=d_model,
            dropout=dropout,
        )
        n_patches = self.patch_embed.num_patches

        # Novelty 2: learnable positional encoding
        self.pos_enc = LearnablePositionalEncoding(n_patches, d_model, dropout=dropout)

        # Novelty 4: masked patch augmentation (applied before encoder)
        self.patch_mask = MaskedPatchAugmentation(mask_ratio=mask_ratio)

        # Transformer encoder (pre-norm, batch-first)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Novelty 3: attention-weighted head
        self.head = AttentionWeightedHead(n_patches, d_model, prediction_length, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, 1)
        Returns:
            (B, T)
        """
        # ── RevIN normalise ──────────────────────────────────────────────────
        x = self.revin(x, "norm")          # (B, L, 1)

        # ── Multi-scale patch embed ──────────────────────────────────────────
        z = x.squeeze(-1)                  # (B, L)
        z = self.patch_embed(z)            # (B, N, d_model)

        # ── Learnable positional encoding ────────────────────────────────────
        z = self.pos_enc(z)                # (B, N, d_model)

        # ── Masked patch augmentation (training only) ────────────────────────
        z = self.patch_mask(z)             # (B, N, d_model)

        # ── Transformer encoder ──────────────────────────────────────────────
        z = self.encoder(z)                # (B, N, d_model)

        # ── Attention-weighted head ──────────────────────────────────────────
        out = self.head(z)                 # (B, T)

        # ── RevIN denormalise (correctly via the RevIN module) ───────────────
        out = out.unsqueeze(-1)            # (B, T, 1)
        out = self.revin(out, "denorm")    # (B, T, 1)
        out = out.squeeze(-1)              # (B, T)

        return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_patchtst(
    lookback: int,
    horizon: int,
    channel: int        = 0,
    patch_len: int      = 16,
    patch_len_coarse: int = 32,
    stride: int         = 8,
    d_model: int        = 128,
    n_heads: int        = 8,
    n_layers: int       = 3,
    epochs: int         = 50,
    batch_size: int     = 64,
    lr: float           = 1e-4,
    patience: int       = 10,
    mask_ratio: float   = 0.15,
    device: str         = "auto",
) -> dict:
    """
    Train enhanced PatchTST on one channel and return test metrics.

    Args:
        channel: 0 = cpu_util, 1 = mem_util
    """
    set_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ch_name = ["cpu_util", "mem_util"][channel]
    print(f"  [PatchTST+] device={device}  L={lookback}  T={horizon}  ch={ch_name}")

    tag  = f"L{lookback}_T{horizon}"
    proc = "data/processed"

    # Load data — channel-independent: X is (N, L, 1), y is (N, T)
    train_X = torch.from_numpy(np.load(f"{proc}/train_X_{tag}.npy")[:, :, channel:channel+1])
    train_y = torch.from_numpy(np.load(f"{proc}/train_y_{tag}.npy")[:, :, channel])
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
        patch_len_coarse=patch_len_coarse,
        stride=stride,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_model * 2,
        mask_ratio=mask_ratio,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")

    # Huber loss — more robust to the spike patterns in cpu/mem utilisation
    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=len(train_dl), epochs=epochs
    )

    best_val_loss  = float("inf")
    patience_counter = 0
    best_state     = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── train ────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
        train_loss /= len(train_dl)

        # ── validate ─────────────────────────────────────────────────────────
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
            best_val_loss    = val_loss
            best_state       = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    [early stop] epoch {epoch}")
                break

    # ── test ─────────────────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds_list = []
        test_dl = DataLoader(TensorDataset(test_X), batch_size=batch_size)
        for (xb,) in test_dl:
            preds_list.append(model(xb.to(device)).cpu())
        preds = torch.cat(preds_list).numpy()

    trues = test_y.numpy()
    mse, mae = compute_metrics(preds, trues)
    elapsed = time.time() - t0
    print(f"    Test MSE={mse:.4f}  MAE={mae:.4f}  ({elapsed:.1f}s)")
    return {
        "mse": mse, "mae": mae, "elapsed_s": elapsed,
        "best_val_loss": best_val_loss, "n_params": n_params,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback",         type=int,   default=336)
    parser.add_argument("--horizon",          type=int,   default=96)
    parser.add_argument("--patch_len",        type=int,   default=16)
    parser.add_argument("--patch_len_coarse", type=int,   default=32)
    parser.add_argument("--stride",           type=int,   default=8)
    parser.add_argument("--d_model",          type=int,   default=128)
    parser.add_argument("--n_heads",          type=int,   default=8)
    parser.add_argument("--n_layers",         type=int,   default=3)
    parser.add_argument("--epochs",           type=int,   default=50)
    parser.add_argument("--batch_size",       type=int,   default=64)
    parser.add_argument("--lr",               type=float, default=1e-4)
    parser.add_argument("--mask_ratio",       type=float, default=0.15)
    args = parser.parse_args()

    ch_names = ["cpu_util", "mem_util"]
    for ch_idx, ch_name in enumerate(ch_names):
        print(f"\n[Week 3] PatchTST+  channel={ch_name}  L={args.lookback}  T={args.horizon}")
        res = train_patchtst(
            lookback=args.lookback,
            horizon=args.horizon,
            channel=ch_idx,
            patch_len=args.patch_len,
            patch_len_coarse=args.patch_len_coarse,
            stride=args.stride,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            mask_ratio=args.mask_ratio,
        )
        row = {
            "model": "PatchTST+",
            "channel": ch_name,
            "lookback": args.lookback,
            "horizon":  args.horizon,
            **res,
        }
        save_results(row, "results/logs/patchtst.csv")

    print("\n[done] Results appended to results/logs/patchtst.csv")