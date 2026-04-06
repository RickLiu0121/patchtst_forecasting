"""
train_patchtst_borg.py
----------------------
Trains PatchTST on the Google Borg Cluster Workload Trace (2019).

Expected project layout
-----------------------
    project_root/
    ├── models/
    │   ├── __init__.py          (empty file)
    │   ├── PatchTST.py
    │   ├── PatchTST_backbone.py
    │   ├── PatchTST_layers.py
    │   └── RevIN.py
    ├── data/
    │   └── processed/
    │       └── borg/            (produced by borg_data_loader.py)
    ├── checkpoints/borg/        (created automatically)
    └── train_patchtst_borg.py   (this script)

Data
----
    Channels  : cpu_util, mem_util  (C = 2)
    Resolution: 5-min
    Default   : lookback = 2016 (1 week)  |  horizon = 288 (1 day)

PatchTST patch layout (defaults)
---------------------------------
    patch_len = 16, stride = 8
    patch_num = (lookback - patch_len) / stride + 1
              = (2016 - 16) / 8 + 1 = 251 patches

Usage
-----
    python train_patchtst_borg.py                          # L=2016 T=288
    python train_patchtst_borg.py --lookback 288           # L=288  T=288
    python train_patchtst_borg.py --lookback 1008 --horizon 144
    python train_patchtst_borg.py --epochs 30 --batch_size 32 --lr 5e-5
    python train_patchtst_borg.py --no_revin               # disable RevIN
    python train_patchtst_borg.py --decomposition          # STL decomp head
"""

import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Package import — model files must live in a `models/` subdirectory
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

try:
    from patchtst.PatchTST import Model as PatchTSTModel
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Cannot import PatchTST. Make sure the model files are in a 'models/' "
        "package alongside this script, with an empty 'models/__init__.py'.\n"
        f"  Looked in: {ROOT / 'models'}\n"
        f"  Original error: {exc}"
    ) from exc

PROJECT_ROOT  = ROOT.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "borg"
CKPT_DIR      = PROJECT_ROOT / "results" / "checkpoints" / "borg"

# ---------------------------------------------------------------------------
# Config builder
# ---------------------------------------------------------------------------

def build_configs(args) -> types.SimpleNamespace:
    """
    Translate CLI args into the SimpleNamespace that PatchTST.__init__ expects.
    All field names mirror the attributes accessed in PatchTST.py / backbone.
    """
    return types.SimpleNamespace(
        # Data
        enc_in        = 2,           # cpu_util + mem_util
        seq_len       = args.lookback,
        pred_len      = args.horizon,

        # Transformer
        e_layers      = args.e_layers,
        n_heads       = args.n_heads,
        d_model       = args.d_model,
        d_ff          = args.d_ff,
        dropout       = args.dropout,
        fc_dropout    = args.fc_dropout,
        head_dropout  = args.head_dropout,

        # Patching
        patch_len     = args.patch_len,
        stride        = args.stride,
        padding_patch = "end",        # pad the last patch so no context is lost

        # RevIN normalisation
        revin         = not args.no_revin,
        affine        = True,
        subtract_last = False,

        # Optional STL decomposition head
        decomposition = args.decomposition,
        kernel_size   = args.kernel_size,

        # Shared-weight vs. per-channel head
        individual    = args.individual,
    )

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(tag: str, split: str, device: torch.device):
    """Load one (X, y) split from disk and move to device."""
    X = np.load(PROCESSED_DIR / f"{split}_X_{tag}.npy")
    y = np.load(PROCESSED_DIR / f"{split}_y_{tag}.npy")
    X = torch.from_numpy(X).float().to(device)   # (N, L, C)
    y = torch.from_numpy(y).float().to(device)   # (N, T, C)
    return X, y


def make_loaders(tag: str, batch_size: int, device: torch.device):
    train_X, train_y = load_split(tag, "train", device)
    val_X,   val_y   = load_split(tag, "val",   device)
    test_X,  test_y  = load_split(tag, "test",  device)

    train_loader = DataLoader(
        TensorDataset(train_X, train_y),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_X, val_y),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(test_X, test_y),
        batch_size=batch_size,
        shuffle=False,
    )

    print(f"  train : {train_X.shape}  |  val : {val_X.shape}  |  test : {test_X.shape}")
    return train_loader, val_loader, test_loader

# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimiser=None):
    """One forward pass over `loader`. Backprop only when optimiser is given."""
    training = optimiser is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            pred = model(X_batch)              # (B, T, C)
            loss = criterion(pred, y_batch)

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader):
    """Return MSE and MAE over `loader` (in original scaled units)."""
    model.eval()
    all_pred, all_true = [], []
    for X_batch, y_batch in loader:
        pred = model(X_batch)
        all_pred.append(pred.cpu())
        all_true.append(y_batch.cpu())

    pred_cat = torch.cat(all_pred, dim=0)   # (N, T, C)
    true_cat = torch.cat(all_true, dim=0)

    mse = torch.mean((pred_cat - true_cat) ** 2).item()
    mae = torch.mean(torch.abs(pred_cat - true_cat)).item()
    return mse, mae

# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args):
    # ── Device ────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[device] {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    tag = f"L{args.lookback}_T{args.horizon}"
    data_path = PROCESSED_DIR / f"train_X_{tag}.npy"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {data_path}\n"
            f"Run borg_data_loader.py first with --lookbacks {args.lookback} "
            f"--horizon {args.horizon}"
        )

    print(f"\n[data] Loading split tag={tag}")
    train_loader, val_loader, test_loader = make_loaders(tag, args.batch_size, device)

    # ── Model ─────────────────────────────────────────────────────────────
    configs = build_configs(args)

    # Sanity-check patch layout
    patch_num = int((args.lookback - args.patch_len) / args.stride + 1) + 1  # +1 for 'end' padding
    print(f"\n[model] patch_len={args.patch_len}  stride={args.stride}  "
          f"patch_num≈{patch_num}  d_model={args.d_model}  "
          f"n_heads={args.n_heads}  e_layers={args.e_layers}")

    model = PatchTSTModel(configs, max_seq_len=max(patch_num + 10, 1024)).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] Trainable parameters: {n_params:,}")

    # ── Optimiser & scheduler ─────────────────────────────────────────────
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=3,
    )

    # ── Checkpoint dir ────────────────────────────────────────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"best_{tag}.pt"

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"\n[train] Starting — epochs={args.epochs}  "
          f"batch={args.batch_size}  lr={args.lr}")
    print(f"{'Epoch':>6}  {'Train MSE':>10}  {'Val MSE':>10}  "
          f"{'Val MAE':>9}  {'Time':>7}  {'LR':>10}")
    print("-" * 62)

    best_val_mse   = float("inf")
    patience_count = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, criterion, optimiser)
        val_mse, val_mae = evaluate(model, val_loader)
        scheduler.step(val_mse)

        elapsed = time.time() - t0
        lr_now  = optimiser.param_groups[0]["lr"]

        print(f"{epoch:>6}  {train_loss:>10.6f}  {val_mse:>10.6f}  "
              f"{val_mae:>9.6f}  {elapsed:>6.1f}s  {lr_now:>10.2e}")

        # Save best checkpoint
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            patience_count = 0
            torch.save(
                {
                    "epoch":      epoch,
                    "state_dict": model.state_dict(),
                    "val_mse":    val_mse,
                    "val_mae":    val_mae,
                    "args":       vars(args),
                },
                ckpt_path,
            )
            print(f"         ✓ Saved best checkpoint  (val_mse={val_mse:.6f})")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"\n[train] Early stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs).")
                break

    # ── Test evaluation ───────────────────────────────────────────────────
    print(f"\n[test] Loading best checkpoint from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    test_mse, test_mae = evaluate(model, test_loader)
    print(f"\n{'='*40}")
    print(f"  Best val epoch : {ckpt['epoch']}")
    print(f"  Best val MSE   : {ckpt['val_mse']:.6f}")
    print(f"  Best val MAE   : {ckpt['val_mae']:.6f}")
    print(f"  Test MSE       : {test_mse:.6f}")
    print(f"  Test MAE       : {test_mae:.6f}")
    print(f"{'='*40}\n")

    return test_mse, test_mae

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train PatchTST on the Borg cluster trace (5-min resolution)."
    )

    # ── Data ──────────────────────────────────────────────────────────────
    parser.add_argument("--lookback",    type=int,   default=2016,
        help="Lookback window in steps (default: 2016 = 1 week at 5min)")
    parser.add_argument("--horizon",     type=int,   default=288,
        help="Forecast horizon in steps (default: 288 = 1 day at 5min)")

    # ── Model architecture ─────────────────────────────────────────────────
    parser.add_argument("--patch_len",   type=int,   default=16,
        help="Patch length (default: 16)")
    parser.add_argument("--stride",      type=int,   default=8,
        help="Patch stride (default: 8)")
    parser.add_argument("--d_model",     type=int,   default=128,
        help="Transformer embedding dim (default: 128)")
    parser.add_argument("--d_ff",        type=int,   default=256,
        help="Feed-forward hidden dim (default: 256)")
    parser.add_argument("--n_heads",     type=int,   default=16,
        help="Number of attention heads (default: 16)")
    parser.add_argument("--e_layers",    type=int,   default=3,
        help="Number of encoder layers (default: 3)")
    parser.add_argument("--dropout",     type=float, default=0.2,
        help="Attention / residual dropout (default: 0.2)")
    parser.add_argument("--fc_dropout",  type=float, default=0.2,
        help="FC layer dropout (default: 0.2)")
    parser.add_argument("--head_dropout",type=float, default=0.0,
        help="Prediction head dropout (default: 0.0)")
    parser.add_argument("--no_revin",    action="store_true",
        help="Disable RevIN instance normalisation")
    parser.add_argument("--individual",  action="store_true",
        help="Use per-channel (individual) prediction head")
    parser.add_argument("--decomposition", action="store_true",
        help="Use series decomposition (trend + residual) heads")
    parser.add_argument("--kernel_size", type=int,   default=25,
        help="Moving-average kernel size for decomposition (default: 25)")

    # ── Training ──────────────────────────────────────────────────────────
    parser.add_argument("--epochs",      type=int,   default=100,
        help="Maximum training epochs (default: 100)")
    parser.add_argument("--batch_size",  type=int,   default=64,
        help="Batch size (default: 64)")
    parser.add_argument("--lr",          type=float, default=1e-4,
        help="Initial learning rate (default: 1e-4)")
    parser.add_argument("--patience",    type=int,   default=10,
        help="Early-stopping patience in epochs (default: 10)")
    parser.add_argument("--device",      type=str,   default="auto",
        help="Device: 'auto', 'cpu', 'cuda', 'cuda:0', etc. (default: auto)")

    args = parser.parse_args()

    # Validate that d_model is divisible by n_heads
    if args.d_model % args.n_heads != 0:
        parser.error(
            f"--d_model ({args.d_model}) must be divisible by --n_heads ({args.n_heads})"
        )

    train(args)