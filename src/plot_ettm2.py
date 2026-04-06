"""
plot_ettm2.py
-------------
Dataset overview visualisation for ETTm2:
  1. Full time-series panel for all 7 channels
  2. 30-day zoom-in on the first month
  3. Correlation heatmap
  4. Distribution (violin) plot
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
from matplotlib.ticker import AutoMinorLocator

OUT_DIR  = "results/figures"
DATA_PATH = "data/raw/ETTm2.csv"

CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
COLORS   = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
            "#9467bd", "#8c564b", "#e377c2"]
LABELS   = {
    "HUFL": "High Useful Load",
    "HULL": "High Useless Load",
    "MUFL": "Mid Useful Load",
    "MULL": "Mid Useless Load",
    "LUFL": "Low Useful Load",
    "LULL": "Low Useless Load",
    "OT":   "Oil Temperature",
}

os.makedirs(OUT_DIR, exist_ok=True)


def load():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df.set_index("date", inplace=True)
    print(f"Loaded ETTm2: {df.shape[0]:,} rows  "
          f"({df.index[0].date()} → {df.index[-1].date()})")
    return df


# ── Figure 1 : Full time-series panel ──────────────────────────────────────
def plot_full(df: pd.DataFrame):
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(18, 14),
                             sharex=True)
    fig.suptitle("ETTm2 – Full Dataset Overview (Jul 2016 – Feb 2018)",
                 fontsize=13, y=1.005, fontweight="bold")

    for ax, ch, color in zip(axes, CHANNELS, COLORS):
        ax.plot(df.index, df[ch], color=color, linewidth=0.5, alpha=0.85)
        ax.set_ylabel(LABELS[ch], fontsize=8, labelpad=4)
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(True, which="major", alpha=0.2)
        ax.grid(True, which="minor", alpha=0.08)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(axes[-1].get_xticklabels(), rotation=25, ha="right", fontsize=8)

    plt.tight_layout()
    out = f"{OUT_DIR}/ettm2_full_overview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Figure 2 : 30-day zoom ─────────────────────────────────────────────────
def plot_zoom(df: pd.DataFrame, days: int = 30):
    zoom = df.iloc[: days * 24 * 4]   # 15-min buckets → 96 per day
    fig, axes = plt.subplots(len(CHANNELS), 1, figsize=(18, 14),
                             sharex=True)
    fig.suptitle(f"ETTm2 – First {days}-Day Zoom (15-min granularity)",
                 fontsize=13, y=1.005, fontweight="bold")

    for ax, ch, color in zip(axes, CHANNELS, COLORS):
        ax.plot(zoom.index, zoom[ch], color=color, linewidth=1.0)
        ax.set_ylabel(LABELS[ch], fontsize=8, labelpad=4)
        ax.grid(True, alpha=0.2)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=5))
    plt.setp(axes[-1].get_xticklabels(), rotation=25, ha="right", fontsize=8)

    plt.tight_layout()
    out = f"{OUT_DIR}/ettm2_zoom_30d.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Figure 3 : Correlation heatmap ─────────────────────────────────────────
def plot_corr(df: pd.DataFrame):
    corr = df[CHANNELS].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = range(len(CHANNELS))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(CHANNELS, rotation=45, ha="right")
    ax.set_yticklabels(CHANNELS)
    ax.set_title("ETTm2 – Variable Correlation Matrix", fontsize=11,
                 fontweight="bold", pad=12)

    for i in range(len(CHANNELS)):
        for j in range(len(CHANNELS)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")

    plt.tight_layout()
    out = f"{OUT_DIR}/ettm2_correlation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Figure 4 : Distribution violin ─────────────────────────────────────────
def plot_distributions(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 6))

    parts = ax.violinplot(
        [df[ch].dropna().values for ch in CHANNELS],
        positions=range(len(CHANNELS)),
        showmedians=True, showextrema=True,
    )

    for pc, color in zip(parts["bodies"], COLORS):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("white")
    parts["cmedians"].set_linewidth(2)

    ax.set_xticks(range(len(CHANNELS)))
    ax.set_xticklabels([LABELS[c] for c in CHANNELS],
                       rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Value")
    ax.set_title("ETTm2 – Channel Value Distributions", fontsize=11,
                 fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    out = f"{OUT_DIR}/ettm2_distributions.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


if __name__ == "__main__":
    df = load()

    print("\nChannel statistics:")
    print(df[CHANNELS].describe().round(3).to_string())

    print("\nGenerating figures...")
    plot_full(df)
    plot_zoom(df, days=30)
    plot_corr(df)
    plot_distributions(df)

    print(f"\n[Done] All 4 figures written to {OUT_DIR}/")
