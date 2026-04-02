"""
evaluate.py  —  Week 5
-----------------------
Loads all result logs, prints summary tables, identifies the crossover point,
and generates the main result figure for the report.

Usage:
    python src/evaluate.py
    python src/evaluate.py --plot          # also generate figures
    python src/evaluate.py --channel mem_util
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from utils import load_all_results, plot_crossover


def find_crossover(df, channel: str = "cpu_util") -> dict:
    """
    Find the smallest L where PatchTST achieves ≥5% lower MSE than LSTM.

    Returns a dict: {lookback: int, patchtst_mse: float, lstm_mse: float, improvement_pct: float}
    or None if no crossover found.
    """
    ch_df = df[df["channel"] == channel] if "channel" in df.columns else df
    lstm    = ch_df[ch_df["model"] == "LSTM"].set_index("lookback")["mse"]
    patchtst = ch_df[ch_df["model"] == "PatchTST"].set_index("lookback")["mse"]
    common_ls = sorted(set(lstm.index) & set(patchtst.index))

    for L in common_ls:
        pct_improvement = (lstm[L] - patchtst[L]) / lstm[L] * 100
        if pct_improvement >= 5.0:
            return {
                "lookback": L,
                "patchtst_mse": patchtst[L],
                "lstm_mse": lstm[L],
                "improvement_pct": pct_improvement,
            }
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--channel", default="cpu_util")
    args = parser.parse_args()

    df = load_all_results()

    # ---- Summary table ----
    print("\n" + "=" * 70)
    print("  SUMMARY TABLE — MSE by model × look-back window")
    print("=" * 70)
    pivot = df.pivot_table(index="lookback", columns="model", values="mse", aggfunc="mean")
    print(pivot.to_string(float_format="{:.4f}".format))
    pivot.to_csv("results/logs/summary.csv")
    print("\n  Saved to results/logs/summary.csv")

    # ---- Crossover analysis ----
    print(f"\n  Crossover analysis (channel={args.channel}, threshold=5% MSE reduction)")
    result = find_crossover(df, args.channel)
    if result:
        print(f"  ✓ PatchTST crosses over LSTM at L={result['lookback']}")
        print(f"    PatchTST MSE={result['patchtst_mse']:.4f}")
        print(f"    LSTM     MSE={result['lstm_mse']:.4f}")
        print(f"    Improvement: {result['improvement_pct']:.1f}%")
    else:
        print("  ✗ No crossover found — PatchTST did not achieve ≥5% improvement")
        print("    Check that all look-back windows were evaluated.")

    # ---- MAE table ----
    print("\n  MAE table:")
    pivot_mae = df.pivot_table(index="lookback", columns="model", values="mae", aggfunc="mean")
    print(pivot_mae.to_string(float_format="{:.4f}".format))

    # ---- Plot ----
    if args.plot:
        for ch in ["cpu_util", "mem_util"]:
            plot_crossover(df, channel=ch,
                           save_path=f"results/figures/crossover_{ch}.png")


if __name__ == "__main__":
    main()
