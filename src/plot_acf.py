import os
import sys
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

# Ensure we can import from src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import load_borg, BORG_CSV

def plot_autocorrelation(max_rows=0):
    """
    Loads the parsed dataset and generates an Autocorrelation (ACF) plot 
    for both the original and differenced series to reveal lingering patterns.
    """
    print(f"Loading data from {BORG_CSV} (max_rows={max_rows})...")
    df = load_borg(path=BORG_CSV, max_rows=max_rows)
    
    if df.empty:
        print("[!] No data loaded. Cannot generate plot.")
        return

    # Focus on CPU utilization for the ACF example to keep it clean
    cpu = df["cpu_util"]
    cpu_diff = cpu.diff().dropna()

    print(f"Generating Autocorrelation plot for {len(cpu)} time buckets...")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # 1. ACF of Original Series
    plot_acf(cpu, ax=axes[0], lags=50, title="Autocorrelation (Original CPU Series)")
    axes[0].set_ylabel("Correlation Score")
    axes[0].grid(True, alpha=0.3)

    # 2. ACF of Differenced Series
    plot_acf(cpu_diff, ax=axes[1], lags=50, title="Autocorrelation (First-Differenced CPU Series)")
    axes[1].set_xlabel("Lags (Past 5-minute buckets)")
    axes[1].set_ylabel("Correlation Score")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save to the existing results/figures folder
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "autocorrelation_acf_plot.png")
    
    fig.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSuccessfully saved Autocorrelation (ACF) plot to: {out_path}\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot Autocorrelation (ACF) for Google Borg Dataset")
    parser.add_argument("--max_rows", type=int, default=0, help="Max rows to read (0 = all)")
    args = parser.parse_args()
    
    plot_autocorrelation(max_rows=args.max_rows)
