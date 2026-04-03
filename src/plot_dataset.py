import os
import sys
import matplotlib.pyplot as plt

# Ensure we can import from src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_loader import load_borg, BORG_CSV

def plot_dataset(max_rows=0):
    """
    Loads the parsed dataset and generates a time series plot for both CPU and Memory.
    """
    print(f"[plot_dataset] Loading data from {BORG_CSV} (max_rows={max_rows})...")
    df = load_borg(path=BORG_CSV, max_rows=max_rows)
    
    if df.empty:
        print("[!] No data loaded. Cannot generate plot.")
        return

    print(f"[plot_dataset] Generating plot for {len(df)} time buckets...")
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    # Plot CPU channel
    axes[0].plot(df["timestamp"], df["cpu_util"], color="#1f77b4", linewidth=1.5)
    axes[0].set_title("Google Borg Trace: CPU Utilization", fontsize=14)
    axes[0].set_ylabel("Resource Usage")
    axes[0].grid(True, alpha=0.3)

    # Plot Memory channel
    axes[1].plot(df["timestamp"], df["mem_util"], color="#ff7f0e", linewidth=1.5)
    axes[1].set_title("Google Borg Trace: Memory Utilization", fontsize=14)
    axes[1].set_xlabel("Time (5-minute buckets)")
    axes[1].set_ylabel("Resource Usage")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save to the existing results/figures folder
    out_dir = "results/figures"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dataset_overview.png")
    
    fig.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n[plot_dataset] Successfully saved time series plot to: {out_path}\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot the raw Google Borg Dataset")
    parser.add_argument("--max_rows", type=int, default=0, help="Max rows to read (0 = all)")
    args = parser.parse_args()
    
    plot_dataset(max_rows=args.max_rows)
