"""
Revised Figure 6 - readable correlation heatmap.

Purpose:
Responds to the reviewer comment that the original heatmap had unreadable variable labels.
The script regenerates the correlation matrix with larger size, larger fonts, abbreviated labels,
high resolution and rotated labels.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mr_common import load_dataset, ensure_dir

LABEL_MAP = {
    "distance_m": "d",
    "rain_rate_mmph": "Rain",
    "humidity_pct": "Hum",
    "visibility_km": "Vis",
    "Cn2": "Cn2",
    "L_RF_dB": "L_RF",
    "L_FSO_dB": "L_FSO",
    "L_THz_dB": "L_THz",
    "SNR_RF_dB": "SNR_RF",
    "SNR_FSO_dB": "SNR_FSO",
    "SNR_THz_dB": "SNR_THz",
    "C_RF_bps": "C_RF",
    "C_FSO_bps": "C_FSO",
    "C_THz_bps": "C_THz",
    "Eb_RF_J_per_bit": "Eb_RF",
    "Eb_FSO_J_per_bit": "Eb_FSO",
    "Eb_THz_J_per_bit": "Eb_THz",
    "best_channel": "Best",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="diverse_dataset_all_scenarios_20000.csv")
    parser.add_argument("--out", default="results_major_revision/readable_heatmap")
    args = parser.parse_args()

    out = ensure_dir(args.out)
    df = load_dataset(args.dataset)
    numeric = df.select_dtypes(include=[np.number]).copy()
    # Put target at the end if present.
    cols = [c for c in numeric.columns if c != "best_channel"] + (["best_channel"] if "best_channel" in numeric.columns else [])
    numeric = numeric[cols]
    corr = numeric.corr(method="pearson")
    corr.to_csv(out / "correlation_matrix.csv")

    labels = [LABEL_MAP.get(c, c) for c in corr.columns]
    n = len(labels)
    fig_size = max(11, 0.55 * n)

    plt.figure(figsize=(fig_size, fig_size * 0.88))
    im = plt.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="equal")
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Pearson correlation", fontsize=11)

    plt.xticks(range(n), labels, rotation=45, ha="right", fontsize=10)
    plt.yticks(range(n), labels, fontsize=10)
    plt.title("Feature correlation heatmap", fontsize=14, pad=14)

    # Light grid lines for readability.
    plt.gca().set_xticks(np.arange(-.5, n, 1), minor=True)
    plt.gca().set_yticks(np.arange(-.5, n, 1), minor=True)
    plt.grid(which="minor", color="white", linestyle="-", linewidth=0.5)
    plt.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()
    plt.savefig(out / "Figure_6_correlation_heatmap_readable.png", dpi=600, bbox_inches="tight")
    plt.savefig(out / "Figure_6_correlation_heatmap_readable.pdf", bbox_inches="tight")
    plt.close()

    # Also save a label legend to avoid ambiguity in the manuscript.
    legend = pd.DataFrame({"Original variable": list(corr.columns), "Figure label": labels})
    legend.to_csv(out / "Figure_6_label_legend.csv", index=False)
    print(f"[OK] Heatmap saved to {out}")

if __name__ == "__main__":
    main()
