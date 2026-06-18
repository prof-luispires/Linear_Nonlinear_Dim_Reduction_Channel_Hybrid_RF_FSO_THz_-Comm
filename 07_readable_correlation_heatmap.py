#!/usr/bin/env python3
"""
07_readable_correlation_heatmap.py

Readable Figure 6 for the paper.
Only physical/environmental/channel variables are included.
Scenario and sub-regime dummy variables are excluded.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mr_common import load_dataset, ensure_dir

DATASET = "diverse_dataset_all_scenarios_5000.csv"
OUTDIR = "results_heatmap"
ensure_dir(OUTDIR)

df = load_dataset(DATASET)

cols = [
    "distance_m",
    "rain_rate_mmph",
    "humidity_pct",
    "visibility_km",
    "Cn2",
    "L_RF_dB",
    "L_FSO_dB",
    "L_THz_dB",
    "SNR_RF_dB",
    "SNR_FSO_dB",
    "SNR_THz_dB",
    "C_RF_bps",
    "C_FSO_bps",
    "C_THz_bps",
    "Eb_RF_J_per_bit",
    "Eb_FSO_J_per_bit",
    "Eb_THz_J_per_bit",
]

label_map = {
    "distance_m": "d",
    "rain_rate_mmph": "Rain",
    "humidity_pct": "Humidity",
    "visibility_km": "Visibility",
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
}

X = df[cols].copy()
corr = X.corr(method="pearson")
corr.to_csv(f"{OUTDIR}/Figure6_correlation_matrix.csv")

labels = [label_map[c] for c in corr.columns]

plt.figure(figsize=(11, 9))

im = plt.imshow(
    corr.values,
    vmin=-1,
    vmax=1,
    cmap="coolwarm",
    aspect="equal"
)

cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
cbar.set_label("Pearson correlation", fontsize=12)
cbar.ax.tick_params(labelsize=11)

plt.xticks(
    range(len(labels)),
    labels,
    rotation=45,
    ha="right",
    fontsize=11
)

plt.yticks(
    range(len(labels)),
    labels,
    fontsize=11
)


# valores numéricos apenas se forem relevantes
for i in range(len(labels)):
    for j in range(len(labels)):
        value = corr.values[i, j]
        if abs(value) >= 0.70:
            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="black"
            )

plt.tight_layout()

plt.savefig(
    f"{OUTDIR}/Figure_6_revised_correlation_heatmap.png",
    dpi=600,
    bbox_inches="tight"
)

plt.savefig(
    f"{OUTDIR}/Figure_6_revised_correlation_heatmap.pdf",
    bbox_inches="tight"
)

plt.close()

# Top correlations
pairs = []

for i in range(len(corr.columns)):
    for j in range(i):
        pairs.append({
            "Feature_1": corr.columns[i],
            "Feature_2": corr.columns[j],
            "Correlation": corr.iloc[i, j],
            "Abs_correlation": abs(corr.iloc[i, j])
        })

top_corr = pd.DataFrame(pairs).sort_values(
    by="Abs_correlation",
    ascending=False
)

top_corr.to_csv(
    f"{OUTDIR}/Figure6_top_correlations.csv",
    index=False
)

print()
print("Top correlations:")
print(top_corr.head(20))
print()
print("Saved:")
print(f"{OUTDIR}/Figure_6_revised_correlation_heatmap.png")
print(f"{OUTDIR}/Figure_6_revised_correlation_heatmap.pdf")
print("DONE")