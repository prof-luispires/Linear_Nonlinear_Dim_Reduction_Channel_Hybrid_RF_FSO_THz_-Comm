#!/usr/bin/env python3
"""
08_rule_based_baseline.py

Analytical rule-based baselines for adaptive channel selection.

Rules:
1. Max-SNR rule
2. Max-capacity rule
3. Minimum energy-per-bit among feasible links

Class mapping:
0 = RF
1 = FSO
2 = THz
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

from mr_common import load_dataset, ensure_dir


DATASET = "diverse_dataset_all_scenarios_5000.csv"
OUTDIR = "results_major_revision_5000/rule_based_baseline"

ensure_dir(OUTDIR)

df = load_dataset(DATASET)

y_true = df["best_channel"].astype(int).values

# ---------------------------------------------------------------------
# Channel metric matrices
# rows: RF, FSO, THz
# columns: samples
# ---------------------------------------------------------------------

snr = np.vstack(
    [
        df["SNR_RF_dB"].values,
        df["SNR_FSO_dB"].values,
        df["SNR_THz_dB"].values,
    ]
)

capacity = np.vstack(
    [
        df["C_RF_bps"].values,
        df["C_FSO_bps"].values,
        df["C_THz_bps"].values,
    ]
)

eb = np.vstack(
    [
        df["Eb_RF_J_per_bit"].values,
        df["Eb_FSO_J_per_bit"].values,
        df["Eb_THz_J_per_bit"].values,
    ]
)

# ---------------------------------------------------------------------
# Rule 1: Max-SNR
# ---------------------------------------------------------------------

pred_max_snr = np.argmax(
    snr,
    axis=0,
)

# ---------------------------------------------------------------------
# Rule 2: Max-capacity
# ---------------------------------------------------------------------

pred_max_capacity = np.argmax(
    capacity,
    axis=0,
)

# ---------------------------------------------------------------------
# Rule 3: Min energy-per-bit among feasible links
# ---------------------------------------------------------------------

SNR_MIN_DB = 0.0
C_MIN_BPS = 1e6

feasible = (
    (snr >= SNR_MIN_DB)
    &
    (capacity >= C_MIN_BPS)
)

eb_masked = np.where(
    feasible,
    eb,
    np.inf,
)

pred_min_eb = np.argmin(
    eb_masked,
    axis=0,
)

# fallback to RF if all links infeasible
all_invalid = ~feasible.any(axis=0)
pred_min_eb[all_invalid] = 0

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

rules = {
    "Max-SNR rule": pred_max_snr,
    "Max-capacity rule": pred_max_capacity,
    "Min-Eb feasible rule": pred_min_eb,
}

rows = []

for name, pred in rules.items():

    acc = accuracy_score(
        y_true,
        pred,
    )

    f1 = f1_score(
        y_true,
        pred,
        average="macro",
        zero_division=0,
    )

    ba = balanced_accuracy_score(
        y_true,
        pred,
    )

    cm = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1, 2],
    )

    report = classification_report(
        y_true,
        pred,
        labels=[0, 1, 2],
        target_names=["RF", "FSO", "THz"],
        zero_division=0,
    )

    rows.append(
        {
            "Rule": name,
            "Accuracy": acc,
            "F1_macro": f1,
            "Balanced_accuracy": ba,
        }
    )

    pd.DataFrame(
        cm,
        index=["True_RF", "True_FSO", "True_THz"],
        columns=["Pred_RF", "Pred_FSO", "Pred_THz"],
    ).to_csv(
        f"{OUTDIR}/confusion_matrix_{name.replace(' ', '_')}.csv"
    )

    with open(
        f"{OUTDIR}/classification_report_{name.replace(' ', '_')}.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report)


results = pd.DataFrame(rows)

results = results.sort_values(
    by="Accuracy",
    ascending=False,
)

results.to_csv(
    f"{OUTDIR}/analytical_rule_baselines.csv",
    index=False,
)

print()
print("Analytical rule-based baselines")
print(results)

print()
print("DONE")