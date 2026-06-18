"""
Rule-based baseline experiment.

Purpose:
Responds to reviewer concern that, because labels are generated from a physical rule,
the natural baseline should be the analytical rule itself and simple rule-based policies.

This script compares:
- Max-SNR rule
- Max-capacity rule
- Min-energy-per-bit among feasible links
against the dataset label.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix

from mr_common import load_dataset, ensure_dir, evaluate_predictions

CHANNELS = ["RF", "FSO", "THz"]
MAP = {"RF": 0, "FSO": 1, "THz": 2, 0: 0, 1: 1, 2: 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="diverse_dataset_all_scenarios_20000.csv")
    parser.add_argument("--out", default="results_major_revision/rule_based_baselines")
    parser.add_argument("--snr-min", type=float, default=0.0)
    parser.add_argument("--c-min", type=float, default=1e6)
    args = parser.parse_args()

    out = ensure_dir(args.out)
    df = load_dataset(args.dataset)
    y = df["best_channel"].map(MAP).astype(int).values

    snr = np.vstack([df["SNR_RF_dB"].values, df["SNR_FSO_dB"].values, df["SNR_THz_dB"].values])
    cap = np.vstack([df["C_RF_bps"].values, df["C_FSO_bps"].values, df["C_THz_bps"].values])
    eb = np.vstack([df["Eb_RF_J_per_bit"].values, df["Eb_FSO_J_per_bit"].values, df["Eb_THz_J_per_bit"].values])

    preds = {}
    preds["Max_SNR"] = np.argmax(snr, axis=0)
    preds["Max_capacity"] = np.argmax(cap, axis=0)

    feasible = (snr >= args.snr_min) & (cap >= args.c_min)
    eb_masked = np.where(feasible, eb, np.inf)
    min_eb = np.argmin(eb_masked, axis=0)
    all_invalid = ~feasible.any(axis=0)
    min_eb[all_invalid] = 0
    preds["Min_Eb_feasible_RF_fallback"] = min_eb

    rows = []
    for name, pred in preds.items():
        m = evaluate_predictions(y, pred)
        rows.append({"Rule": name, **m})
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        pd.DataFrame(cm, index=["True_RF", "True_FSO", "True_THz"], columns=["Pred_RF", "Pred_FSO", "Pred_THz"]).to_csv(out / f"confusion_{name}.csv")

    res = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    res.to_csv(out / "rule_based_baseline_results.csv", index=False)

    plt.figure(figsize=(8.5, 5))
    plt.bar(res["Rule"], res["Accuracy"])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Agreement with dataset label")
    plt.title("Rule-based baseline policies")
    plt.tight_layout()
    plt.savefig(out / "rule_based_baseline_accuracy.png", dpi=600, bbox_inches="tight")
    plt.close()

    print(res)
    print(f"[OK] Results saved to {out}")

if __name__ == "__main__":
    main()
