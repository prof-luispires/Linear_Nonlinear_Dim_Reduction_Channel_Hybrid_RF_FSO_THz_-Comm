"""
E8 - Dataset-size robustness experiment.

Purpose:
Responds to the criticism that 1600/2400 samples are too few. This script compares
performance stability across increasing sample sizes sampled from the final 20k dataset.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from mr_common import load_dataset, prepare_X_y, make_pipeline, ensure_dir


def stratified_scenario_label_sample(df, n_total, random_state=42):
    # Preserve scenario and class diversity as much as possible.
    if n_total >= len(df):
        return df.copy()
    group_cols = [c for c in ["scenario", "best_channel"] if c in df.columns]
    if not group_cols:
        return df.sample(n=n_total, random_state=random_state)
    frac = n_total / len(df)
    sampled = df.groupby(group_cols, group_keys=False).apply(
        lambda g: g.sample(n=max(1, int(round(len(g) * frac))), random_state=random_state)
    )
    if len(sampled) > n_total:
        sampled = sampled.sample(n=n_total, random_state=random_state)
    elif len(sampled) < n_total:
        remaining = df.drop(sampled.index)
        extra = remaining.sample(n=n_total - len(sampled), random_state=random_state)
        sampled = pd.concat([sampled, extra], axis=0)
    return sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="diverse_dataset_all_scenarios_20000.csv")
    parser.add_argument("--out", default="results_major_revision/dataset_size_robustness")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2400, 10000, 20000])
    parser.add_argument("--feature-mode", default="full", choices=["full", "environmental_only", "no_link_metrics"])
    parser.add_argument("--components", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.1)
    args = parser.parse_args()

    out = ensure_dir(args.out)
    df_full = load_dataset(args.dataset)
    rows = []
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"}
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }

    for n in args.sizes:
        df = stratified_scenario_label_sample(df_full, min(n, len(df_full)), random_state=42 + n)
        X, y = prepare_X_y(df, feature_mode=args.feature_mode)
        df.to_csv(out / f"sampled_dataset_{len(df)}_{args.feature_mode}.csv", index=False)
        for model_name, model in models.items():
            for rep in ["original", "pca", "kpca"]:
                print(f"[RUN] n={len(df)} | {args.feature_mode} | {model_name} | {rep}")
                pipe = make_pipeline(model, representation=rep, n_components=min(args.components, X.shape[1]), gamma=args.gamma)
                scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
                rows.append({
                    "Feature_mode": args.feature_mode,
                    "Sample_size": len(df),
                    "Model": model_name,
                    "Representation": rep,
                    "Accuracy_mean": float(np.mean(scores["test_accuracy"])),
                    "Accuracy_std": float(np.std(scores["test_accuracy"])),
                    "F1_macro_mean": float(np.mean(scores["test_f1_macro"])),
                    "Balanced_accuracy_mean": float(np.mean(scores["test_balanced_accuracy"])),
                    "n_features_encoded": X.shape[1],
                })

    res = pd.DataFrame(rows)
    res.to_csv(out / f"dataset_size_robustness_{args.feature_mode}.csv", index=False)

    plt.figure(figsize=(9, 5.5))
    for (model, rep), group in res.groupby(["Model", "Representation"]):
        group = group.sort_values("Sample_size")
        plt.errorbar(group["Sample_size"], group["Accuracy_mean"], yerr=group["Accuracy_std"], marker="o", label=f"{model}-{rep}")
    plt.xlabel("Sample size")
    plt.ylabel("Mean accuracy")
    plt.title(f"Dataset-size robustness ({args.feature_mode})")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / f"dataset_size_robustness_{args.feature_mode}.png", dpi=600, bbox_inches="tight")
    plt.close()

    print(res)
    print(f"[OK] Results saved to {out}")

if __name__ == "__main__":
    main()
