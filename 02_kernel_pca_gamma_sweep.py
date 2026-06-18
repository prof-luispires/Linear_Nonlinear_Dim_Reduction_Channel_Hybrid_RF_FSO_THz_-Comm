"""
E3 - Kernel PCA RBF-gamma sensitivity analysis.

Purpose:
Responds to reviewers who argued that Kernel PCA may have performed poorly due to
suboptimal RBF gamma selection.
"""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.decomposition import KernelPCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from mr_common import load_dataset, prepare_X_y, ensure_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="diverse_dataset_all_scenarios_20000.csv")
    parser.add_argument("--out", default="results_major_revision/kernel_pca_gamma_sweep")
    parser.add_argument("--feature-mode", default="full", choices=["full", "environmental_only", "no_link_metrics"])
    parser.add_argument("--components", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10])
    args = parser.parse_args()

    out = ensure_dir(args.out)
    df = load_dataset(args.dataset)
    X, y = prepare_X_y(df, feature_mode=args.feature_mode)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"}

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
    }

    rows = []
    for model_name, model in models.items():
        for n_comp in args.components:
            if n_comp > X.shape[1]:
                continue
            for gamma in args.gammas:
                print(f"[RUN] {args.feature_mode} | {model_name} | KPCA components={n_comp} gamma={gamma}")
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("kpca", KernelPCA(n_components=n_comp, kernel="rbf", gamma=gamma)),
                    ("clf", model),
                ])
                scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
                rows.append({
                    "Feature_mode": args.feature_mode,
                    "Model": model_name,
                    "KPCA_components": n_comp,
                    "Gamma": gamma,
                    "Accuracy_mean": float(np.mean(scores["test_accuracy"])),
                    "Accuracy_std": float(np.std(scores["test_accuracy"])),
                    "F1_macro_mean": float(np.mean(scores["test_f1_macro"])),
                    "Balanced_accuracy_mean": float(np.mean(scores["test_balanced_accuracy"])),
                    "n_features_encoded": X.shape[1],
                    "n_samples": len(X),
                })

    res = pd.DataFrame(rows).sort_values("Accuracy_mean", ascending=False)
    res.to_csv(out / f"kernel_pca_gamma_sweep_{args.feature_mode}.csv", index=False)

    # Compact plot: best accuracy per gamma for each model.
    plt.figure(figsize=(9, 5.5))
    for model_name in sorted(res["Model"].unique()):
        tmp = res[res["Model"] == model_name].groupby("Gamma", as_index=False)["Accuracy_mean"].max()
        plt.semilogx(tmp["Gamma"], tmp["Accuracy_mean"], marker="o", label=model_name)
    plt.xlabel("RBF gamma")
    plt.ylabel("Best mean accuracy across KPCA components")
    plt.title(f"Kernel PCA gamma sensitivity ({args.feature_mode})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / f"kernel_pca_gamma_sweep_{args.feature_mode}.png", dpi=600, bbox_inches="tight")
    plt.close()

    print(res.head(20))
    print(f"[OK] Results saved to {out}")

if __name__ == "__main__":
    main()
