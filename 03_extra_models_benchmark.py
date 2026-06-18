#!/usr/bin/env python3
"""
03_extra_models_benchmark.py

Additional classifier benchmark for the major revision.

Purpose:
- Responds to reviewer request for additional ML models beyond RF and SVM.
- Includes XGBoost, Gradient Boosting, MLP, Logistic Regression, Decision Tree,
  Random Forest, SVM-RBF and Majority baseline.
- Compares Original, PCA and Kernel PCA feature representations.

Dataset:
- diverse_dataset_all_scenarios_5000.csv
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from mr_common import (
    load_dataset,
    prepare_X_y,
    get_base_models,
    make_pipeline,
    ensure_dir,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="diverse_dataset_all_scenarios_5000.csv",
        help="Input dataset CSV file.",
    )

    parser.add_argument(
        "--out",
        default="results_major_revision_5000/extra_models",
        help="Output folder.",
    )

    parser.add_argument(
        "--feature-mode",
        default="full",
        choices=["full", "environmental_only", "no_link_metrics"],
        help="Feature configuration.",
    )

    parser.add_argument(
        "--components",
        type=int,
        default=6,
        help="Number of PCA/Kernel PCA components.",
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="RBF gamma for Kernel PCA.",
    )

    args = parser.parse_args()

    out = ensure_dir(args.out)

    df = load_dataset(args.dataset)

    X, y = prepare_X_y(
        df,
        feature_mode=args.feature_mode,
    )

    print()
    print("=" * 80)
    print("Extra Models Benchmark")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Samples: {len(df)}")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Encoded features: {X.shape[1]}")
    print(f"Classes: {sorted(y.unique())}")
    print("=" * 80)
    print()

    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=1,
        random_state=42,
    )

    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
    }

    models = get_base_models(
        include_xgb=True,
    )

    rows = []
    all_scores = []

    for model_name, model in models.items():

        # Majority baseline only makes sense in original representation
        if model_name == "Majority":
            representations = ["original"]
        else:
            representations = ["original", "pca", "kpca"]

        for rep in representations:

            print()
            print("-" * 80)
            print(f"Running: feature_mode={args.feature_mode} | representation={rep} | model={model_name}")
            print("-" * 80)

            pipe = make_pipeline(
                model,
                representation=rep,
                n_components=args.components,
                gamma=args.gamma,
            )

            scores = cross_validate(
                pipe,
                X,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
            )

            row = {
                "Feature_mode": args.feature_mode,
                "Representation": rep,
                "Model": model_name,
                "Accuracy_mean": float(np.mean(scores["test_accuracy"])),
                "Accuracy_std": float(np.std(scores["test_accuracy"])),
                "F1_macro_mean": float(np.mean(scores["test_f1_macro"])),
                "F1_macro_std": float(np.std(scores["test_f1_macro"])),
                "Balanced_accuracy_mean": float(np.mean(scores["test_balanced_accuracy"])),
                "Balanced_accuracy_std": float(np.std(scores["test_balanced_accuracy"])),
                "n_features_encoded": X.shape[1],
                "n_samples": len(X),
            }

            rows.append(row)

            score_df = pd.DataFrame(
                {
                    "Feature_mode": args.feature_mode,
                    "Representation": rep,
                    "Model": model_name,
                    "Accuracy": scores["test_accuracy"],
                    "F1_macro": scores["test_f1_macro"],
                    "Balanced_accuracy": scores["test_balanced_accuracy"],
                }
            )

            all_scores.append(score_df)

            print(
                f"Accuracy={row['Accuracy_mean']:.4f} ± {row['Accuracy_std']:.4f} | "
                f"F1={row['F1_macro_mean']:.4f} | "
                f"BA={row['Balanced_accuracy_mean']:.4f}"
            )

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(
        by="Accuracy_mean",
        ascending=False,
    )

    all_scores_df = pd.concat(
        all_scores,
        ignore_index=True,
    )

    summary_path = out / f"extra_models_summary_{args.feature_mode}.csv"
    scores_path = out / f"extra_models_all_scores_{args.feature_mode}.csv"

    summary.to_csv(
        summary_path,
        index=False,
    )

    all_scores_df.to_csv(
        scores_path,
        index=False,
    )

    # Plot accuracy
    plt.figure(figsize=(13, 6))

    labels = (
        summary["Representation"].astype(str)
        + "_"
        + summary["Model"].astype(str)
    )

    plt.bar(
        labels,
        summary["Accuracy_mean"],
        yerr=summary["Accuracy_std"],
        capsize=3,
    )

    plt.xticks(
        rotation=55,
        ha="right",
    )

    plt.ylabel("Accuracy")
    plt.title(f"Additional Classifier Benchmark ({args.feature_mode})")
    plt.ylim(0.0, 1.05)
    plt.tight_layout()

    fig_path = out / f"extra_models_accuracy_{args.feature_mode}.png"

    plt.savefig(
        fig_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(summary)
    print()
    print(f"[OK] Summary saved to: {summary_path}")
    print(f"[OK] All scores saved to: {scores_path}")
    print(f"[OK] Figure saved to: {fig_path}")


if __name__ == "__main__":
    main()