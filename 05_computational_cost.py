#!/usr/bin/env python3
"""
05_computational_cost.py

Computational cost analysis for the major revision.

Purpose:
- Measures training time, inference time, inference time per sample,
  peak memory, number of input features, number of retained components,
  and predictive performance.
- Computes accuracy loss relative to the original feature representation
  for each classifier.

Dataset:
- diverse_dataset_all_scenarios_5000.csv

Representations:
- Original
- PCA
- Kernel PCA

Models:
- Random Forest
- XGBoost
- Gradient Boosting
- SVM-RBF
"""

from __future__ import annotations

import argparse
import time
import tracemalloc
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from mr_common import (
    load_dataset,
    prepare_X_y,
    get_base_models,
    make_pipeline,
    evaluate_predictions,
    ensure_dir,
)


def fit_predict_with_cost(pipe, X_train, y_train, X_test):
    """
    Fit a pipeline and measure:
    - training time
    - inference time
    - inference time per sample
    - approximate peak memory via tracemalloc
    """

    tracemalloc.start()

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipe.predict(X_test)
    predict_time = time.perf_counter() - t1

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return y_pred, {
        "Training_time_s": fit_time,
        "Inference_time_s": predict_time,
        "Inference_time_per_sample_ms": 1000.0 * predict_time / max(len(X_test), 1),
        "Peak_memory_MB": peak / (1024.0 * 1024.0),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="diverse_dataset_all_scenarios_5000.csv",
        help="Input dataset CSV file.",
    )

    parser.add_argument(
        "--out",
        default="results_major_revision_5000/computational_cost",
        help="Output folder.",
    )

    parser.add_argument(
        "--feature-mode",
        default="full",
        choices=["full", "environmental_only", "no_link_metrics"],
        help="Feature set to evaluate.",
    )

    parser.add_argument(
        "--components",
        type=int,
        default=6,
        help="Number of PCA / Kernel PCA components.",
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="RBF gamma for Kernel PCA.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of train/test repetitions.",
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
    print("Computational Cost Analysis")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Samples: {len(df)}")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Encoded input features: {X.shape[1]}")
    print(f"Classes: {sorted(y.unique())}")
    print("=" * 80)
    print()

    all_models = get_base_models(
        include_xgb=True,
    )

    # Focused set for paper table
    selected_model_names = [
        "RandomForest",
        "XGBoost",
        "GradientBoosting",
        "SVM_RBF",
    ]

    models = {
        name: all_models[name]
        for name in selected_model_names
        if name in all_models
    }

    representations = [
        "original",
        "pca",
        "kpca",
    ]

    rows = []

    for repeat in range(args.repeats):

        print()
        print("#" * 80)
        print(f"Repeat {repeat + 1}/{args.repeats}")
        print("#" * 80)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.30,
            stratify=y,
            random_state=42 + repeat,
        )

        for model_name, model in models.items():

            for rep in representations:

                print()
                print("-" * 80)
                print(f"Running: model={model_name} | representation={rep}")
                print("-" * 80)

                pipe = make_pipeline(
                    model,
                    representation=rep,
                    n_components=args.components,
                    gamma=args.gamma,
                )

                y_pred, cost = fit_predict_with_cost(
                    pipe,
                    X_train,
                    y_train,
                    X_test,
                )

                metrics = evaluate_predictions(
                    y_test,
                    y_pred,
                )

                if rep == "original":
                    n_output_features = X.shape[1]
                else:
                    n_output_features = args.components

                row = {
                    "Repeat": repeat,
                    "Feature_mode": args.feature_mode,
                    "Model": model_name,
                    "Representation": rep,
                    "Input_features": X.shape[1],
                    "Output_features": n_output_features,
                    "Dimensionality_reduction_ratio": n_output_features / X.shape[1],
                    **cost,
                    **metrics,
                }

                rows.append(row)

                print(
                    f"Accuracy={metrics['Accuracy']:.4f} | "
                    f"F1={metrics['F1_macro']:.4f} | "
                    f"BA={metrics['Balanced_accuracy']:.4f} | "
                    f"Train={cost['Training_time_s']:.4f}s | "
                    f"Infer={cost['Inference_time_s']:.4f}s | "
                    f"Mem={cost['Peak_memory_MB']:.2f}MB"
                )

    raw = pd.DataFrame(rows)

    raw_path = out / f"computational_cost_raw_{args.feature_mode}.csv"

    raw.to_csv(
        raw_path,
        index=False,
    )

    summary = (
        raw
        .groupby(
            [
                "Feature_mode",
                "Model",
                "Representation",
            ],
            as_index=False,
        )
        .agg(
            Input_features=("Input_features", "first"),
            Output_features=("Output_features", "first"),
            Dimensionality_reduction_ratio=("Dimensionality_reduction_ratio", "first"),

            Training_time_s_mean=("Training_time_s", "mean"),
            Training_time_s_std=("Training_time_s", "std"),

            Inference_time_s_mean=("Inference_time_s", "mean"),
            Inference_time_s_std=("Inference_time_s", "std"),

            Inference_time_per_sample_ms_mean=("Inference_time_per_sample_ms", "mean"),
            Inference_time_per_sample_ms_std=("Inference_time_per_sample_ms", "std"),

            Peak_memory_MB_mean=("Peak_memory_MB", "mean"),
            Peak_memory_MB_std=("Peak_memory_MB", "std"),

            Accuracy_mean=("Accuracy", "mean"),
            Accuracy_std=("Accuracy", "std"),

            F1_macro_mean=("F1_macro", "mean"),
            Balanced_accuracy_mean=("Balanced_accuracy", "mean"),
        )
    )

    # Accuracy loss relative to original representation for each model
    original_acc = (
        summary[summary["Representation"] == "original"]
        .set_index("Model")["Accuracy_mean"]
        .to_dict()
    )

    summary["Accuracy_loss_vs_original"] = summary.apply(
        lambda row:
        original_acc.get(row["Model"], np.nan) - row["Accuracy_mean"],
        axis=1,
    )

    summary["Accuracy_loss_vs_original_pct"] = (
        100.0 * summary["Accuracy_loss_vs_original"]
    )

    # Sort for readability
    summary = summary.sort_values(
        by=[
            "Model",
            "Representation",
        ]
    )

    summary_path = out / f"computational_cost_summary_{args.feature_mode}.csv"

    summary.to_csv(
        summary_path,
        index=False,
    )

    # Compact paper-oriented table
    paper_cols = [
        "Model",
        "Representation",
        "Input_features",
        "Output_features",
        "Dimensionality_reduction_ratio",
        "Training_time_s_mean",
        "Inference_time_per_sample_ms_mean",
        "Peak_memory_MB_mean",
        "Accuracy_mean",
        "Accuracy_loss_vs_original_pct",
        "F1_macro_mean",
        "Balanced_accuracy_mean",
    ]

    paper_table = summary[paper_cols].copy()

    paper_table_path = out / f"computational_cost_paper_table_{args.feature_mode}.csv"

    paper_table.to_csv(
        paper_table_path,
        index=False,
    )

    print()
    print("=" * 80)
    print("COMPUTATIONAL COST SUMMARY")
    print("=" * 80)
    print(paper_table)

    print()
    print(f"[OK] Raw results saved to: {raw_path}")
    print(f"[OK] Summary saved to: {summary_path}")
    print(f"[OK] Paper table saved to: {paper_table_path}")


if __name__ == "__main__":
    main()