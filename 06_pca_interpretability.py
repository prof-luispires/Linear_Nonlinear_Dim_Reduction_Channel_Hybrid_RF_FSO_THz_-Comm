#!/usr/bin/env python3
"""
06_pca_interpretability.py

PCA interpretability analysis for the major revision.

Purpose:
- Supports the claim that PCA captures physically meaningful structures.
- Computes Explained Variance Ratio (EVR), cumulative EVR and PCA loadings.
- Extracts the most relevant features contributing to each principal component.
- Produces tables and figures suitable for manuscript revision.

Dataset:
- diverse_dataset_all_scenarios_5000.csv
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from mr_common import (
    load_dataset,
    prepare_X_y,
    ensure_dir,
)


def interpret_feature_group(feature_name: str) -> str:
    """
    Assigns a broad physical interpretation to each feature.
    """

    f = feature_name.lower()

    if "distance" in f:
        return "Link distance / propagation range"

    if "rain" in f:
        return "Rain-induced attenuation"

    if "humidity" in f:
        return "Humidity / THz molecular absorption"

    if "visibility" in f:
        return "Optical visibility / FSO attenuation"

    if "cn2" in f:
        return "Atmospheric turbulence"

    if "snr_rf" in f or "l_rf" in f or "c_rf" in f or "eb_rf" in f:
        return "RF link-quality metric"

    if "snr_fso" in f or "l_fso" in f or "c_fso" in f or "eb_fso" in f:
        return "FSO link-quality metric"

    if "snr_thz" in f or "l_thz" in f or "c_thz" in f or "eb_thz" in f:
        return "THz link-quality metric"

    if "scenario" in f:
        return "Scenario descriptor"

    return "Other / encoded variable"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="diverse_dataset_all_scenarios_5000.csv",
        help="Input dataset CSV file.",
    )

    parser.add_argument(
        "--out",
        default="results_major_revision_5000/pca_interpretability",
        help="Output folder.",
    )

    parser.add_argument(
        "--feature-mode",
        default="full",
        choices=["full", "environmental_only", "no_link_metrics"],
        help="Feature set used for PCA.",
    )

    parser.add_argument(
        "--components",
        type=int,
        default=12,
        help="Maximum number of principal components to analyse.",
    )

    parser.add_argument(
        "--top-loadings",
        type=int,
        default=10,
        help="Number of top absolute loadings per component.",
    )

    args = parser.parse_args()

    out = ensure_dir(args.out)

    df = load_dataset(args.dataset)

    X, y = prepare_X_y(
        df,
        feature_mode=args.feature_mode,
    )

    feature_names = list(X.columns)

    print()
    print("=" * 80)
    print("PCA Interpretability Analysis")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Samples: {len(df)}")
    print(f"Feature mode: {args.feature_mode}")
    print(f"Encoded features: {X.shape[1]}")
    print("=" * 80)
    print()

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    n_comp = min(
        args.components,
        X.shape[1],
    )

    pca = PCA(
        n_components=n_comp,
        random_state=42,
    )

    pca.fit(X_scaled)

    # ----------------------------------------------------------------------
    # EVR table
    # ----------------------------------------------------------------------

    evr = pd.DataFrame(
        {
            "PC": [f"PC{i + 1}" for i in range(n_comp)],
            "Explained_variance_ratio": pca.explained_variance_ratio_,
            "Cumulative_EVR": np.cumsum(pca.explained_variance_ratio_),
        }
    )

    evr_path = out / f"pca_evr_{args.feature_mode}.csv"

    evr.to_csv(
        evr_path,
        index=False,
    )

    # ----------------------------------------------------------------------
    # Loadings table
    # ----------------------------------------------------------------------

    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i + 1}" for i in range(n_comp)],
    )

    loadings_path = out / f"pca_loadings_{args.feature_mode}.csv"

    loadings.to_csv(
        loadings_path,
    )

    # ----------------------------------------------------------------------
    # Top loadings
    # ----------------------------------------------------------------------

    top_rows = []

    for pc in loadings.columns:

        vals = loadings[pc].copy()

        top_features = (
            vals
            .abs()
            .sort_values(ascending=False)
            .head(args.top_loadings)
            .index
        )

        for feat in top_features:

            top_rows.append(
                {
                    "PC": pc,
                    "Feature": feat,
                    "Loading": vals.loc[feat],
                    "Abs_loading": abs(vals.loc[feat]),
                    "Physical_interpretation": interpret_feature_group(feat),
                }
            )

    top_df = pd.DataFrame(top_rows)

    top_path = out / f"pca_top_loadings_{args.feature_mode}.csv"

    top_df.to_csv(
        top_path,
        index=False,
    )

    # ----------------------------------------------------------------------
    # Compact physical interpretation by PC
    # ----------------------------------------------------------------------

    interpretation_rows = []

    for pc in loadings.columns[: min(6, n_comp)]:

        pc_top = (
            top_df[top_df["PC"] == pc]
            .sort_values("Abs_loading", ascending=False)
            .head(5)
        )

        dominant_features = ", ".join(
            pc_top["Feature"].astype(str).tolist()
        )

        dominant_groups = (
            pc_top["Physical_interpretation"]
            .value_counts()
            .head(3)
            .index
            .tolist()
        )

        interpretation_rows.append(
            {
                "PC": pc,
                "EVR": float(
                    evr.loc[evr["PC"] == pc, "Explained_variance_ratio"].iloc[0]
                ),
                "Cumulative_EVR": float(
                    evr.loc[evr["PC"] == pc, "Cumulative_EVR"].iloc[0]
                ),
                "Dominant_features": dominant_features,
                "Dominant_physical_groups": "; ".join(dominant_groups),
            }
        )

    interpretation_df = pd.DataFrame(interpretation_rows)

    interpretation_path = out / f"pca_physical_interpretation_{args.feature_mode}.csv"

    interpretation_df.to_csv(
        interpretation_path,
        index=False,
    )

    # ----------------------------------------------------------------------
    # EVR plot
    # ----------------------------------------------------------------------

    plt.figure(figsize=(8.5, 5))

    plt.bar(
        evr["PC"],
        evr["Explained_variance_ratio"],
        label="Explained variance ratio",
    )

    plt.plot(
        evr["PC"],
        evr["Cumulative_EVR"],
        marker="o",
        label="Cumulative EVR",
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.ylabel("Variance ratio")
    plt.xlabel("Principal component")
    plt.title(f"PCA explained variance ({args.feature_mode})")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    evr_fig_path = out / f"pca_evr_{args.feature_mode}.png"

    plt.savefig(
        evr_fig_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()

    # ----------------------------------------------------------------------
    # Loading heatmap for first six PCs
    # ----------------------------------------------------------------------

    pcs_to_plot = [
        f"PC{i + 1}"
        for i in range(min(6, n_comp))
    ]

    plot_df = loadings[pcs_to_plot]

    fig_height = max(
        8,
        0.28 * len(plot_df),
    )

    plt.figure(figsize=(9, fig_height))

    im = plt.imshow(
        plot_df.values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
    )

    plt.colorbar(
        im,
        label="PCA loading",
    )

    plt.yticks(
        range(len(plot_df.index)),
        plot_df.index,
        fontsize=8,
    )

    plt.xticks(
        range(len(pcs_to_plot)),
        pcs_to_plot,
        fontsize=10,
    )

    plt.title(f"PCA loading matrix ({args.feature_mode})")
    plt.tight_layout()

    loading_fig_path = out / f"pca_loading_heatmap_{args.feature_mode}.png"

    plt.savefig(
        loading_fig_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()

    # ----------------------------------------------------------------------
    # Console output
    # ----------------------------------------------------------------------

    print()
    print("=" * 80)
    print("EXPLAINED VARIANCE RATIO")
    print("=" * 80)
    print(evr)

    print()
    print("=" * 80)
    print("PHYSICAL INTERPRETATION OF FIRST PCs")
    print("=" * 80)
    print(interpretation_df)

    print()
    print("=" * 80)
    print("TOP PCA LOADINGS")
    print("=" * 80)
    print(top_df.head(60))

    print()
    print(f"[OK] EVR saved to: {evr_path}")
    print(f"[OK] Loadings saved to: {loadings_path}")
    print(f"[OK] Top loadings saved to: {top_path}")
    print(f"[OK] Interpretation table saved to: {interpretation_path}")
    print(f"[OK] EVR figure saved to: {evr_fig_path}")
    print(f"[OK] Loading heatmap saved to: {loading_fig_path}")


if __name__ == "__main__":
    main()