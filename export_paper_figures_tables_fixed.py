#!/usr/bin/env python3
"""
export_paper_figures_tables_fixed.py
------------------------------------
Executa os scripts do projeto, recolhe as figuras/tabelas reais geradas
e exporta um conjunto final organizado para o artigo.

Estrutura final:
paper_outputs/
  ├── figures/
  ├── tables/
  └── captions/

Notas importantes:
1) O ficheiro diverse_dataset_all_scenarios.csv
   deve estar na mesma pasta.
2) As figuras finais são numeradas como Figure 13–20,
   assumindo que as Figures 1–12 já existem no manuscrito.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "diverse_dataset_all_scenarios.csv"

OUT_ROOT = BASE_DIR / "paper_outputs"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
CAP_DIR = OUT_ROOT / "captions"

for d in [OUT_ROOT, FIG_DIR, TAB_DIR, CAP_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SCRIPTS = [
    "script_6_baselines_and_metrics.py",
    "script_1_repeated_cv.py",
    "script_2_pca_sensitivity.py",
    "script_3_ablation_study.py",
    "script_4_scenario_leave_one_out.py",
    "script_5_scenario_mixed_transfer.py",
    "script_7_decision_regions_pca2d.py",
    "script_8_extra_classifier_consistency.py",
]

CAPTIONS = {
    "Figure_13_baseline_classifier_performance.txt":
        "Figure 13. Baseline classifier performance using the original feature space. "
        "The comparison includes the majority baseline, decision tree, logistic regression, and random forest, "
        "showing that the supervised channel-selection task is non-trivial and benefits from nonlinear ensemble models.",

    "Figure_14_repeated_cv_original_vs_pca_kpca.txt":
        "Figure 14. Mean classification accuracy under repeated stratified cross-validation for the original feature space, "
        "linear PCA, and Kernel PCA. Results compare Random Forest and SVM pipelines and quantify the effect of dimensionality reduction.",

    "Figure_15_pca_sensitivity.txt":
        "Figure 15. Sensitivity of classification accuracy to the number of retained PCA components. "
        "The figure shows how predictive performance evolves as dimensionality is reduced, highlighting the intrinsic low-dimensional structure of the dataset.",

    "Figure_16_feature_ablation.txt":
        "Figure 16. Feature ablation analysis showing the impact of removing structured feature groups on channel-selection performance. "
        "The most severe degradation indicates the most informative group for the supervised task.",

    "Figure_17_loso_generalization.txt":
        "Figure 17. Leave-one-scenario-out evaluation. "
        "Each bar represents the accuracy obtained when training on three scenarios and testing on the held-out unseen scenario, "
        "thereby assessing cross-scenario generalization.",

    "Figure_18_cross_scenario_transfer.txt":
        "Figure 18. Cross-scenario transfer performance for mixed training and testing conditions. "
        "The figure summarizes accuracy when models are trained on two scenarios and evaluated on the remaining unseen scenarios.",

    "Figure_19_decision_regions_pca2d.txt":
        "Figure 19. Decision regions in a two-dimensional PCA projection of the feature space using a Random Forest classifier. "
        "The projection preserves the dominant variance directions and reveals class overlap in transition regions between channel technologies.",

    "Figure_20_extra_classifier_consistency.txt":
        "Figure 20. Consistency analysis including an additional Gradient Boosting classifier. "
        "The comparison evaluates whether the observed ranking between original features, PCA, and Kernel PCA is stable across different nonlinear models.",

    "Table_2_experimental_config.txt":
        "Table 2. Summary of the main experimental configurations used in the evaluation, including dataset, target definition, classifiers, validation protocols, and metrics.",

    "Table_3_ablation_results.txt":
        "Table 3. Quantitative results of the feature ablation study, reporting the performance obtained after removing structured groups of predictors."
}

def run_script(name: str) -> None:
    script_path = BASE_DIR / name
    if not script_path.exists():
        raise FileNotFoundError(f"Script não encontrado: {script_path}")
    print(f"[RUN] {name}")
    subprocess.run(["python", str(script_path)], cwd=str(BASE_DIR), check=True)

def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Ficheiro esperado não encontrado: {src}")
    shutil.copy2(src, dst)

def make_loso_summary():
    src = BASE_DIR / "results_script_4_scenario_loso" / "scenario_leave_one_out_results.csv"
    df = pd.read_csv(src)
    df.to_csv(TAB_DIR / "Figure_17_LOSO_values.csv", index=False)

    plt.figure(figsize=(8.2, 5))
    plt.bar(df["Test_scenario"], df["Accuracy"])
    plt.ylim(0, 1.05)
    plt.xlabel("Held-out scenario")
    plt.ylabel("Accuracy")
    plt.title("LOSO generalization")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "Figure_17_loso_generalization.png", dpi=300)
    plt.close()

def make_transfer_summary():
    src = BASE_DIR / "results_script_5_scenario_mixed" / "scenario_mixed_transfer_results.csv"
    df = pd.read_csv(src)
    df.to_csv(TAB_DIR / "Figure_18_transfer_values.csv", index=False)

    combo_labels = [f"Train: {a}\nTest: {b}" for a, b in zip(df["Train_scenarios"], df["Test_scenarios"])]
    plt.figure(figsize=(10, 5.5))
    plt.bar(range(len(df)), df["Accuracy"])
    plt.xticks(range(len(df)), combo_labels, rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Cross-scenario transfer")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "Figure_18_cross_scenario_transfer.png", dpi=300)
    plt.close()

def make_table2():
    dataset = pd.read_csv(DATASET)
    scenarios = ", ".join(sorted(dataset["scenario"].astype(str).unique())) if "scenario" in dataset.columns else "N/A"
    labels = ", ".join(map(str, sorted(dataset["best_channel"].unique()))) if "best_channel" in dataset.columns else "N/A"

    rows = [
        ["Dataset", "Physics-based simulated dataset with intra-scenario sub-regimes"],
        ["Scenarios", scenarios],
        ["Target", "Best channel (multi-criteria utility-based label)"],
        ["Classifiers", "Random Forest, SVM"],
        ["Baselines", "Majority, Decision Tree, Logistic Regression"],
        ["Additional consistency model", "Gradient Boosting"],
        ["Validation", "Repeated stratified k-fold CV + LOSO + cross-scenario transfer"],
        ["PCA components", "2–12"],
        ["Kernel PCA", "RBF kernel"],
        ["Evaluation metrics", "Accuracy, F1-score, Balanced Accuracy"],
        ["Class labels", labels],
        ["Total samples", len(dataset)],
    ]
    df = pd.DataFrame(rows, columns=["Component", "Configuration"])
    df.to_csv(TAB_DIR / "Table_2_experimental_configuration.csv", index=False)
    df.to_excel(TAB_DIR / "Table_2_experimental_configuration.xlsx", index=False)

def write_captions():
    for name, text in CAPTIONS.items():
        (CAP_DIR / name).write_text(text + "\n", encoding="utf-8")

def main():
    if not DATASET.exists():
        raise FileNotFoundError(
            "Não foi encontrado 'diverse_dataset_all_scenarios.csv' na mesma pasta do script. "
            "Coloque primeiro o dataset final ao lado deste ficheiro."
        )

    for s in SCRIPTS:
        run_script(s)

    # Figuras geradas diretamente pelos scripts
    copy_file(
        BASE_DIR / "results_script_6_baselines" / "baseline_accuracy.png",
        FIG_DIR / "Figure_13_baseline_classifier_performance.png",
    )
    copy_file(
        BASE_DIR / "results_script_1_repeated_cv" / "repeated_cv_accuracy.png",
        FIG_DIR / "Figure_14_repeated_cv_original_vs_pca_kpca.png",
    )
    copy_file(
        BASE_DIR / "results_script_2_pca_sensitivity" / "pca_sensitivity_accuracy.png",
        FIG_DIR / "Figure_15_pca_sensitivity.png",
    )
    copy_file(
        BASE_DIR / "results_script_3_ablation" / "ablation_accuracy.png",
        FIG_DIR / "Figure_16_feature_ablation.png",
    )
    copy_file(
        BASE_DIR / "results_script_7_decision_regions" / "decision_regions_RandomForest.png",
        FIG_DIR / "Figure_19_decision_regions_pca2d.png",
    )
    copy_file(
        BASE_DIR / "results_script_8_extra_classifier" / "extra_classifier_accuracy.png",
        FIG_DIR / "Figure_20_extra_classifier_consistency.png",
    )

    # Tabelas exportadas diretamente dos scripts
    copy_file(
        BASE_DIR / "results_script_3_ablation" / "ablation_results.csv",
        TAB_DIR / "Table_3_ablation_results.csv",
    )

    # Tabela 2 e figuras-resumo construídas a partir dos CSV dos scripts 4 e 5
    make_table2()
    make_loso_summary()
    make_transfer_summary()

    write_captions()

    manifest = {
        "dataset": str(DATASET.name),
        "figures": sorted(p.name for p in FIG_DIR.glob("*")),
        "tables": sorted(p.name for p in TAB_DIR.glob("*")),
        "captions": sorted(p.name for p in CAP_DIR.glob("*")),
    }
    (OUT_ROOT / "manifest.json").write_text(pd.Series(manifest).to_json(indent=2), encoding="utf-8")
    print("Export concluído com sucesso.")
    print(f"Saída: {OUT_ROOT}")

if __name__ == "__main__":
    main()
