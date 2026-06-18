"""
Run all MAJOR REVISION experiments in sequence.

Recommended workflow:
1) Put this folder contents together with the dataset and channel-model scripts.
2) Run: python 00_generate_20000_dataset.py
3) Run: python 10_run_all_major_revision_experiments.py

Note: Some experiments, especially Kernel PCA gamma sweep, can be time-consuming for 20,000 samples.
You may comment out specific commands if needed.
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

COMMANDS = [
    [sys.executable, "01_environmental_only_experiment.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv"],
    [sys.executable, "02_kernel_pca_gamma_sweep.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "02_kernel_pca_gamma_sweep.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "environmental_only"],
    [sys.executable, "03_extra_models_benchmark.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "04_statistical_significance.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "05_computational_cost.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "06_pca_interpretability.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "07_dataset_size_robustness.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv", "--feature-mode", "full"],
    [sys.executable, "08_readable_correlation_heatmap.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv"],
    [sys.executable, "09_rule_based_baseline.py", "--dataset", "diverse_dataset_all_scenarios_20000.csv"],
]


def main():
    base = Path(__file__).resolve().parent
    for cmd in COMMANDS:
        print("\n" + "=" * 90)
        print("RUN:", " ".join(cmd))
        print("=" * 90)
        subprocess.run(cmd, cwd=str(base), check=True)
    print("\n[OK] All selected experiments finished.")

if __name__ == "__main__":
    main()
