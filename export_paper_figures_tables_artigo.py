# export_paper_figures_tables.py

import os
import subprocess

OUTPUT_DIR = "paper_outputs"
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TAB_DIR = os.path.join(OUTPUT_DIR, "tables")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

scripts = [
    ("script_1_repeated_cv.py", "fig13_baseline.png"),
    ("script_2_pca_sensitivity.py", "fig14_pca_sensitivity.png"),
    ("script_3_ablation_study.py", "fig15_ablation.png"),
    ("script_4_scenario_leave_one_out.py", "fig16_loso.png"),
    ("script_5_scenario_mixed_transfer.py", "fig17_transfer.png"),
    ("script_6_baselines_and_metrics.py", "fig18_classifiers.png"),
    ("script_7_decision_regions_pca2d.py", "fig19_pca_regions.png"),
    ("script_8_extra_classifier_consistency.py", "fig20_consistency.png"),
]

def run_script(script_name, output_name):
    print(f"Running {script_name}...")
    subprocess.run(["python", script_name])

    # assume cada script guarda "output.png"
    if os.path.exists("output.png"):
        os.rename("output.png", os.path.join(FIG_DIR, output_name))
    else:
        print(f"[WARNING] {script_name} did not produce output.png")

for script, out_name in scripts:
    run_script(script, out_name)

print("\nAll figures exported to:", FIG_DIR)