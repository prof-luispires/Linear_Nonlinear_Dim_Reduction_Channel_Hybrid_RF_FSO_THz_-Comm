import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

DATASET_FILE = "diverse_dataset_all_scenarios.csv"
OUTPUT_DIR = "results_script_3_ablation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30

df = pd.read_csv(DATASET_FILE)

X_full = df.drop(columns=["best_channel"]).copy()
y = df["best_channel"].copy()

original_columns = X_full.columns.tolist()

def find_columns_by_keywords(columns, keywords):
    matched = []
    for c in columns:
        cl = c.lower()
        if any(k in cl for k in keywords):
            matched.append(c)
    return matched

groups = {
    "weather": find_columns_by_keywords(original_columns, ["rain", "fog", "humidity", "visibility", "temp", "weather", "scenario"]),
    "channel_metrics": find_columns_by_keywords(original_columns, ["snr", "capacity", "throughput", "energy", "outage", "latency"]),
    "distance": find_columns_by_keywords(original_columns, ["distance", "range", "dist"]),
    "physical_channel": find_columns_by_keywords(original_columns, ["rf", "fso", "thz"])
}

experiments = {
    "E0_none_removed": [],
    "E1_remove_weather": groups["weather"],
    "E2_remove_channel_metrics": groups["channel_metrics"],
    "E3_remove_distance": groups["distance"],
    "E4_remove_physical_channel": groups["physical_channel"]
}

results = []

for exp_name, cols_to_remove in experiments.items():
    print(f"Running {exp_name}")
    cols_to_use = [c for c in original_columns if c not in cols_to_remove]

    X = X_full[cols_to_use].copy()
    X = pd.get_dummies(X, drop_first=False).astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    results.append({
        "Experiment": exp_name,
        "Removed_columns_count": len(cols_to_remove),
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1_macro": f1_score(y_test, y_pred, average="macro"),
        "Balanced_accuracy": balanced_accuracy_score(y_test, y_pred)
    })

    pd.DataFrame({"removed_columns": cols_to_remove}).to_csv(
        os.path.join(OUTPUT_DIR, f"{exp_name}_removed_columns.csv"), index=False
    )

results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
results_df.to_csv(os.path.join(OUTPUT_DIR, "ablation_results.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.bar(results_df["Experiment"], results_df["Accuracy"])
plt.xticks(rotation=30, ha="right")
plt.ylabel("Accuracy")
plt.title("Ablation Study - Random Forest")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "ablation_accuracy.png"), dpi=300)
plt.close()

print(results_df)
print(f"\nResultados guardados em: {OUTPUT_DIR}")
plt.savefig("output.png", dpi=300, bbox_inches='tight')
plt.close()