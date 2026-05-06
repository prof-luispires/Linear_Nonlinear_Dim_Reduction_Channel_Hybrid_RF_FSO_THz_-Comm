import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

DATASET_FILE = "diverse_dataset_all_scenarios.csv"
OUTPUT_DIR = "results_script_2_pca_sensitivity"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3

df = pd.read_csv(DATASET_FILE)
X = df.drop(columns=["best_channel"]).copy()
y = df["best_channel"].copy()

X = pd.get_dummies(X, drop_first=False).astype(float)

max_components = min(12, X.shape[1])

cv = RepeatedStratifiedKFold(
    n_splits=CV_SPLITS,
    n_repeats=CV_REPEATS,
    random_state=RANDOM_STATE
)

results = []

for n_comp in range(2, max_components + 1):
    print(f"Testing PCA components = {n_comp}")

    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ])

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE)),
        ("clf", SVC(kernel="rbf"))
    ])

    rf_scores = cross_val_score(rf_pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    svm_scores = cross_val_score(svm_pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)

    results.append({
        "n_components": n_comp,
        "RF_mean_accuracy": np.mean(rf_scores),
        "RF_std_accuracy": np.std(rf_scores),
        "SVM_mean_accuracy": np.mean(svm_scores),
        "SVM_std_accuracy": np.std(svm_scores)
    })

results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUTPUT_DIR, "pca_sensitivity_results.csv"), index=False)

plt.figure(figsize=(8, 5))
plt.plot(results_df["n_components"], results_df["RF_mean_accuracy"], marker="o", label="Random Forest")
plt.plot(results_df["n_components"], results_df["SVM_mean_accuracy"], marker="s", label="SVM")
plt.xlabel("Number of PCA Components")
plt.ylabel("Mean Accuracy")
plt.title("Sensitivity Analysis: Accuracy vs PCA Components")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pca_sensitivity_accuracy.png"), dpi=300)
plt.close()

print(results_df)
print(f"\nResultados guardados em: {OUTPUT_DIR}")
plt.savefig("output.png", dpi=300, bbox_inches='tight')
plt.close()