import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

DATASET_FILE = "diverse_dataset_all_scenarios.csv"
OUTPUT_DIR = "results_script_8_extra_classifier"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_SPLITS = 5
CV_REPEATS = 3
PCA_N_COMPONENTS = 6
KPCA_N_COMPONENTS = 6
KPCA_GAMMA = 0.1

df = pd.read_csv(DATASET_FILE)

X = df.drop(columns=["best_channel"]).copy()
y = df["best_channel"].copy()

X = pd.get_dummies(X, drop_first=False).astype(float)

cv = RepeatedStratifiedKFold(
    n_splits=CV_SPLITS,
    n_repeats=CV_REPEATS,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "balanced_accuracy": "balanced_accuracy"
}

pipelines = {
    "Original_RF": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ]),
    "Original_SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf"))
    ]),
    "Original_GB": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ]),
    "PCA_RF": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ]),
    "PCA_SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_STATE)),
        ("clf", SVC(kernel="rbf"))
    ]),
    "PCA_GB": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_STATE)),
        ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ]),
    "KernelPCA_RF": Pipeline([
        ("scaler", StandardScaler()),
        ("kpca", KernelPCA(n_components=KPCA_N_COMPONENTS, kernel="rbf", gamma=KPCA_GAMMA)),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    ]),
    "KernelPCA_SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("kpca", KernelPCA(n_components=KPCA_N_COMPONENTS, kernel="rbf", gamma=KPCA_GAMMA)),
        ("clf", SVC(kernel="rbf"))
    ]),
    "KernelPCA_GB": Pipeline([
        ("scaler", StandardScaler()),
        ("kpca", KernelPCA(n_components=KPCA_N_COMPONENTS, kernel="rbf", gamma=KPCA_GAMMA)),
        ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ])
}

rows = []

for name, pipe in pipelines.items():
    print(f"Running {name} ...")
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    rows.append({
        "Model": name,
        "Accuracy_mean": np.mean(scores["test_accuracy"]),
        "Accuracy_std": np.std(scores["test_accuracy"]),
        "F1_macro_mean": np.mean(scores["test_f1_macro"]),
        "Balanced_accuracy_mean": np.mean(scores["test_balanced_accuracy"])
    })

results_df = pd.DataFrame(rows).sort_values(by="Accuracy_mean", ascending=False)
results_df.to_csv(os.path.join(OUTPUT_DIR, "extra_classifier_consistency.csv"), index=False)

plt.figure(figsize=(11, 5))
plt.bar(results_df["Model"], results_df["Accuracy_mean"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Mean Accuracy")
plt.title("Consistency Check with Gradient Boosting")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "extra_classifier_accuracy.png"), dpi=300)
plt.close()

print(results_df)
print(f"\nResultados guardados em: {OUTPUT_DIR}")
plt.savefig("output.png", dpi=300, bbox_inches='tight')
plt.close()