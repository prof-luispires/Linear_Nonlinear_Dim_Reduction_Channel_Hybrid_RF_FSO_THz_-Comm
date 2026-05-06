import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

DATASET_FILE = "diverse_dataset_all_scenarios.csv"
OUTPUT_DIR = "results_script_5_scenario_mixed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. Load dataset
# ------------------------------------------------------------
df = pd.read_csv(DATASET_FILE)

possible_names = ["scenario", "weather_scenario", "condition", "env", "environment"]
scenario_col = None
for name in possible_names:
    if name in df.columns:
        scenario_col = name
        break

if scenario_col is None:
    raise ValueError("Não foi encontrada coluna de cenário.")

if "best_channel" not in df.columns:
    raise ValueError("Não foi encontrada a coluna 'best_channel'.")

all_labels = sorted(df["best_channel"].unique())
scenarios = sorted(df[scenario_col].astype(str).unique())

if len(scenarios) < 3:
    raise ValueError("São necessários pelo menos 3 cenários para este teste.")

print("=" * 70)
print("Distribuição global das classes")
print("=" * 70)
print(df["best_channel"].value_counts().sort_index())

print("\n" + "=" * 70)
print("Distribuição de classes por cenário")
print("=" * 70)
scenario_dist = pd.crosstab(df[scenario_col], df["best_channel"])
print(scenario_dist)
scenario_dist.to_csv(os.path.join(OUTPUT_DIR, "scenario_class_distribution.csv"))

# ------------------------------------------------------------
# 2. Helper function
# ------------------------------------------------------------
def plot_confusion_matrix(cm, labels, title, out_file):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", aspect="auto")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()

# ------------------------------------------------------------
# 3. Train in 2 scenarios, test in remaining scenarios
# ------------------------------------------------------------
results = []

for train_combo in itertools.combinations(scenarios, 2):
    test_combo = [s for s in scenarios if s not in train_combo]

    print("\n" + "-" * 70)
    print(f"Train scenarios: {train_combo}")
    print(f"Test scenarios : {test_combo}")
    print("-" * 70)

    train_df = df[df[scenario_col].astype(str).isin(train_combo)].copy()
    test_df = df[df[scenario_col].astype(str).isin(test_combo)].copy()

    X_train = train_df.drop(columns=["best_channel"]).copy()
    y_train = train_df["best_channel"].copy()

    X_test = test_df.drop(columns=["best_channel"]).copy()
    y_test = test_df["best_channel"].copy()

    print("Distribuição de classes no treino:")
    print(y_train.value_counts().sort_index())

    print("Distribuição de classes no teste:")
    print(y_test.value_counts().sort_index())

    if y_test.nunique() < len(all_labels):
        print("AVISO: o conjunto de teste não contém todas as classes globais.")

    # One-hot encoding consistente entre treino e teste
    X_all = pd.concat([X_train, X_test], axis=0)
    X_all = pd.get_dummies(X_all, drop_first=False).astype(float)

    X_train_enc = X_all.iloc[:len(X_train), :].copy()
    X_test_enc = X_all.iloc[len(X_train):, :].copy()

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    pipe.fit(X_train_enc, y_train)
    y_pred = pipe.predict(X_test_enc)

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred, labels=all_labels)

    combo_name = f"train_{'_'.join(train_combo)}__test_{'_'.join(test_combo)}"

    cm_file = os.path.join(OUTPUT_DIR, f"confusion_matrix_{combo_name}.png")
    plot_confusion_matrix(
        cm=cm,
        labels=all_labels,
        title=f"Confusion Matrix - {combo_name}",
        out_file=cm_file
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=all_labels,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        os.path.join(OUTPUT_DIR, f"classification_report_{combo_name}.csv")
    )

    results.append({
        "Train_scenarios": ", ".join(train_combo),
        "Test_scenarios": ", ".join(test_combo),
        "Accuracy": acc,
        "F1_macro": f1_macro,
        "Balanced_accuracy": bal_acc,
        "Train_samples": len(train_df),
        "Test_samples": len(test_df),
        "Unique_classes_in_train": y_train.nunique(),
        "Unique_classes_in_test": y_test.nunique()
    })

# ------------------------------------------------------------
# 4. Save results
# ------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
results_df.to_csv(
    os.path.join(OUTPUT_DIR, "scenario_mixed_transfer_results.csv"),
    index=False
)

print("\n" + "=" * 70)
print("Resumo final")
print("=" * 70)
print(results_df)

print(f"\nResultados guardados em: {OUTPUT_DIR}")
plt.savefig("output.png", dpi=300, bbox_inches='tight')
plt.close()