import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

DATASET_FILE = "diverse_dataset_all_scenarios.csv"
OUTPUT_DIR = "results_script_7_decision_regions"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATASET_FILE)

X = df.drop(columns=["best_channel"]).copy()
y = df["best_channel"].copy()

X = pd.get_dummies(X, drop_first=False).astype(float)

label_values = sorted(y.unique())
label_map = {lab: i for i, lab in enumerate(label_values)}
y_num = y.map(label_map).values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_scaled)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC(kernel="rbf")
}

def plot_decision_regions(X2, y2, model, title, out_file):
    model.fit(X2, y2)

    x_min, x_max = X2[:, 0].min() - 1.0, X2[:, 0].max() + 1.0
    y_min, y_max = X2[:, 1].min() - 1.0, X2[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400)
    )

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3)

    for cls_name, cls_num in label_map.items():
        mask = (y2 == cls_num)
        plt.scatter(X2[mask, 0], X2[mask, 1], label=str(cls_name), alpha=0.7)

    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% var)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close()

for name, model in models.items():
    plot_decision_regions(
        X_2d, y_num, model,
        f"Decision Regions in PCA 2D - {name}",
        os.path.join(OUTPUT_DIR, f"decision_regions_{name}.png")
    )

print(f"Resultados guardados em: {OUTPUT_DIR}")
plt.savefig("output.png", dpi=300, bbox_inches='tight')
plt.close()