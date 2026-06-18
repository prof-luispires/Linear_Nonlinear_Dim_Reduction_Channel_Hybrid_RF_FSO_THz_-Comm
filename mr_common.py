"""
Common utilities for the MAJOR REVISION experiments.
Hybrid RF/FSO/THz adaptive channel selection.
"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

RANDOM_STATE = 42
TARGET = "best_channel"
SCENARIO_COL = "scenario"

FULL_FEATURE_DROP = [TARGET]
ENVIRONMENTAL_FEATURES = ["distance_m", "rain_rate_mmph", "humidity_pct", "visibility_km", "Cn2"]
LINK_METRIC_KEYWORDS = ["snr", "c_", "capacity", "eb_", "energy", "l_rf", "l_fso", "l_thz"]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = pd.read_csv(p)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset.")
    return df


def prepare_X_y(df: pd.DataFrame, feature_mode: str = "full") -> Tuple[pd.DataFrame, pd.Series]:
    """
    feature_mode:
      - full: all columns except target
      - environmental_only: only distance, rain, humidity, visibility, Cn2
      - no_link_metrics: removes SNR, capacity, Eb and path-loss columns when present
    """
    y = df[TARGET].copy()

    if feature_mode == "environmental_only":
        missing = [c for c in ENVIRONMENTAL_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing environmental features: {missing}")
        X = df[ENVIRONMENTAL_FEATURES].copy()
    elif feature_mode == "no_link_metrics":
        cols = []
        for c in df.columns:
            if c == TARGET:
                continue
            cl = c.lower()
            if any(k in cl for k in LINK_METRIC_KEYWORDS):
                continue
            cols.append(c)
        X = df[cols].copy()
    elif feature_mode == "full":
        X = df.drop(columns=[TARGET]).copy()
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    X = pd.get_dummies(X, drop_first=False).astype(float)
    return X, y


def get_base_models(include_xgb: bool = True) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale"),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4,
                             max_iter=500, random_state=RANDOM_STATE, early_stopping=True)
    }
    if include_xgb:
        try:
            from xgboost import XGBClassifier
            models["XGBoost"] = XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        except Exception as exc:
            print(f"[INFO] XGBoost not available or could not be imported: {exc}")
    return models


def make_pipeline(model, representation: str = "original", n_components: int = 6, gamma: float = 0.1) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if representation == "pca":
        steps.append(("pca", PCA(n_components=n_components, random_state=RANDOM_STATE)))
    elif representation == "kpca":
        steps.append(("kpca", KernelPCA(n_components=n_components, kernel="rbf", gamma=gamma)))
    elif representation != "original":
        raise ValueError(f"Unknown representation: {representation}")
    steps.append(("clf", model))
    return Pipeline(steps)


def evaluate_predictions(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def time_and_memory_fit_predict(pipe: Pipeline, X_train, y_train, X_test) -> Tuple[np.ndarray, dict]:
    tracemalloc.start()
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipe.predict(X_test)
    predict_time = time.perf_counter() - t1

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    info = {
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
        "predict_time_per_sample_ms": 1000.0 * predict_time / max(len(X_test), 1),
        "peak_memory_mb_tracemalloc": peak / (1024 * 1024),
    }
    return y_pred, info


def save_json(obj, path: str | Path):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
