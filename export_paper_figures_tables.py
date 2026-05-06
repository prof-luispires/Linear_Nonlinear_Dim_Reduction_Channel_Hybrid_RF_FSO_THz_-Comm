#!/usr/bin/env python3
"""
Single Python script to export article figures (Fig. 3–6) and tables
from the hybrid RF-FSO-THz dimensionality-reduction project.

Expected inputs (same folder):
- dataset_all_scenarios.csv  OR diverse_dataset_all_scenarios.csv

Outputs (created in ./paper_exports):
- Figure_3_accuracy_comparison.png
- Figure_4_pca_sensitivity.png
- Figure_5_leave_one_scenario_out.png
- Figure_6_decision_regions_pca2d.png
- Table_1_dataset_features.csv / .xlsx
- Table_2_experimental_configuration.csv / .xlsx
- Table_3_ablation_results.csv / .xlsx
- captions (.txt) and manifest.json

Notes:
- The default configuration is a FAST_PREVIEW setup to finish in reasonable time.
- Set FAST_PREVIEW = False for the full paper configuration.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA, KernelPCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'paper_exports'
OUTPUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
FAST_PREVIEW = False

if FAST_PREVIEW:
    FIG3_SPLITS, FIG3_REPEATS = 5, 2
    FIG4_SPLITS, FIG4_REPEATS = 4, 2
    N_TREES = 80
else:
    FIG3_SPLITS, FIG3_REPEATS = 10, 5
    FIG4_SPLITS, FIG4_REPEATS = 5, 3
    N_TREES = 200


def choose_dataset() -> Path:
    candidates = [BASE_DIR / 'diverse_dataset_all_scenarios.csv', BASE_DIR / 'dataset_all_scenarios.csv']
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError('Expected dataset_all_scenarios.csv or diverse_dataset_all_scenarios.csv in the same folder.')


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(choose_dataset())
    required = {
        'distance_m', 'rain_rate_mmph', 'humidity_pct', 'visibility_km', 'Cn2',
        'SNR_RF_dB', 'SNR_FSO_dB', 'SNR_THz_dB',
        'C_RF_bps', 'C_FSO_bps', 'C_THz_bps',
        'Eb_RF_J_per_bit', 'Eb_FSO_J_per_bit', 'Eb_THz_J_per_bit',
        'best_channel', 'scenario'
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f'Missing required columns: {missing}')
    return df


def get_X_y(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=['best_channel']).copy()
    y = df['best_channel'].copy()
    X = pd.get_dummies(X, drop_first=False).astype(float)
    return X, y


def save_table(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(OUTPUT_DIR / f'{stem}.csv', index=False)
    df.to_excel(OUTPUT_DIR / f'{stem}.xlsx', index=False)


def save_caption(name: str, text: str) -> None:
    (OUTPUT_DIR / name).write_text(text.strip() + '\n', encoding='utf-8')


def table_1_dataset_features() -> pd.DataFrame:
    rows = [
        ['distance_m', 'Environmental/geometry', 'Link distance', 'm'],
        ['rain_rate_mmph', 'Environmental', 'Rain rate', 'mm/h'],
        ['humidity_pct', 'Environmental', 'Relative humidity', '%'],
        ['visibility_km', 'Environmental', 'Atmospheric visibility', 'km'],
        ['Cn2', 'Environmental', 'Turbulence indicator', 'm^(-2/3)'],
        ['SNR_RF_dB', 'RF metric', 'RF SNR', 'dB'],
        ['SNR_FSO_dB', 'FSO metric', 'FSO SNR', 'dB'],
        ['SNR_THz_dB', 'THz metric', 'THz SNR', 'dB'],
        ['C_RF_bps', 'RF metric', 'RF capacity', 'bps'],
        ['C_FSO_bps', 'FSO metric', 'FSO capacity', 'bps'],
        ['C_THz_bps', 'THz metric', 'THz capacity', 'bps'],
        ['Eb_RF_J_per_bit', 'RF metric', 'RF energy per bit', 'J/bit'],
        ['Eb_FSO_J_per_bit', 'FSO metric', 'FSO energy per bit', 'J/bit'],
        ['Eb_THz_J_per_bit', 'THz metric', 'THz energy per bit', 'J/bit'],
        ['scenario', 'Context label', 'Propagation scenario', '-'],
        ['best_channel', 'Target label', 'Optimal channel class', '-'],
    ]
    out = pd.DataFrame(rows, columns=['Feature', 'Category', 'Description', 'Unit'])
    save_table(out, 'Table_1_dataset_features')
    save_caption('table_1_caption.txt', 'Table 1. Dataset features used in the supervised adaptive channel-selection study.')
    return out


def table_2_experimental_configuration(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = [
        ['Samples', len(df)],
        ['Encoded features', X.shape[1]],
        ['Class labels', ', '.join(map(str, sorted(y.unique())))],
        ['Scenarios', ', '.join(map(str, sorted(df["scenario"].astype(str).unique())))],
        ['Figure 3 validation', f'{FIG3_SPLITS} folds × {FIG3_REPEATS} repeats'],
        ['Figure 4 validation', f'{FIG4_SPLITS} folds × {FIG4_REPEATS} repeats'],
        ['Random Forest trees', N_TREES],
        ['Kernel PCA', 'RBF kernel, gamma=0.1, n_components=6'],
        ['PCA components for Fig. 3', 6],
        ['LOSO protocol', 'Train on all scenarios except one; test on held-out scenario'],
    ]
    out = pd.DataFrame(rows, columns=['Item', 'Value'])
    save_table(out, 'Table_2_experimental_configuration')
    save_caption('table_2_caption.txt', 'Table 2. Experimental configuration used to generate the paper figures and tables.')
    return out


def figure_3_accuracy_comparison(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=FIG3_SPLITS, n_repeats=FIG3_REPEATS, random_state=RANDOM_STATE)
    pipelines = {
        'Original_RF': Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))]),
        'Original_SVM': Pipeline([('scaler', StandardScaler()), ('clf', SVC(kernel='rbf'))]),
        'PCA_RF': Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=6, random_state=RANDOM_STATE)), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))]),
        'PCA_SVM': Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=6, random_state=RANDOM_STATE)), ('clf', SVC(kernel='rbf'))]),
        'KernelPCA_RF': Pipeline([('scaler', StandardScaler()), ('kpca', KernelPCA(n_components=6, kernel='rbf', gamma=0.1)), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))]),
        'KernelPCA_SVM': Pipeline([('scaler', StandardScaler()), ('kpca', KernelPCA(n_components=6, kernel='rbf', gamma=0.1)), ('clf', SVC(kernel='rbf'))]),
    }
    rows = []
    for name, pipe in pipelines.items():
        acc = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy', n_jobs=1)
        rows.append({'Model': name, 'Accuracy_mean': acc.mean(), 'Accuracy_std': acc.std()})
    res = pd.DataFrame(rows).sort_values('Accuracy_mean', ascending=False)
    save_table(res, 'Figure_3_summary_metrics')

    plt.figure(figsize=(9, 5))
    plt.bar(res['Model'], res['Accuracy_mean'], yerr=res['Accuracy_std'], capsize=4)
    plt.ylabel('Accuracy')
    plt.xlabel('Pipeline')
    plt.title('Fig. 3 — Accuracy comparison: original features vs PCA vs Kernel PCA')
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'Figure_3_accuracy_comparison.png', dpi=300)
    plt.close()
    save_caption('figure_3_caption.txt', 'Figure 3. Mean accuracy comparison between the original feature space, PCA, and Kernel PCA.')
    return res


def figure_4_pca_sensitivity(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=FIG4_SPLITS, n_repeats=FIG4_REPEATS, random_state=RANDOM_STATE)
    max_components = min(12, X.shape[1])
    rows = []
    for n_comp in range(2, max_components + 1):
        rf_pipe = Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=n_comp, random_state=RANDOM_STATE)), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))])
        svm_pipe = Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=n_comp, random_state=RANDOM_STATE)), ('clf', SVC(kernel='rbf'))])
        rf = cross_val_score(rf_pipe, X, y, cv=cv, scoring='accuracy', n_jobs=1)
        svm = cross_val_score(svm_pipe, X, y, cv=cv, scoring='accuracy', n_jobs=1)
        rows.append({'n_components': n_comp, 'RF_mean_accuracy': rf.mean(), 'RF_std_accuracy': rf.std(), 'SVM_mean_accuracy': svm.mean(), 'SVM_std_accuracy': svm.std()})
    res = pd.DataFrame(rows)
    save_table(res, 'Figure_4_pca_sensitivity_values')

    plt.figure(figsize=(8.5, 5))
    plt.plot(res['n_components'], res['RF_mean_accuracy'], marker='o', label='Random Forest')
    plt.plot(res['n_components'], res['SVM_mean_accuracy'], marker='s', label='SVM')
    plt.xlabel('Number of PCA components')
    plt.ylabel('Mean accuracy')
    plt.title('Fig. 4 — PCA sensitivity analysis')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'Figure_4_pca_sensitivity.png', dpi=300)
    plt.close()
    save_caption('figure_4_caption.txt', 'Figure 4. Sensitivity of classification accuracy to the number of retained PCA components.')
    return res


def table_3_ablation(df: pd.DataFrame) -> pd.DataFrame:
    X_full = df.drop(columns=['best_channel']).copy()
    y = df['best_channel'].copy()
    original_columns = X_full.columns.tolist()

    def find_cols(keywords: List[str]) -> List[str]:
        out = []
        for c in original_columns:
            cl = c.lower()
            if any(k in cl for k in keywords):
                out.append(c)
        return out

    groups = {
        'weather': find_cols(['rain', 'humidity', 'visibility', 'scenario']),
        'channel_metrics': find_cols(['snr', 'capacity', 'energy', 'throughput']),
        'distance': find_cols(['distance']),
        'physical_channel': find_cols(['rf', 'fso', 'thz']),
    }
    experiments = {
        'E0_none_removed': [],
        'E1_remove_weather': groups['weather'],
        'E2_remove_channel_metrics': groups['channel_metrics'],
        'E3_remove_distance': groups['distance'],
        'E4_remove_physical_channel': groups['physical_channel'],
    }

    rows = []
    for name, remove_cols in experiments.items():
        use_cols = [c for c in original_columns if c not in remove_cols]
        X = pd.get_dummies(X_full[use_cols].copy(), drop_first=False).astype(float)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
        pipe = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            'Experiment': name,
            'Removed_columns_count': len(remove_cols),
            'Removed_columns': ', '.join(remove_cols) if remove_cols else '(none)',
            'Accuracy': accuracy_score(y_test, pred),
            'F1_macro': f1_score(y_test, pred, average='macro'),
            'Balanced_accuracy': balanced_accuracy_score(y_test, pred),
        })
    out = pd.DataFrame(rows).sort_values('Accuracy', ascending=False)
    save_table(out, 'Table_3_ablation_results')
    save_caption('table_3_caption.txt', 'Table 3. Ablation study quantifying the contribution of each feature group to channel-selection performance.')
    return out


def figure_5_leave_one_scenario_out(df: pd.DataFrame) -> pd.DataFrame:
    scenarios = sorted(df['scenario'].astype(str).unique())
    rows = []
    for held_out in scenarios:
        train_df = df[df['scenario'].astype(str) != held_out].copy()
        test_df = df[df['scenario'].astype(str) == held_out].copy()
        X_train = pd.get_dummies(train_df.drop(columns=['best_channel']).copy(), drop_first=False)
        X_test = pd.get_dummies(test_df.drop(columns=['best_channel']).copy(), drop_first=False)
        X_train, X_test = X_train.align(X_test, join='left', axis=1, fill_value=0)
        X_train = X_train.astype(float)
        X_test = X_test.astype(float)
        y_train = train_df['best_channel']
        y_test = test_df['best_channel']
        pipe = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE))])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            'Held_out_scenario': held_out,
            'Accuracy': accuracy_score(y_test, pred),
            'F1_macro': f1_score(y_test, pred, average='macro'),
            'Balanced_accuracy': balanced_accuracy_score(y_test, pred),
            'Test_samples': len(test_df),
        })
    out = pd.DataFrame(rows)
    save_table(out, 'Figure_5_leave_one_scenario_out_values')
    plt.figure(figsize=(8.2, 5))
    plt.bar(out['Held_out_scenario'], out['Accuracy'])
    plt.ylim(0, 1.05)
    plt.xlabel('Held-out scenario')
    plt.ylabel('Accuracy')
    plt.title('Fig. 5 — Leave-one-scenario-out generalization')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'Figure_5_leave_one_scenario_out.png', dpi=300)
    plt.close()
    save_caption('figure_5_caption.txt', 'Figure 5. Leave-one-scenario-out evaluation showing cross-scenario generalization performance.')
    return out


def figure_6_decision_regions(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    labels = sorted(y.unique())
    label_map = {lab: i for i, lab in enumerate(labels)}
    y_num = y.map(label_map).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X_scaled)
    model = RandomForestClassifier(n_estimators=N_TREES, random_state=RANDOM_STATE)
    model.fit(X_2d, y_num)

    x_min, x_max = X_2d[:, 0].min() - 1.0, X_2d[:, 0].max() + 1.0
    y_min, y_max = X_2d[:, 1].min() - 1.0, X_2d[:, 1].max() + 1.0
    import numpy as np
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(8.5, 6))
    plt.contourf(xx, yy, Z, alpha=0.28)
    for cls_name, cls_num in label_map.items():
        mask = (y_num == cls_num)
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], s=18, alpha=0.75, label=str(cls_name))
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% var)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% var)')
    plt.title('Fig. 6 — Decision regions in PCA 2D projection (Random Forest)')
    plt.legend(title='best_channel')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'Figure_6_decision_regions_pca2d.png', dpi=300)
    plt.close()

    out = pd.DataFrame({'PC1': X_2d[:, 0], 'PC2': X_2d[:, 1], 'best_channel': y.values})
    save_table(out, 'Figure_6_projected_points')
    save_caption('figure_6_caption.txt', 'Figure 6. Random Forest decision regions in the two-dimensional PCA space.')
    return out


def main() -> None:
    df = load_dataset()
    X, y = get_X_y(df)
    table_1_dataset_features()
    table_2_experimental_configuration(df, X, y)
    figure_3_accuracy_comparison(X, y)
    figure_4_pca_sensitivity(X, y)
    table_3_ablation(df)
    figure_5_leave_one_scenario_out(df)
    figure_6_decision_regions(X, y)
    manifest = {
        'dataset_used': choose_dataset().name,
        'fast_preview': FAST_PREVIEW,
        'outputs': sorted(p.name for p in OUTPUT_DIR.iterdir() if p.is_file())
    }
    (OUTPUT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
