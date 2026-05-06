# ============================================================
# NEW PROJECT
# Diverse Multi-Regime Dataset Generation for Hybrid RF/FSO/THz
# ============================================================
#
# Objetivo:
# Gerar um NOVO dataset, independente do anterior, com:
#   - maior diversidade de classes por cenário
#   - coerência física dos canais RF / FSO / THz
#   - cenários com sub-regimes internos
#   - label best_channel baseada em utilidade multi-critério
#
# Output:
#   new_project_diverse_outputs/
#       diverse_dataset_clear.csv
#       diverse_dataset_rain.csv
#       diverse_dataset_fog.csv
#       diverse_dataset_worst.csv
#       diverse_dataset_all_scenarios.csv
#       scenario_best_channel_distribution.csv
#       global_best_channel_distribution.csv
#       dataset_summary_statistics.csv
#       scenario_class_distribution.png
#
# Dependências:
#   numpy, pandas, matplotlib
#   rf_channel_vectorized.py
#   fso_channel_vectorized.py
#   thz_channel_vectorized.py
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rf_channel_vectorized import rf_atten_db
from fso_channel_vectorized import fso_atten_db
from thz_channel_vectorized import thz_atten_db


# ============================================================
# 1. CONFIGURAÇÃO GERAL
# ============================================================

OUTPUT_DIR = "new_project_diverse_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
SAMPLES_PER_SCENARIO = 600
MAX_REGEN_ATTEMPTS = 25

# Classes:
#   0 = RF
#   1 = FSO
#   2 = THz

# Requisitos mínimos de QoS
C_MIN_REQ_BPS = 1e6      # 1 Mbps
SNR_MIN_DB = 0.0

# Constantes de ruído
N0_DBM_PER_HZ = -174.0

# Bandas
B_RF_HZ = 20e6
B_FSO_HZ = 1e9
B_THz_HZ = 5e9

# Noise Figure
NF_RF_DB = 5.0
NF_FSO_DB = 3.0
NF_THz_DB = 7.0

# Potências Tx
P_TX_RF_DBM = 20.0
P_TX_FSO_DBM = 10.0
P_TX_THz_DBM = 15.0

# Frequências / parâmetros fixos dos canais
F_RF_HZ = 5e9
F_THz_HZ = 300e9
FSO_WAVELENGTH_M = 1550e-9


# ============================================================
# 2. SUB-REGIMES FÍSICOS POR CENÁRIO
# ============================================================
#
# Cada cenário tem vários sub-regimes plausíveis.
# Isto evita que "scenario -> best_channel" fique determinístico.
# ============================================================

SCENARIO_REGIMES = {
    "clear": [
        {
            "name": "clear_near_ultra_good",
            "weight": 0.30,
            "distance_m": (20, 180),
            "rain_rate_mmph": (0.0, 0.2),
            "humidity_pct": (25, 40),
            "visibility_km": (18, 30),
            "Cn2": (5e-17, 5e-16),
        },
        {
            "name": "clear_mid_good",
            "weight": 0.40,
            "distance_m": (150, 1200),
            "rain_rate_mmph": (0.0, 0.5),
            "humidity_pct": (30, 50),
            "visibility_km": (12, 25),
            "Cn2": (1e-16, 2e-15),
        },
        {
            "name": "clear_far_mild_turbulence",
            "weight": 0.30,
            "distance_m": (1000, 3500),
            "rain_rate_mmph": (0.0, 1.0),
            "humidity_pct": (35, 60),
            "visibility_km": (10, 22),
            "Cn2": (5e-16, 5e-15),
        },
    ],

    "rain": [
        {
            "name": "rain_light_short",
            "weight": 0.25,
            "distance_m": (30, 250),
            "rain_rate_mmph": (1.0, 8.0),
            "humidity_pct": (60, 75),
            "visibility_km": (8, 18),
            "Cn2": (5e-16, 2e-15),
        },
        {
            "name": "rain_moderate_mid",
            "weight": 0.45,
            "distance_m": (150, 1200),
            "rain_rate_mmph": (8.0, 25.0),
            "humidity_pct": (70, 88),
            "visibility_km": (4, 12),
            "Cn2": (1e-15, 8e-15),
        },
        {
            "name": "rain_heavy_far",
            "weight": 0.30,
            "distance_m": (800, 3000),
            "rain_rate_mmph": (25.0, 55.0),
            "humidity_pct": (80, 95),
            "visibility_km": (2, 8),
            "Cn2": (3e-15, 1.2e-14),
        },
    ],

    "fog": [
        {
            "name": "fog_light_short",
            "weight": 0.25,
            "distance_m": (20, 180),
            "rain_rate_mmph": (0.0, 3.0),
            "humidity_pct": (82, 92),
            "visibility_km": (2.0, 5.0),
            "Cn2": (1e-15, 8e-15),
        },
        {
            "name": "fog_moderate_mid",
            "weight": 0.45,
            "distance_m": (100, 900),
            "rain_rate_mmph": (0.0, 5.0),
            "humidity_pct": (88, 96),
            "visibility_km": (0.8, 2.5),
            "Cn2": (3e-15, 1.5e-14),
        },
        {
            "name": "fog_dense_far",
            "weight": 0.30,
            "distance_m": (600, 1800),
            "rain_rate_mmph": (0.0, 8.0),
            "humidity_pct": (92, 99),
            "visibility_km": (0.2, 1.0),
            "Cn2": (8e-15, 3e-14),
        },
    ],

    "worst": [
        {
            "name": "worst_short_not_total_collapse",
            "weight": 0.20,
            "distance_m": (20, 120),
            "rain_rate_mmph": (20.0, 45.0),
            "humidity_pct": (85, 95),
            "visibility_km": (0.8, 2.0),
            "Cn2": (5e-15, 2e-14),
        },
        {
            "name": "worst_mid_harsh",
            "weight": 0.45,
            "distance_m": (120, 1000),
            "rain_rate_mmph": (35.0, 70.0),
            "humidity_pct": (90, 98),
            "visibility_km": (0.3, 1.5),
            "Cn2": (1e-14, 4e-14),
        },
        {
            "name": "worst_far_extreme",
            "weight": 0.35,
            "distance_m": (900, 2500),
            "rain_rate_mmph": (50.0, 85.0),
            "humidity_pct": (93, 99),
            "visibility_km": (0.1, 0.8),
            "Cn2": (2e-14, 6e-14),
        },
    ],
}


# Critérios mínimos de diversidade por cenário
# Não é equilíbrio artificial; é apenas evitar degenerescência.
DIVERSITY_RULES = {
    "clear": {"min_unique_classes": 3, "max_dominant_fraction": 0.88},
    "rain":  {"min_unique_classes": 2, "max_dominant_fraction": 0.92},
    "fog":   {"min_unique_classes": 3, "max_dominant_fraction": 0.88},
    "worst": {"min_unique_classes": 2, "max_dominant_fraction": 0.92},
}


# ============================================================
# 3. FUNÇÕES AUXILIARES
# ============================================================

def snr_db(p_tx_dbm, path_loss_db, bandwidth_hz, nf_db):
    """
    SNR em dB:
        P_rx = P_tx - L
        N = N0 + 10 log10(B) + NF
        SNR = P_rx - N
    """
    path_loss_db = np.asarray(path_loss_db, dtype=float)
    noise_dbm = N0_DBM_PER_HZ + 10.0 * np.log10(bandwidth_hz) + nf_db
    p_rx_dbm = p_tx_dbm - path_loss_db
    return p_rx_dbm - noise_dbm


def capacity_bps(bandwidth_hz, snr_db_values):
    """
    Capacidade de Shannon.
    """
    snr_lin = 10.0 ** (np.asarray(snr_db_values, dtype=float) / 10.0)
    cap = bandwidth_hz * np.log2(1.0 + snr_lin)
    return np.clip(cap, 1e-3, 1e12)


def ptx_watt(p_tx_dbm):
    return 10.0 ** ((np.asarray(p_tx_dbm, dtype=float) - 30.0) / 10.0)


def energy_per_bit_joule(p_tx_dbm, capacity_values):
    cap = np.asarray(capacity_values, dtype=float)
    p_w = ptx_watt(p_tx_dbm)
    eb = p_w / cap
    return np.clip(eb, 1e-12, 1e-1)


def normalize_log_feature(x, xmin, xmax):
    """
    Normalização robusta em escala log10 para métricas positivas.
    """
    x = np.asarray(x, dtype=float)
    logx = np.log10(np.clip(x, xmin, xmax))
    return (logx - np.log10(xmin)) / (np.log10(xmax) - np.log10(xmin) + 1e-12)


def choose_regime(regimes, rng):
    weights = np.array([r["weight"] for r in regimes], dtype=float)
    weights = weights / weights.sum()
    idx = rng.choice(len(regimes), p=weights)
    return regimes[idx]


def sample_uniform_pair(rng, pair):
    return float(rng.uniform(pair[0], pair[1]))


def generate_samples_for_scenario(scenario_name, n_samples, rng):
    """
    Gera amostras físicas por cenário usando sub-regimes internos.
    """
    regimes = SCENARIO_REGIMES[scenario_name]
    rows = []

    for _ in range(n_samples):
        regime = choose_regime(regimes, rng)

        row = {
            "scenario": scenario_name,
            "sub_regime": regime["name"],
            "distance_m": sample_uniform_pair(rng, regime["distance_m"]),
            "rain_rate_mmph": sample_uniform_pair(rng, regime["rain_rate_mmph"]),
            "humidity_pct": sample_uniform_pair(rng, regime["humidity_pct"]),
            "visibility_km": sample_uniform_pair(rng, regime["visibility_km"]),
            "Cn2": sample_uniform_pair(rng, regime["Cn2"]),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def compute_channel_metrics(df, rng_seed=1234):
    """
    Calcula métricas RF, FSO e THz para um DataFrame de amostras.
    """
    d_m = df["distance_m"].values
    d_km = d_m / 1000.0
    rain = df["rain_rate_mmph"].values
    hum = df["humidity_pct"].values
    vis = df["visibility_km"].values
    cn2 = df["Cn2"].values

    # RF
    L_RF = rf_atten_db(
        d_m=d_m,
        f_Hz=F_RF_HZ,
        rain_rate_mmph=rain,
        k=5e-4,
        alpha=1.1,
        shadow_sigma_db=2.0,
        rng_seed=rng_seed,
    )
    SNR_RF = snr_db(P_TX_RF_DBM, L_RF, B_RF_HZ, NF_RF_DB)
    C_RF = capacity_bps(B_RF_HZ, SNR_RF)
    Eb_RF = energy_per_bit_joule(P_TX_RF_DBM, C_RF)

    # FSO
    L_FSO = fso_atten_db(
        d_km=d_km,
        visibility_km=np.mean(vis),  # placeholder, será corrigido abaixo
        wavelength_m=FSO_WAVELENGTH_M,
        Cn2=float(np.mean(cn2)),
        G_opt_db=140.0,
    )

    # Como o modelo FSO do ficheiro é mais orientado a escalar para visibility_km/Cn2,
    # recalculamos linha a linha para preservar diversidade física.
    L_FSO_list = []
    for i in range(len(df)):
        val = fso_atten_db(
            d_km=np.array([d_km[i]]),
            visibility_km=float(vis[i]),
            wavelength_m=FSO_WAVELENGTH_M,
            Cn2=float(cn2[i]),
            G_opt_db=140.0,
        )[0]
        L_FSO_list.append(val)
    L_FSO = np.array(L_FSO_list, dtype=float)

    SNR_FSO = snr_db(P_TX_FSO_DBM, L_FSO, B_FSO_HZ, NF_FSO_DB)
    C_FSO = capacity_bps(B_FSO_HZ, SNR_FSO)
    Eb_FSO = energy_per_bit_joule(P_TX_FSO_DBM, C_FSO)

    # THz
    L_THz = thz_atten_db(
        d_m=d_m,
        f_Hz=F_THz_HZ,
        humidity_pct=hum,
        a0_dbkm=0.1,
        a1_dbkm_per_pct=0.03,
        G_thz_db=65.0,
    )
    SNR_THz = snr_db(P_TX_THz_DBM, L_THz, B_THz_HZ, NF_THz_DB)
    C_THz = capacity_bps(B_THz_HZ, SNR_THz)
    Eb_THz = energy_per_bit_joule(P_TX_THz_DBM, C_THz)

    df = df.copy()
    df["L_RF_dB"] = L_RF
    df["L_FSO_dB"] = L_FSO
    df["L_THz_dB"] = L_THz

    df["SNR_RF_dB"] = SNR_RF
    df["SNR_FSO_dB"] = SNR_FSO
    df["SNR_THz_dB"] = SNR_THz

    df["C_RF_bps"] = C_RF
    df["C_FSO_bps"] = C_FSO
    df["C_THz_bps"] = C_THz

    df["Eb_RF_J_per_bit"] = Eb_RF
    df["Eb_FSO_J_per_bit"] = Eb_FSO
    df["Eb_THz_J_per_bit"] = Eb_THz

    return df


def assign_best_channel(df, rng):
    """
    Define best_channel com base numa utilidade multi-critério:
      - capacidade (benefício)
      - SNR (benefício)
      - energia/bit (custo)
      - penalização forte de invalidade (QoS)
    """
    df = df.copy()

    C_all = np.vstack([
        df["C_RF_bps"].values,
        df["C_FSO_bps"].values,
        df["C_THz_bps"].values
    ])

    SNR_all = np.vstack([
        df["SNR_RF_dB"].values,
        df["SNR_FSO_dB"].values,
        df["SNR_THz_dB"].values
    ])

    Eb_all = np.vstack([
        df["Eb_RF_J_per_bit"].values,
        df["Eb_FSO_J_per_bit"].values,
        df["Eb_THz_J_per_bit"].values
    ])

    # Normalizações
    cap_norm = normalize_log_feature(C_all, 1e5, 1e11)
    snr_norm = np.clip((SNR_all + 10.0) / 60.0, 0.0, 1.0)
    eb_norm = normalize_log_feature(Eb_all, 1e-12, 1e-2)
    eb_good = 1.0 - eb_norm

    valid = (C_all >= C_MIN_REQ_BPS) & (SNR_all >= SNR_MIN_DB)
    invalid_penalty = np.where(valid, 0.0, 1.25)

    # Pequena perturbação controlada para evitar empates exatos
    utility_noise = rng.normal(loc=0.0, scale=0.01, size=C_all.shape)

    utility = (
        0.50 * cap_norm +
        0.25 * snr_norm +
        0.25 * eb_good
        - invalid_penalty
        + utility_noise
    )

    best_channel = np.argmax(utility, axis=0).astype(int)

    # fallback: se todos inválidos, RF
    all_invalid = ~valid.any(axis=0)
    best_channel[all_invalid] = 0

    df["best_channel"] = best_channel
    return df


def scenario_distribution_ok(df_scenario, scenario_name):
    """
    Verifica diversidade mínima do cenário.
    """
    rules = DIVERSITY_RULES[scenario_name]
    counts = df_scenario["best_channel"].value_counts(normalize=True).sort_index()
    unique_classes = df_scenario["best_channel"].nunique()
    dominant_fraction = counts.max()

    ok = (
        unique_classes >= rules["min_unique_classes"]
        and dominant_fraction <= rules["max_dominant_fraction"]
    )

    return ok, unique_classes, dominant_fraction, counts


def generate_one_scenario_with_calibration(scenario_name, n_samples, base_seed):
    """
    Gera e recalibra por tentativa até cumprir diversidade mínima.
    """
    for attempt in range(1, MAX_REGEN_ATTEMPTS + 1):
        rng = np.random.default_rng(base_seed + attempt * 100)

        df = generate_samples_for_scenario(
            scenario_name=scenario_name,
            n_samples=n_samples,
            rng=rng
        )

        df = compute_channel_metrics(df, rng_seed=base_seed + attempt)
        df = assign_best_channel(df, rng=rng)

        ok, unique_classes, dominant_fraction, counts = scenario_distribution_ok(df, scenario_name)

        print(f"[{scenario_name}] tentativa {attempt:02d} | "
              f"classes={unique_classes} | dominante={dominant_fraction:.3f} | "
              f"dist={counts.to_dict()}")

        if ok:
            return df

    print(f"[AVISO] O cenário '{scenario_name}' não cumpriu totalmente o critério após "
          f"{MAX_REGEN_ATTEMPTS} tentativas. Será usado o último dataset gerado.")
    return df


def save_distribution_plot(ctab, out_file):
    """
    Gráfico de barras empilhadas por cenário.
    """
    ax = ctab.plot(kind="bar", stacked=True, figsize=(8, 5))
    ax.set_title("Distribution of best_channel per scenario")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Number of samples")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 4. MAIN
# ============================================================

def main():
    print("=" * 70)
    print("NEW PROJECT - Diverse RF/FSO/THz dataset generation")
    print("=" * 70)

    all_dfs = []

    scenario_list = ["clear", "rain", "fog", "worst"]

    for idx, scen in enumerate(scenario_list):
        seed = RANDOM_SEED + 1000 * (idx + 1)

        print("\n" + "-" * 70)
        print(f"Generating scenario: {scen}")
        print("-" * 70)

        df_scen = generate_one_scenario_with_calibration(
            scenario_name=scen,
            n_samples=SAMPLES_PER_SCENARIO,
            base_seed=seed
        )

        out_csv = os.path.join(OUTPUT_DIR, f"diverse_dataset_{scen}.csv")
        df_scen.to_csv(out_csv, index=False)
        print(f"[OK] Saved: {out_csv}")

        all_dfs.append(df_scen)

    # Dataset global
    df_all = pd.concat(all_dfs, ignore_index=True)

    out_all_csv = os.path.join(OUTPUT_DIR, "diverse_dataset_all_scenarios.csv")
    df_all.to_csv(out_all_csv, index=False)
    print(f"\n[OK] Saved: {out_all_csv}")

    # Distribuições
    scenario_class_dist = pd.crosstab(df_all["scenario"], df_all["best_channel"])
    scenario_class_dist_path = os.path.join(
        OUTPUT_DIR,
        "scenario_best_channel_distribution.csv"
    )
    scenario_class_dist.to_csv(scenario_class_dist_path)

    global_class_dist = df_all["best_channel"].value_counts().sort_index()
    global_class_dist_path = os.path.join(
        OUTPUT_DIR,
        "global_best_channel_distribution.csv"
    )
    global_class_dist.to_csv(global_class_dist_path, header=["count"])

    # Estatísticas resumidas
    summary_cols = [
        "distance_m",
        "rain_rate_mmph",
        "humidity_pct",
        "visibility_km",
        "Cn2",
        "SNR_RF_dB", "SNR_FSO_dB", "SNR_THz_dB",
        "C_RF_bps", "C_FSO_bps", "C_THz_bps",
        "Eb_RF_J_per_bit", "Eb_FSO_J_per_bit", "Eb_THz_J_per_bit"
    ]

    summary_df = df_all.groupby("scenario")[summary_cols].agg(["mean", "std", "min", "max"])
    summary_path = os.path.join(OUTPUT_DIR, "dataset_summary_statistics.csv")
    summary_df.to_csv(summary_path)

    # Plot
    plot_path = os.path.join(OUTPUT_DIR, "scenario_class_distribution.png")
    save_distribution_plot(scenario_class_dist, plot_path)

    # Prints finais
    print("\n" + "=" * 70)
    print("Scenario x best_channel distribution")
    print("=" * 70)
    print(scenario_class_dist)

    print("\n" + "=" * 70)
    print("Global best_channel distribution")
    print("=" * 70)
    print(global_class_dist)

    print("\n" + "=" * 70)
    print("Files generated")
    print("=" * 70)
    print(f"- {scenario_class_dist_path}")
    print(f"- {global_class_dist_path}")
    print(f"- {summary_path}")
    print(f"- {plot_path}")
    print(f"- {out_all_csv}")


if __name__ == "__main__":
    main()