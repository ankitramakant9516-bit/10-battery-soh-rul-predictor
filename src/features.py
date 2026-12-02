"""Causal health indicator extraction from multi-cell cycling trajectories."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.cell_simulator import arrhenius_factor

RUL_FEATURES = [
    "cycle",
    "c_rate",
    "temp_c",
    "dod_pct",
    "q_fade_from_init",
    "fade_slope_20",
    "fade_accel_20",
    "dq_dv_var_log10",
    "r_int_ratio",
    "r_int_slope_20",
    "v_mean_shift",
    "energy_eff",
    "energy_eff_decay",
    "t_rise_c",
    "temp_stress_integral",
]

# Indirect BMS diagnostics only: excludes direct capacity measurements so SoH estimation is non-trivial
SOH_FEATURES = [
    "cycle",
    "c_rate",
    "temp_c",
    "dod_pct",
    "dq_dv_var_log10",
    "r_int_ratio",
    "r_int_slope_20",
    "v_mean_shift",
    "energy_eff",
    "energy_eff_decay",
    "t_rise_c",
    "temp_stress_integral",
]


def _extract_cell_features(cell_df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = cell_df.sort_values("cycle").copy()

    q0 = float(df["capacity_ah"].iloc[:5].mean())
    r0 = float(df["r_int_mohm"].iloc[:5].mean())
    v0 = float(df["v_mean_v"].iloc[:5].mean())
    e0 = float(df["energy_eff"].iloc[:5].mean())

    df["q_fade_from_init"] = (q0 - df["capacity_ah"]) / q0
    df["r_int_ratio"] = df["r_int_mohm"] / r0
    df["v_mean_shift"] = df["v_mean_v"] - v0
    df["energy_eff_decay"] = e0 - df["energy_eff"]
    df["t_rise_c"] = df["t_cell_peak_c"] - df["temp_c"]

    # Causal rolling slopes over trailing cycle window (no lookahead)
    df["fade_slope_20"] = df["q_fade_from_init"].diff(window).fillna(0.0) / float(window)
    df["fade_accel_20"] = df["fade_slope_20"].diff(window).fillna(0.0) / float(window)
    df["r_int_slope_20"] = df["r_int_ratio"].diff(window).fillna(0.0) / float(window)

    # Cumulative Arrhenius-weighted thermal-rate stress integral
    arrh = df["t_cell_peak_c"].map(arrhenius_factor).to_numpy()
    cycle_stress = arrh * (1.0 + 0.4 * df["c_rate"].to_numpy()) * (df["dod_pct"].to_numpy() / 100.0)
    df["temp_stress_integral"] = np.cumsum(cycle_stress)

    return df


def build_feature_table(cycling_df: pd.DataFrame, min_cycle: int = 25) -> pd.DataFrame:
    """Compute causal cycle-window health features per cell and filter warm-up cycles."""
    parts = [
        _extract_cell_features(grp)
        for _, grp in cycling_df.groupby("cell_id", sort=True)
    ]
    feat_df = pd.concat(parts, ignore_index=True)
    feat_df = feat_df[feat_df["cycle"] >= min_cycle].reset_index(drop=True)
    return feat_df
