"""Physically grounded multi-cell Li-ion cycling and degradation simulator.

Models SEI-layer sqrt(n) capacity fade, Arrhenius thermal acceleration,
knee-point accelerated aging, internal resistance growth, ohmic voltage shift,
and discharge-curve Delta Q(V) variance (Severson et al., Nature Energy 2019).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GAS_CONSTANT_J_MOL_K = 8.314
E_ACTIVATION_J_MOL = 22_000.0
T_REF_K = 298.15
NOMINAL_CAPACITY_AH = 3.0
EOL_SOH_PCT = 80.0
MAX_CYCLES = 2500

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class CellSpec:
    cell_id: str
    c_rate: float
    temp_c: float
    dod_pct: float
    r0_mohm: float
    mfg_factor: float


def arrhenius_factor(temp_c: float) -> float:
    temp_k = temp_c + 273.15
    return float(np.exp(-(E_ACTIVATION_J_MOL / GAS_CONSTANT_J_MOL_K) * (1.0 / temp_k - 1.0 / T_REF_K)))


def stress_severity(c_rate: float, temp_c: float, dod_pct: float, mfg_factor: float = 1.0) -> float:
    f_t = arrhenius_factor(temp_c)
    f_c = 1.0 + 0.42 * max(0.0, c_rate - 0.5) ** 1.15
    f_dod = (dod_pct / 80.0) ** 1.35
    return float(f_t * f_c * f_dod * mfg_factor)


def build_cell_fleet(n_cells: int = 24, seed: int = 42) -> list[CellSpec]:
    """Construct a 24-cell cycling test matrix spanning 0.5C-2.5C, 25-45C, 70-100% DoD."""
    rng = np.random.default_rng(seed)
    c_rates = [0.5, 1.0, 1.5, 2.0, 2.5]
    temps = [25.0, 30.0, 35.0, 40.0, 45.0]
    dods = [70.0, 80.0, 90.0, 100.0]

    # Latin-style structured sampling across operating stress regimes
    specs: list[CellSpec] = []
    for idx in range(n_cells):
        c_rate = c_rates[idx % len(c_rates)]
        temp_c = temps[(idx * 2 + idx // len(c_rates)) % len(temps)]
        dod_pct = dods[(idx * 3 + idx // 4) % len(dods)]
        r0 = float(rng.normal(35.0, 1.1))
        mfg = float(np.clip(rng.normal(1.0, 0.045), 0.88, 1.14))
        specs.append(
            CellSpec(
                cell_id=f"CELL_{idx + 1:02d}",
                c_rate=c_rate,
                temp_c=temp_c,
                dod_pct=dod_pct,
                r0_mohm=round(r0, 3),
                mfg_factor=round(mfg, 4),
            )
        )
    return specs


def simulate_single_cell(spec: CellSpec, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Simulate cycle-by-cycle aging until 80% SoH End-of-Life."""
    sev = stress_severity(spec.c_rate, spec.temp_c, spec.dod_pct, spec.mfg_factor)
    n_knee = 1250.0 / (sev ** 0.82)
    current_a = spec.c_rate * NOMINAL_CAPACITY_AH

    cycles = np.arange(1, MAX_CYCLES + 1, dtype=float)
    fade_sei = 0.0034 * (sev ** 0.55) * np.sqrt(cycles)
    knee_progress = np.maximum(0.0, (cycles - n_knee) / n_knee)
    fade_knee = 0.28 * (knee_progress ** 2.05)
    fade_total = fade_sei + fade_knee
    soh_true = 100.0 * (1.0 - fade_total)

    eol_indices = np.where(soh_true <= EOL_SOH_PCT)[0]
    eol_idx = int(eol_indices[0]) if len(eol_indices) > 0 else (MAX_CYCLES - 1)
    eol_cycle = int(cycles[eol_idx])

    sl = slice(0, eol_idx + 1)
    cyc = cycles[sl]
    f_sei = fade_sei[sl]
    f_knee = fade_knee[sl]
    f_tot = fade_total[sl]
    soh_clean = soh_true[sl]
    n_len = len(cyc)

    # Measured capacity with minor instrumentation noise
    cap_ah = NOMINAL_CAPACITY_AH * (soh_clean / 100.0) + rng.normal(0.0, 0.0025, size=n_len)
    soh_meas = 100.0 * cap_ah / NOMINAL_CAPACITY_AH

    # Internal resistance (mOhm) rises with SEI film thickness and knee-point active-material loss
    r_int_mohm = spec.r0_mohm * (1.0 + 2.4 * f_sei + 4.8 * f_knee) + rng.normal(0.0, 0.35, size=n_len)

    # Discharge average voltage drops via ohmic polarization (I * R_int) and cathode impedance shift
    v_mean = 3.68 - current_a * (r_int_mohm / 1000.0) - 0.35 * f_tot + rng.normal(0.0, 0.0018, size=n_len)

    # Discharge curve Delta Q(V) variance proxy (log10 Ah^2) rising ahead of knee onset
    knee_ratio = cyc / n_knee
    dq_var_signal = 1.0 + 48.0 * f_tot + 0.16 * (knee_ratio ** 2.3)
    dq_dv_var_log10 = -5.4 + 2.15 * np.log10(dq_var_signal) + rng.normal(0.0, 0.045, size=n_len)

    # Round-trip energy efficiency decays as ohmic resistance grows
    r_rel_growth = (r_int_mohm - spec.r0_mohm) / spec.r0_mohm
    energy_eff = np.clip(
        0.955 - 0.014 * spec.c_rate - 0.16 * r_rel_growth + rng.normal(0.0, 0.0015, size=n_len),
        0.70,
        0.98,
    )

    # Peak cell surface temperature via Joule heating (I^2 * R_int * R_th, R_th ~ 10 K/W)
    joule_w = (current_a ** 2) * (r_int_mohm / 1000.0)
    t_cell_peak = spec.temp_c + 10.0 * joule_w + rng.normal(0.0, 0.18, size=n_len)

    df = pd.DataFrame(
        {
            "cell_id": spec.cell_id,
            "cycle": cyc.astype(int),
            "c_rate": spec.c_rate,
            "temp_c": spec.temp_c,
            "dod_pct": spec.dod_pct,
            "capacity_ah": np.round(cap_ah, 5),
            "soh_pct": np.round(soh_meas, 4),
            "r_int_mohm": np.round(r_int_mohm, 3),
            "v_mean_v": np.round(v_mean, 5),
            "dq_dv_var_log10": np.round(dq_dv_var_log10, 5),
            "energy_eff": np.round(energy_eff, 5),
            "t_cell_peak_c": np.round(t_cell_peak, 3),
            "eol_cycle": eol_cycle,
            "rul_cycles": (eol_cycle - cyc).astype(int),
        }
    )

    meta = {
        "cell_id": spec.cell_id,
        "c_rate": spec.c_rate,
        "temp_c": spec.temp_c,
        "dod_pct": spec.dod_pct,
        "r0_mohm": spec.r0_mohm,
        "mfg_factor": spec.mfg_factor,
        "stress_severity": round(sev, 4),
        "knee_cycle": round(n_knee, 1),
        "eol_cycle": eol_cycle,
    }
    return df, meta


def generate_dataset(
    n_cells: int = 24,
    seed: int = 42,
    save_dir: Path | None = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = build_cell_fleet(n_cells=n_cells, seed=seed)
    rng = np.random.default_rng(seed + 101)

    frames = []
    meta_rows = []
    for spec in specs:
        df_cell, meta = simulate_single_cell(spec, rng)
        frames.append(df_cell)
        meta_rows.append(meta)

    cycling_df = pd.concat(frames, ignore_index=True)
    meta_df = pd.DataFrame(meta_rows)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        cycling_df.to_csv(save_dir / "cell_cycling.csv", index=False)
        meta_df.to_csv(save_dir / "cell_metadata.csv", index=False)

    return cycling_df, meta_df
