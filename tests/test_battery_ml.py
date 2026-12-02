"""Physical degradation, leakage-prevention, and ML accuracy tests."""

from __future__ import annotations

import numpy as np

from src.cell_simulator import CellSpec, generate_dataset, simulate_single_cell
from src.features import RUL_FEATURES, SOH_FEATURES, build_feature_table
from src.model import stratified_cell_split, train_and_evaluate


def test_higher_stress_shortens_eol_monotonically() -> None:
    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(1)
    rng3 = np.random.default_rng(1)
    _, mild = simulate_single_cell(CellSpec("MILD", c_rate=0.5, temp_c=25.0, dod_pct=70.0, r0_mohm=35.0, mfg_factor=1.0), rng1)
    _, med = simulate_single_cell(CellSpec("MED", c_rate=1.5, temp_c=35.0, dod_pct=85.0, r0_mohm=35.0, mfg_factor=1.0), rng2)
    _, harsh = simulate_single_cell(CellSpec("HARSH", c_rate=2.5, temp_c=45.0, dod_pct=100.0, r0_mohm=35.0, mfg_factor=1.0), rng3)
    assert int(mild["eol_cycle"]) > int(med["eol_cycle"]) > int(harsh["eol_cycle"])


def test_internal_resistance_grows_over_cycling() -> None:
    df, _ = simulate_single_cell(
        CellSpec("C1", c_rate=1.5, temp_c=35.0, dod_pct=90.0, r0_mohm=35.0, mfg_factor=1.0),
        np.random.default_rng(7),
    )
    assert df["r_int_mohm"].iloc[-10:].mean() > df["r_int_mohm"].iloc[:10].mean() * 1.3
    assert df["soh_pct"].iloc[-1] <= 80.5


def test_soh_features_exclude_direct_capacity_leakage() -> None:
    forbidden = {"capacity_ah", "soh_pct", "q_fade_from_init", "fade_slope_20", "fade_accel_20", "rul_cycles", "eol_cycle"}
    assert forbidden.isdisjoint(set(SOH_FEATURES))
    assert "rul_cycles" not in RUL_FEATURES and "eol_cycle" not in RUL_FEATURES


def test_strict_cell_grouped_split_zero_overlap() -> None:
    _, meta_df = generate_dataset(n_cells=24, seed=42, save_dir=None)
    train_ids, test_ids = stratified_cell_split(meta_df, test_fraction=0.25)
    assert len(train_ids) == 18
    assert len(test_ids) == 6
    assert set(train_ids).isdisjoint(set(test_ids))
    assert set(train_ids) | set(test_ids) == set(meta_df["cell_id"])


def test_models_achieve_strong_held_out_generalization() -> None:
    cycling_df, meta_df = generate_dataset(n_cells=24, seed=42, save_dir=None)
    feat_df = build_feature_table(cycling_df, min_cycle=25)
    bundle = train_and_evaluate(feat_df, meta_df, seed=42)

    rul_best = bundle.metrics_df[bundle.metrics_df["task"] == "RUL_cycles"].sort_values("test_rmse").iloc[0]
    soh_best = bundle.metrics_df[bundle.metrics_df["task"] == "SoH_pct"].sort_values("test_rmse").iloc[0]

    assert rul_best["test_r2"] > 0.85
    assert soh_best["test_r2"] > 0.90
    assert (bundle.test_predictions_df["pred_rul_RandomForest"] >= 0.0).all()
