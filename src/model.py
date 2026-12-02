"""Cell-grouped ML training and evaluation for Battery RUL and SoH prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import RUL_FEATURES, SOH_FEATURES

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


@dataclass
class EvaluationBundle:
    metrics_df: pd.DataFrame
    importances_df: pd.DataFrame
    test_predictions_df: pd.DataFrame
    train_cell_ids: list[str]
    test_cell_ids: list[str]
    best_models: dict[str, Any]


def stratified_cell_split(
    meta_df: pd.DataFrame,
    test_fraction: float = 0.25,
) -> tuple[list[str], list[str]]:
    """Deterministic cell-grouped split stratified across EoL lifetime order.

    Every 4th cell in sorted EoL order is assigned to the held-out test set so
    test cells cover fast-, medium-, and slow-aging regimes with zero leakage.
    """
    ordered = meta_df.sort_values("eol_cycle").reset_index(drop=True)
    step = max(2, int(round(1.0 / test_fraction)))
    test_mask = np.zeros(len(ordered), dtype=bool)
    test_mask[1::step] = True
    test_cells = ordered.loc[test_mask, "cell_id"].tolist()
    train_cells = ordered.loc[~test_mask, "cell_id"].tolist()
    return train_cells, test_cells


def _make_models(seed: int = 42) -> dict[str, Any]:
    if HAS_XGBOOST:
        boosted = XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
        boosted_name = "XGBoost"
    else:
        boosted = HistGradientBoostingRegressor(
            max_iter=220,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=2.0,
            random_state=seed,
        )
        boosted_name = "HistGradientBoosting"

    rf = RandomForestRegressor(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=4,
        random_state=seed,
        n_jobs=4,
    )
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ]
    )
    return {
        boosted_name: boosted,
        "RandomForest": rf,
        "Ridge": ridge,
    }


def _evaluate_target(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    target_col: str,
    task_name: str,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, np.ndarray], Any]:
    X_train = train_df[features].to_numpy()
    y_train = train_df[target_col].to_numpy()
    groups_train = train_df["cell_id"].to_numpy()

    X_test = test_df[features].to_numpy()
    y_test = test_df[target_col].to_numpy()

    gkf = GroupKFold(n_splits=4)
    metrics_rows: list[dict[str, Any]] = []
    preds_map: dict[str, np.ndarray] = {}
    imp_rows: list[dict[str, Any]] = []
    best_model = None
    best_rmse = float("inf")

    for name, model in _make_models(seed=seed).items():
        cv_rmses = []
        for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups_train):
            fold_model = _make_models(seed=seed)[name]
            fold_model.fit(X_train[tr_idx], y_train[tr_idx])
            va_pred = fold_model.predict(X_train[va_idx])
            cv_rmses.append(root_mean_squared_error(y_train[va_idx], va_pred))

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if target_col == "rul_cycles":
            y_pred = np.maximum(0.0, y_pred)
        else:
            y_pred = np.clip(y_pred, 60.0, 102.0)

        rmse = float(root_mean_squared_error(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        metrics_rows.append(
            {
                "task": task_name,
                "model": name,
                "cv_rmse_mean": round(float(np.mean(cv_rmses)), 4),
                "test_rmse": round(rmse, 4),
                "test_mae": round(mae, 4),
                "test_r2": round(r2, 4),
            }
        )
        preds_map[name] = y_pred

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

        if hasattr(model, "feature_importances_"):
            for feat, imp in zip(features, model.feature_importances_):
                imp_rows.append(
                    {
                        "task": task_name,
                        "model": name,
                        "feature": feat,
                        "importance": round(float(imp), 5),
                    }
                )

    imp_df = pd.DataFrame(imp_rows)
    return metrics_rows, imp_df, preds_map, best_model


def train_and_evaluate(
    feat_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    seed: int = 42,
) -> EvaluationBundle:
    """Train RUL and SoH predictors under strict cell-grouped holdout."""
    train_cells, test_cells = stratified_cell_split(meta_df, test_fraction=0.25)
    assert set(train_cells).isdisjoint(set(test_cells)), "Cell leakage detected between train and test splits"

    train_df = feat_df[feat_df["cell_id"].isin(train_cells)].reset_index(drop=True)
    test_df = feat_df[feat_df["cell_id"].isin(test_cells)].reset_index(drop=True)

    rul_metrics, rul_imp, rul_preds, best_rul = _evaluate_target(
        train_df, test_df, RUL_FEATURES, "rul_cycles", "RUL_cycles", seed=seed
    )
    soh_metrics, soh_imp, soh_preds, best_soh = _evaluate_target(
        train_df, test_df, SOH_FEATURES, "soh_pct", "SoH_pct", seed=seed
    )

    metrics_df = pd.DataFrame(rul_metrics + soh_metrics)
    importances_df = pd.concat([rul_imp, soh_imp], ignore_index=True)

    pred_out = test_df[["cell_id", "cycle", "c_rate", "temp_c", "dod_pct", "soh_pct", "rul_cycles", "r_int_mohm"]].copy()
    for m_name, arr in rul_preds.items():
        pred_out[f"pred_rul_{m_name}"] = np.round(arr, 2)
    for m_name, arr in soh_preds.items():
        pred_out[f"pred_soh_{m_name}"] = np.round(arr, 3)

    return EvaluationBundle(
        metrics_df=metrics_df,
        importances_df=importances_df,
        test_predictions_df=pred_out,
        train_cell_ids=train_cells,
        test_cell_ids=test_cells,
        best_models={"RUL_cycles": best_rul, "SoH_pct": best_soh},
    )
