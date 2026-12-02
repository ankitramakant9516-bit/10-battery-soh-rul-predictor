"""Headless pipeline: simulate 24-cell cycling dataset, train/evaluate RUL & SoH models."""

from __future__ import annotations

from pathlib import Path

from src.cell_simulator import generate_dataset
from src.features import build_feature_table
from src.model import train_and_evaluate
from src.plotting import (
    plot_degradation_curves,
    plot_feature_importance,
    plot_parity_and_trajectories,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cycling_df, meta_df = generate_dataset(n_cells=24, seed=42)
    feat_df = build_feature_table(cycling_df, min_cycle=25)
    bundle = train_and_evaluate(feat_df, meta_df, seed=42)

    bundle.metrics_df.to_csv(OUT_DIR / "model_metrics.csv", index=False)
    bundle.importances_df.to_csv(OUT_DIR / "feature_importances.csv", index=False)
    bundle.test_predictions_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)

    best_rul_row = bundle.metrics_df[bundle.metrics_df["task"] == "RUL_cycles"].sort_values("test_rmse").iloc[0]
    best_soh_row = bundle.metrics_df[bundle.metrics_df["task"] == "SoH_pct"].sort_values("test_rmse").iloc[0]
    imp_model = "RandomForest"
    if "XGBoost" in set(bundle.importances_df["model"]):
        imp_model = "XGBoost"

    plot_degradation_curves(cycling_df, meta_df, OUT_DIR / "degradation_curves.png")
    plot_parity_and_trajectories(
        bundle.test_predictions_df,
        best_rul_model=str(best_rul_row["model"]),
        best_soh_model=str(best_soh_row["model"]),
        out_path=OUT_DIR / "parity_plots.png",
    )
    plot_feature_importance(bundle.importances_df, model_name=imp_model, out_path=OUT_DIR / "feature_importance.png")

    print(
        f"Simulated {len(meta_df)} cells ({len(cycling_df):,} total cycles; "
        f"EoL range {meta_df['eol_cycle'].min()}-{meta_df['eol_cycle'].max()} cycles)."
    )
    print(f"Cell-grouped split: {len(bundle.train_cell_ids)} train cells / {len(bundle.test_cell_ids)} held-out test cells.")
    print(f"Held-out test cells: {', '.join(bundle.test_cell_ids)}\n")
    print("=== Held-Out Test & 4-Fold GroupKFold CV Metrics ===")
    print(bundle.metrics_df.to_string(index=False))

    top_rul_imp = (
        bundle.importances_df[(bundle.importances_df["task"] == "RUL_cycles") & (bundle.importances_df["model"] == imp_model)]
        .sort_values("importance", ascending=False)
        .head(5)
    )
    print(f"\n=== Top 5 RUL Health Indicators ({imp_model}) ===")
    print(top_rul_imp[["feature", "importance"]].to_string(index=False))


if __name__ == "__main__":
    main()
