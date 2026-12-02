"""Diagnostic degradation and prediction parity charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_degradation_curves(cycling_df: pd.DataFrame, meta_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    cmap = plt.get_cmap("viridis")
    sev_min = float(meta_df["stress_severity"].min())
    sev_max = float(meta_df["stress_severity"].max())

    for row in meta_df.itertuples():
        sub = cycling_df[cycling_df["cell_id"] == row.cell_id]
        norm_s = (row.stress_severity - sev_min) / max(1e-6, sev_max - sev_min)
        col = cmap(1.0 - norm_s)
        axes[0].plot(sub["cycle"], sub["soh_pct"], color=col, alpha=0.82, linewidth=1.3)
        axes[1].plot(sub["cycle"], sub["r_int_mohm"], color=col, alpha=0.82, linewidth=1.3)

    axes[0].axhline(80.0, color="#c0392b", linestyle="--", linewidth=1.1, label="EoL Threshold (80% SoH)")
    axes[0].set_xlabel("Cycle Number")
    axes[0].set_ylabel("State of Health (%)")
    axes[0].set_title("24-Cell Capacity Fade Trajectories (SEI + Knee Aging)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False)

    axes[1].set_xlabel("Cycle Number")
    axes[1].set_ylabel("Internal Resistance (mOhm)")
    axes[1].set_title("Internal Resistance Growth Across Operating Regimes")
    axes[1].grid(alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=sev_min, vmax=sev_max))
    cbar = fig.colorbar(sm, ax=axes[1])
    cbar.set_label("Relative Stress Severity (low = dark, inverted)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_parity_and_trajectories(pred_df: pd.DataFrame, best_rul_model: str, best_soh_model: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    rul_col = f"pred_rul_{best_rul_model}"
    soh_col = f"pred_soh_{best_soh_model}"

    for cid, grp in pred_df.groupby("cell_id"):
        axes[0].scatter(grp["rul_cycles"], grp[rul_col], s=9, alpha=0.55, label=cid)
        axes[1].scatter(grp["soh_pct"], grp[soh_col], s=9, alpha=0.55, label=cid)

    r_max = max(float(pred_df["rul_cycles"].max()), float(pred_df[rul_col].max()))
    axes[0].plot([0, r_max], [0, r_max], "k--", linewidth=1.0)
    axes[0].set_xlabel("True RUL (cycles)")
    axes[0].set_ylabel(f"Predicted RUL ({best_rul_model})")
    axes[0].set_title(f"Held-Out Test Cells: RUL Parity ({best_rul_model})")
    axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7.5, markerscale=1.8)

    axes[1].plot([79, 100], [79, 100], "k--", linewidth=1.0)
    axes[1].set_xlabel("True SoH (%)")
    axes[1].set_ylabel(f"Predicted SoH ({best_soh_model})")
    axes[1].set_title(f"Held-Out Test Cells: Indirect BMS SoH Parity ({best_soh_model})")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, (task, title) in zip(
        axes,
        [("RUL_cycles", f"RUL Feature Importance ({model_name})"), ("SoH_pct", f"SoH Feature Importance ({model_name})")],
    ):
        sub = imp_df[(imp_df["task"] == task) & (imp_df["model"] == model_name)]
        sub = sub.sort_values("importance", ascending=True).tail(10)
        ax.barh(sub["feature"], sub["importance"], color="#2471a3")
        ax.set_xlabel("Normalized Importance")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
