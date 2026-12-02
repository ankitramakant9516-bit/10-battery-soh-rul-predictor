"""Interactive Streamlit dashboard for Li-ion Battery SoH & RUL Diagnostics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.cell_simulator import generate_dataset
from src.features import build_feature_table
from src.model import EvaluationBundle, stratified_cell_split, train_and_evaluate

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Battery SoH & RUL Diagnostics", layout="wide")
st.title("Li-ion Battery State-of-Health (SoH) & RUL Predictor")
st.caption("Physics-informed degradation fleet, causal BMS health indicators, and cell-grouped ML diagnostics.")


@st.cache_data(show_spinner="Loading 24-cell fleet diagnostics...")
def load_pipeline():
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    cached_paths = [
        data_dir / "cell_cycling.csv",
        data_dir / "cell_metadata.csv",
        out_dir / "model_metrics.csv",
        out_dir / "feature_importances.csv",
        out_dir / "test_predictions.csv",
    ]
    if all(p.exists() for p in cached_paths):
        cycling_df = pd.read_csv(cached_paths[0])
        meta_df = pd.read_csv(cached_paths[1])
        metrics_df = pd.read_csv(cached_paths[2])
        importances_df = pd.read_csv(cached_paths[3])
        test_preds_df = pd.read_csv(cached_paths[4])
        train_ids, test_ids = stratified_cell_split(meta_df)
        bundle = EvaluationBundle(
            metrics_df=metrics_df,
            importances_df=importances_df,
            test_predictions_df=test_preds_df,
            train_cell_ids=train_ids,
            test_cell_ids=test_ids,
            best_models={},
        )
        return cycling_df, meta_df, bundle

    cycling_df, meta_df = generate_dataset(n_cells=24, seed=42, save_dir=None)
    feat_df = build_feature_table(cycling_df, min_cycle=25)
    bundle = train_and_evaluate(feat_df, meta_df, seed=42)
    return cycling_df, meta_df, bundle


cycling_df, meta_df, bundle = load_pipeline()

rul_models = bundle.metrics_df[bundle.metrics_df["task"] == "RUL_cycles"]["model"].tolist()
with st.sidebar:
    st.header("Diagnostic Controls")
    selected_model = st.selectbox("Model Architecture", rul_models, index=0)
    selected_cell = st.selectbox("Held-Out Test Cell", bundle.test_cell_ids, index=0)

rul_row = bundle.metrics_df[(bundle.metrics_df["task"] == "RUL_cycles") & (bundle.metrics_df["model"] == selected_model)].iloc[0]
soh_row = bundle.metrics_df[(bundle.metrics_df["task"] == "SoH_pct") & (bundle.metrics_df["model"] == selected_model)].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("RUL Test RMSE", f"{rul_row['test_rmse']:.1f} cycles")
c2.metric("RUL Test R2", f"{rul_row['test_r2']:.3f}")
c3.metric("SoH Test RMSE", f"{soh_row['test_rmse']:.2f} %")
c4.metric("SoH Test R2", f"{soh_row['test_r2']:.3f}")

tab_diag, tab_fleet, tab_bench = st.tabs(["Held-Out Cell Diagnostics", "24-Cell Fleet Aging", "Model Benchmark & Features"])

with tab_diag:
    cell_pred = bundle.test_predictions_df[bundle.test_predictions_df["cell_id"] == selected_cell]
    cell_meta = meta_df[meta_df["cell_id"] == selected_cell].iloc[0]
    st.caption(
        f"{selected_cell} | {cell_meta['c_rate']}C | {cell_meta['temp_c']:.0f} C | "
        f"{cell_meta['dod_pct']:.0f}% DoD | True EoL: {int(cell_meta['eol_cycle'])} cycles"
    )

    col_a, col_b = st.columns(2)
    with col_a:
        fig_rul = go.Figure()
        fig_rul.add_trace(go.Scatter(x=cell_pred["cycle"], y=cell_pred["rul_cycles"], name="True RUL", line={"color": "#111111", "width": 2.2}))
        fig_rul.add_trace(go.Scatter(x=cell_pred["cycle"], y=cell_pred[f"pred_rul_{selected_model}"], name=f"Predicted RUL ({selected_model})", line={"color": "#2471a3", "dash": "dash"}))
        fig_rul.update_layout(title="Remaining Useful Life Trajectory", xaxis_title="Cycle", yaxis_title="RUL (cycles)")
        st.plotly_chart(fig_rul, use_container_width=True)

    with col_b:
        fig_soh = go.Figure()
        fig_soh.add_trace(go.Scatter(x=cell_pred["cycle"], y=cell_pred["soh_pct"], name="True SoH", line={"color": "#111111", "width": 2.2}))
        fig_soh.add_trace(go.Scatter(x=cell_pred["cycle"], y=cell_pred[f"pred_soh_{selected_model}"], name=f"Indirect BMS SoH ({selected_model})", line={"color": "#1e8449", "dash": "dash"}))
        fig_soh.add_hline(y=80.0, line_dash="dot", line_color="#c0392b", annotation_text="EoL (80%)")
        fig_soh.update_layout(title="Indirect SoH Estimation Trajectory", xaxis_title="Cycle", yaxis_title="SoH (%)")
        st.plotly_chart(fig_soh, use_container_width=True)

with tab_fleet:
    fig_fleet = px.line(
        cycling_df,
        x="cycle",
        y="soh_pct",
        color="cell_id",
        hover_data=["c_rate", "temp_c", "dod_pct", "r_int_mohm"],
        title="Simulated 24-Cell Cycling Fleet (SEI + Knee Degradation)",
        labels={"soh_pct": "State of Health (%)", "cycle": "Cycle Number"},
    )
    fig_fleet.add_hline(y=80.0, line_dash="dash", line_color="red")
    st.plotly_chart(fig_fleet, use_container_width=True)
    st.dataframe(meta_df, use_container_width=True, hide_index=True)

with tab_bench:
    st.dataframe(bundle.metrics_df, use_container_width=True, hide_index=True)
    imp_sub = bundle.importances_df[bundle.importances_df["model"] == selected_model]
    if not imp_sub.empty:
        fig_imp = px.bar(
            imp_sub.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            color="task",
            barmode="group",
            orientation="h",
            title=f"Health Indicator Importances ({selected_model})",
        )
        st.plotly_chart(fig_imp, use_container_width=True)
