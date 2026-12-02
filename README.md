# Li-ion Battery State-of-Health (SoH) & RUL Predictor

Physics-informed multi-cell Li-ion cycling simulator, causal BMS health indicator extraction, and leakage-free cell-grouped machine learning models for State-of-Health (SoH) and Remaining Useful Life (RUL) prediction.

## Physical Aging Model (`src/cell_simulator.py`)

Simulates 24 Li-ion cells (`3.0 Ah` nominal, `R0 ~ 35 mOhm`) cycled to End-of-Life (`80% SoH`) across C-rates `0.5C-2.5C`, ambient temperatures `25-45 C`, and Depth of Discharge `70-100%`, producing `25,998` total cycle records (EoL span `627-2,213` cycles):

- **SEI-layer parabolic capacity fade**: $\Delta Q_{\text{SEI}}(n) = k_{\text{SEI}} S^{0.55}\sqrt{n}$, where stress severity $S$ combines Arrhenius thermal acceleration ($E_a = 22\text{ kJ/mol}$), C-rate, DoD, and cell-to-cell manufacturing scatter.
- **Knee-point accelerated aging**: Power-law active-material/lithium-plating fade beyond $n_{\text{knee}} \propto S^{-0.82}$.
- **Observable BMS signals**: Internal resistance growth $R_{\text{int}}(n)$, ohmic discharge voltage shift $V_{\text{mean}}(n)$, discharge-curve variance proxy $\log_{10}\text{Var}(\Delta Q(V))$ (Severson et al., *Nature Energy* 2019), round-trip energy efficiency decay, and Joule-heating cell peak temperature.

## Leakage-Free Validation Strategy

- **Cell-Grouped Holdout**: `18` training cells vs `6` completely unseen held-out test cells (`CELL_19, CELL_12, CELL_09, CELL_24, CELL_08, CELL_06`) stratified across lifetime regimes, plus 4-fold `GroupKFold` cross-validation on training cells.
- **Strict BMS Feature Separation**: Indirect SoH estimation excludes direct capacity measurements (`capacity_ah`, `q_fade_from_init`, `fade_slope_20`) so models infer SoH purely from resistance, voltage shift, $\Delta Q(V)$ variance, efficiency, thermal rise, and cumulative thermal-rate stress.

## Computed Benchmark Results (`python main.py`)

| Target | Model | 4-Fold GroupKFold CV RMSE | Held-Out Test RMSE | Held-Out Test MAE | Held-Out Test R2 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RUL (cycles) | **XGBoost** | 76.84 | **44.96** | **33.59** | **0.9886** |
| RUL (cycles) | RandomForest | 119.74 | 76.53 | 51.57 | 0.9670 |
| RUL (cycles) | Ridge | 126.78 | 93.92 | 85.98 | 0.9504 |
| SoH (%) | **XGBoost** | **0.238** | 0.266 | 0.211 | 0.9958 |
| SoH (%) | RandomForest | 0.275 | 0.321 | 0.257 | 0.9939 |
| SoH (%) | **Ridge** | 0.271 | **0.258** | **0.207** | **0.9961** |

Top 5 RUL Health Indicators (XGBoost normalized importance):
1. `energy_eff` (`0.3750`)
2. `v_mean_shift` (`0.1982`)
3. `dod_pct` (`0.1197`)
4. `dq_dv_var_log10` (`0.0893`)
5. `q_fade_from_init` (`0.0790`)

## Repository Structure

```text
10-battery-soh-rul-predictor/
├── data/                         # Generated cell_cycling.csv and cell_metadata.csv
├── src/cell_simulator.py         # 24-cell SEI + knee degradation physics simulator
├── src/features.py               # Causal trailing-window BMS health indicators
├── src/model.py                  # Cell-grouped XGBoost, RandomForest, and Ridge pipeline
├── src/plotting.py               # Degradation, parity, and feature-importance charts
├── main.py                       # End-to-end simulation, training, and export CLI
├── app.py                        # Interactive Streamlit BMS diagnostics dashboard
├── tests/test_battery_ml.py      # Physics monotonicity, zero-leakage, and R2 checks
└── outputs/                      # Exported metrics, test predictions, and figures
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
pytest -q
streamlit run app.py
```

## Author

Ankit Prajapati — M.Tech Sustainable Energy Engineering, IIT Kanpur.
