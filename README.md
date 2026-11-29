# Celeris Planning Control Tower

**Live demo:** https://celeris-planning-control-tower.streamlit.app

**Demand forecasting, anomaly detection and a planning dashboard for Celeris Automobili Industrial.**
Built for the MKS AI/ML Hackathon, Phase 2 (Team Pursuit4more).

The project cleans a messy ERP sales extract (2019-01 to 2026-10), separates data errors from real business events, and forecasts **unconstrained monthly demand** for about 600 SKUs in 6 regions for **Nov 2026 - May 2028**, with P10 / P50 / P90 ranges. An 11-tab Streamlit dashboard lets planners explore history and forecast on one timeline.

## Key results
| Metric | Result |
|---|---|
| Backtest WAPE (3 rolling origins) | **0.285** vs 0.353 for seasonal naive (19% lower) |
| Held-out origin (2026-04, months 1-6 ahead; never used for selection) | 0.255 vs 0.334 for seasonal naive |
| Accuracy by hierarchy level (bottom-up) | family 0.067, **total 0.052** (seasonal naive total 0.077) |
| P10-P90 interval coverage (target 80%) | 82% (calibrated on other origins) |
| Data cleaning | 34 issue types, 39,766 rows corrected, logged in `data_quality_report.json` |
| Anomaly register | 16,784 flagged points classified as error, stockout, early buying, one-off order, event or ordering cycle |
| 19-month forecast (P50) | 2.72M units, about USD 2.19B (2027: 1.72M units) |

![Forecast](docs/forecast_total.png)
![Accuracy](docs/backtest_accuracy.png)

## Quick start
```bash
pip install -r requirements.txt
streamlit run app/dashboard.py        # dashboard: pipeline outputs are already included in data/clean/
python run_pipeline.py                # optional: rebuild everything (needs the 7 competition CSVs in data/raw/; about 12 min on 1 CPU)
pytest -q                             # automated checks (one test needs data/raw and is skipped without it)
```
The competition CSVs are not committed; place them in `data/raw/` to re-run the pipeline. `python run_pipeline.py` is deterministic: running it twice gives an identical `submission.csv`.

## How it works
```mermaid
flowchart LR
  A[7 raw CSVs] --> B[Cleaning]
  B --> C[Anomalies and unconstrained demand]
  C --> D[Features, macro drivers, structural breaks]
  D --> E[Models and rolling-origin backtest]
  E --> F[Final forecast P10 / P50 / P90]
  F --> G[submission.csv]
  B --> H[Dashboard]
  C --> H
  E --> H
  F --> H
```
1. **Cleaning** (`src/clean.py`): duplicates, seven date formats, impossible dates, label and customer spellings, prices booked in EUR, 10x/100x price and unit slips, units vs revenue, missing rows (never treated as zero), macro indicator errors, and master-data contradictions. Every fix is logged.
2. **Anomalies** (`src/anomalies.py`): robust z-scores against a seasonal baseline; each flag is classified as an error (fixed) or a real event (modelled or excluded). Stockout months are replaced by requested demand to estimate unconstrained demand.
3. **Features** (`src/model.py`, `src/macro_lags.py`, `src/structural.py`): calendar, lags, seasonal profiles, ordering-cycle phase, lifecycle, macro changes, structural breaks and the EV shift.
4. **Models** (`src/forecast.py`, `src/final.py`): a direct multi-horizon global model (average of tuned LightGBM and CatBoost, L1 objective) evaluated on a leakage-free rolling-origin backtest; P10/P90 from quantile models with conformal widening.
5. **Special cases**: lost accounts, end of life, new launches through their predecessor, and a planned customer shutdown.
6. **Dashboard** (`app/dashboard.py`): reads only the pipeline outputs in `data/clean/`.

Details and reasoning: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md). Judgment calls: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Dashboard
One app with two parts and shared filters (family, SKU, region, channel, customer, with a reset button).

| Tab | Part | Shows |
|---|---|---|
| Executive overview | both | units and revenue, history into forecast on one timeline, mix by family / region / channel, headline 19-month forecast, key insights |
| Data health | training data | issues by type and file, rows affected, before vs after, profile of every input file |
| Demand explorer | training data | drill-down family > SKU > region > customer, seasonality heatmap, zero months, launch / EOL markers |
| Anomaly monitor | training data | flagged points with type, reason and action; structural breaks; event and holiday effects |
| Forecast & accuracy | prediction | forecast with P10/P50/P90 band; WAPE and bias by family, region and horizon; hierarchy accuracy; model leaderboard; feature importance |
| Stockouts | training data | requested vs shipped vs lost units |
| Exceptions | prediction | largest forecast changes, most anomalies, lost accounts, customer switches |
| Macro drivers | training data | lead/lag heatmap, lag stability, shift to electric vehicles |
| Lifecycle & procurement | prediction | launches and end of life, P90 procurement view |
| What-if | prediction | macro scenarios (e.g. PMI -3 points) re-run through the model |
| Download | | filtered history, forecast and anomaly register |

## Repository structure
```
README.md  submission.csv  requirements.txt  run_pipeline.py
app/         dashboard.py (+ requirements.txt for Streamlit Cloud)
src/         clean.py, anomalies.py, structural.py, macro_lags.py, model.py, forecast.py, final.py, marts.py   <- pipeline
             tune.py, experiments.py, final_eval.py, stats_models.py                                           <- model selection
             eval_harness.py, accuracy_experiments.py, special_case_evidence.py,
             hierarchy_reconciliation.py, cleaning_audit.py                                                    <- validation (need data/exp from a full run)
tests/       automated checks on cleaned data and the submission
data/clean/  pipeline outputs read by the dashboard; validation/ holds the evidence tables
data/params/ tuned hyper-parameters and Optuna trial logs
docs/        METHODOLOGY.md, DECISIONS.md, MODEL_VALIDATION.md, cleaning_audit.txt, figures
.streamlit/  dashboard theme
```

## Requirement coverage
| Workstream | Item | Where |
|---|---|---|
| 1 Cleaning | Core: profile all files, labels and dates, de-duplication, one row per Date-SKU-Region, units x price = revenue, unit and currency errors, missing rows vs zeros, clean indicators | `src/clean.py`, `data_quality_report.json` (`file_profiles`, `issues`), `clean_sales.parquet`, `macro_clean.csv` |
| | Advanced/Expert: tested one-command pipeline, machine-readable data-quality report | `run_pipeline.py`, `tests/`, `data_quality_report.json` |
| 2 Anomalies | Core: outliers, errors vs real events, anomaly register | `anomaly_register.csv` (type, reason, action) |
| | Advanced: structural breaks, early buying, holidays, stockouts, unconstrained demand | `structural_breaks.csv`, `event_effects.csv`, `panel.parquet` |
| | Expert: ordering-cycle changes, customer switches, lost accounts, master data vs transactions | `series_profile.csv`, `customer_switches.csv`, `master_data_issues.csv` |
| 3 Features | Core: calendar, lags, rolling statistics, intermittency class | `src/model.py`, `series_profile.csv` (ADI, CV2, class) |
| | Advanced: which indicator leads which family; event and lifecycle features | `macro_lag_heatmap.csv`; early-buy, post-dip, age and months-to-EOL features |
| | Expert: stability of the lag structure; the shift to electric vehicles | `macro_lag_stability.csv`; `ev_shift.csv` |
| 4 Forecasting | Core: two baselines, a better model, time-based backtest | seasonal naive, 12-month average x seasonal index, LightGBM / CatBoost; `backtest_metrics.csv` |
| | Advanced: intermittent methods, global ML model, rolling-origin backtest with a 19-month horizon | Croston in the backtest; TSB, ADIDA, ETS, Theta in the model comparison; 3 origins |
| | Expert: launches via Replaces_SKU, EOL, events in the window, P10/P50/P90, coherent forecasts | `src/final.py`, `forecast.parquet`, bottom-up hierarchy |
| 5 Dashboard | Core: the 5 required views in two parts with shared filters; history and forecast on one timeline | `app/dashboard.py` |
| | Advanced/Expert: optional views | macro heatmap, what-if, P90 procurement, lifecycle, stockouts and lost sales, exception list, data download (deployed on Streamlit Community Cloud) |

## Model selection and validation
Final P50 = average of tuned LightGBM and tuned CatBoost. Leaderboard over the three rolling origins (weighted ensembles use leave-one-origin-out weights; the final model is the equal-weight average of the two tuned models):

| Model | WAPE (pooled) | Bias |
|---|---|---|
| Ensemble: LightGBM + CatBoost (tuned) | 0.2855 | +0.022 |
| Ensemble: average of 5 ML models | 0.2855 | +0.025 |
| Ensemble: weights fitted leave-one-origin-out | 0.2856 | +0.022 |
| Ensemble: LightGBM + CatBoost + XGBoost (tuned) | 0.2858 | +0.026 |
| CatBoost (Optuna-tuned) | 0.2860 | +0.015 |
| LightGBM (default L1) | 0.2862 | +0.028 |
| LightGBM (Optuna-tuned) | 0.2870 | +0.029 |
| CatBoost (default MAE) | 0.2874 | +0.019 |
| XGBoost (Optuna-tuned) | 0.2878 | +0.033 |
| LightGBM, previous feature set | 0.2880 | +0.030 |
| Seasonal naive | 0.3525 | +0.012 |

Sixteen model variants were compared at the first origin (boosting, bagging, linear and statistical), plus the baselines; L1 was the best objective, and Optuna tuning gave only small gains. Paired bootstrap tests, a held-out origin, hierarchy reconciliation comparison, launch-ramp validation and interval calibration are in [`docs/MODEL_VALIDATION.md`](docs/MODEL_VALIDATION.md); the cleaning was re-verified against the raw files in [`docs/cleaning_audit.txt`](docs/cleaning_audit.txt).

Hierarchy accuracy (SKU forecasts summed bottom-up, so every level adds up exactly):

| Level | Final model WAPE | Seasonal naive WAPE |
|---|---|---|
| SKU x Region (leaf) | 0.285 | 0.358 |
| SKU | 0.180 | 0.218 |
| Family x Region | 0.084 | 0.106 |
| Family | 0.067 | 0.092 |
| Region | 0.060 | 0.080 |
| Total | 0.052 | 0.077 |

## Deploying the dashboard (Streamlit Community Cloud)
1. Push this repository to GitHub (`data/clean/`, about 26 MB, must be included because the dashboard reads it).
2. On share.streamlit.io choose the repository, branch `main`, main file `app/dashboard.py`. `app/requirements.txt` is the lean dependency list for the app.
3. The free tier has limited memory; if the app runs out of memory, run it locally with `streamlit run app/dashboard.py`.

## Limitations
* No true test scores were available: backtest truth for stockout months is itself an estimate.
* New-launch ramps rest on 6 historical successor pairs; the planned Orion shutdown factor (x0.15) rests on one analogue (the Nexon strike).
* Differences between the top models are small; the forecast is mainly a strong seasonal model with ordering-cycle awareness (seasonal-history features carry 94% of the model's importance, macro indicators 1.4%).
* Macro effects are small and their lag structure is unstable, so the what-if view is a sensitivity analysis, not a prediction.
* The dashboard is deployed on Streamlit Community Cloud and was also tested with Streamlit's automated test harness.
