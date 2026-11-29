# Methodology

How the pipeline works and why each step exists. Numbers come from the files in `data/clean/`.

## 1. Cleaning (`src/clean.py`)
The raw ERP extract has duplicate loads, inconsistent labels and several kinds of wrong numbers. The goal is one clean row per Date-SKU-Region with every fix logged (34 issue types, 39,766 rows corrected; 248,248 raw rows become 244,592). Order matters: duplicates first, then dates, labels and numbers.
* **Duplicates:** 2,946 exact copies and 736 re-loaded order lines; the latest `Load_Timestamp` wins (business rule 2).
* **Dates:** 9,821 rows in seven formats; 246 rows with a wrong Year or Month column (Date is authoritative); 30 rows dated 2062, a typo for 2026 that is detectable because the date lies after the row's own load time.
* **Labels:** 29 region spellings map to 6, 17 channel spellings to 4, 220 customer spellings to 12 (fuzzy matching against the clean names in `test.csv`), and malformed SKU ids to the `AAA-NNN` format.
* **Prices:** prices are per SKU and change only on 1 January, so a reference price is derived per SKU and price period. Deviations found: x100 (614 rows), x10 (385) and 498 rows booked in EUR (all Europe, Direct OEM, Q1 2022, ratio 0.89).
* **Units vs revenue:** the wrong field is identified by comparing with the series' normal level: revenue x10 (425 rows) or units x10/x100 (368 rows, recovered from revenue divided by price). Negative units (491) are treated as sign errors because their magnitudes match normal orders.
* **Missing is not zero (rule 3):** `-` or blank units with price 0 and revenue 0 are no-order months; rows with units and revenue both missing stay missing and are imputed only for modelling.
* **Cross-file checks:** 42 India rows (Jul-Dec 2021) showed about 10% of the units in the stockout file and were corrected to `Shipped_Units`; one SKU's business unit in the master contradicted its family (all 524 transaction rows agreed with the family).
Independent re-verification against the raw files: `docs/cleaning_audit.txt`.

## 2. Anomalies and unconstrained demand (`src/anomalies.py`)
The task separates **errors (fix)** from **real events (model or exclude)**. For each series, an expected value comes from a seasonal rolling median and outliers are flagged with a robust z-score (median absolute deviation). Each of the 16,784 flags is classified:
* **Data errors:** fixed in the cleaning stage and kept in the register with lineage.
* **Stockouts:** shipped units understate demand. Listed months are replaced by requested units; unlisted shortfalls inside the 2021-22 semiconductor window are estimated; carried-in back-order units are removed from the following month. About 36% of Electrical Assemblies demand could not be shipped over that window .
* **Early buying:** a Nov-Dec 2022 pull-forward ahead of a 9% price rise, followed by a Jan-Feb dip; modelled with flags.
* **One-off orders:** isolated spikes of at least 3x baseline are capped for training.
* **Real events:** each event's effect is measured as observed over expected; events that should not matter (CRM upgrade, trade fair) measure about 1.0, a sanity check on the method.
* **Ordering cycles:** 2,396 series order monthly, 437 every second month, 240 quarterly; zeros off-cycle are normal. 38 series changed cycle, 23 switched customer and 16 stopped ordering (lost accounts).
* **Structural breaks** (`structural_breaks.csv`): pandemic drop, chip shortage, MEA market opening, Helios India capacity step and early buying are measured and each has a stated treatment. The EV shift is in `ev_shift.csv`: EV-only SKUs rose from 0.0% to 9.9% of units while ICE-only SKUs fell from 24% to 13%.

## 3. Features and drivers (`src/model.py`, `src/macro_lags.py`)
* **No leakage:** a direct multi-horizon design. For each forecast origin and horizon h = 1..19, features use only data available at the origin plus inputs known in advance (calendar, macro, lifecycle). The target is demand divided by the trailing 12-month mean, so one model serves large and small series.
* **Features:** seasonal lags and profiles, rolling statistics, size of recent orders, ordering-cycle phase, growth trend, lifecycle (age, months to EOL), static attributes and macro changes at lags 0, 3 and 6.
* **Macro drivers:** auto production leads most families by about two months; PMI and new orders lead Electrical and Hydraulic by two to three months. The lag structure is **not stable** across sub-periods (some correlations change sign), so macro enters as year-over-year changes and gives only a small gain.

## 4. Models and backtest (`src/forecast.py`, `src/tune.py`)
* **Backtest:** rolling origins 2024-10, 2025-04 and 2025-10, retraining at each origin; truth is unconstrained demand. WAPE = sum of absolute errors divided by sum of actuals; bias = (forecast - actual) divided by actual.
* **Result:** WAPE 0.285 (bias +0.021) vs 0.353 for seasonal naive. By horizon: 1 month 0.243, 6 months 0.273, 12 months 0.286, 19 months 0.291.
* **Noise floor:** a forecaster that sees the future and smooths it scores about 0.32 WAPE on monthly-ordering series, so SKU-level accuracy is limited by noise. Aggregates are much more reliable (total 0.052).
* **Objective:** L1, because the forecast that minimises total absolute error is the median, which is exactly what WAPE rewards. It was the best of five LightGBM objectives.
* **Tuning:** Optuna on validation periods that end before the scored periods (LightGBM 19 trials, XGBoost 20, CatBoost 6); tuned LightGBM: num_leaves=33, learning_rate=0.0858, min_data_in_leaf=91, feature_fraction=0.68, bagging_fraction=0.622, lambda_l1=1.59, lambda_l2=3.31, max_bin=63, n_estimators=229; tuned CatBoost: depth=4, learning_rate=0.12, l2_leaf_reg=15.8, iterations=411.
* **Intermittent methods:** Croston, TSB and ADIDA were far worse (WAPE 0.50 and above) because the ordering cycles are deterministic and the ML model learns their phase.

## 5. Special cases (`src/final.py`)
* **Lost accounts** (series with eight or more zero months) are forecast at 0.
* **End of life:** zero after the EOL month; **launches** before their launch month are zero.
* **New launches** (PMP-020, PTC-029, THM-012) follow a ramp curve learned from 6 historic successor pairs, applied to the predecessor's run-rate; predecessors run down to 0.56x between launch and EOL; P10/P90 are 0.5x and 1.8x.
* **Planned Orion Driveline NA shutdown (Jul-Aug 2027):** x0.15, an assumption taken from the only analogue (the Nexon strike, measured 0.145); it moves the 19-month total by less than 0.1% across 0.10-0.50.
* **Intervals:** P10/P90 from LightGBM quantile models, widened by a conformal adjustment per horizon bucket.
* **Prices and revenue:** the 2026 list price with the announced increases (4.5% in 2027, 4.0% in 2028).
* **Hierarchy:** SKU P50 forecasts are bottom-up, so family, region and total forecasts add up exactly. Bottom-up beat proportional top-down and MinT variants on the long-horizon backtest.
* **What-if:** the final models are re-run with a shocked macro indicator over the forecast months; PMI -3 points changes the 19-month total by -0.97%.

## 6. Limitations
No true test scores were available; backtest truth for stockout months is estimated; launch ramps rest on 6 pairs and the shutdown factor on one analogue; top-model differences are small; macro effects are small and unstable.

## 7. Glossary
**Unconstrained demand:** what customers asked for, ignoring supply limits. **WAPE:** weighted absolute percentage error. **Leakage:** using information from after the forecast date. **Rolling-origin backtest:** repeating the forecast test at several past dates. **Direct multi-horizon:** one model predicts h months ahead from today's information. **ADI / CV2:** average gap between orders and variability of order size, used to classify intermittent demand. **Conformal widening:** widening intervals using past errors so coverage matches the target. **Bottom-up reconciliation:** forecast the leaves and sum upward so every level agrees.
