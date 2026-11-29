# MODEL_VALIDATION.md - extra validation of the submitted model

Run after the model was built, with a frozen evaluation harness (`src/eval_harness.py`). **Scope: sections A, C and D and part of B were completed; what was not run is listed at the end.**
Every number here comes from files in `data/clean/` (`experiments_log.csv`, `validation/*.csv`) or `docs/cleaning_audit.txt`.

## Evaluation protocol (frozen)
* Selection origins 2024-10, 2025-04, 2025-10 (horizons up to 19, 18, 12). **Held-out origin 2026-04 (horizons 1-6 only, data ends 2026-10)**, used only as a final check.
* WAPE = sum|a-f| / sum(a); Bias = (sum f - sum a) / sum(a). Truth = unconstrained demand. Same scored rows for every model.
* Significance: paired WAPE difference on identical rows, 95% bootstrap interval resampling **series** (not rows), 2000 resamples.
* Keep rule for a change: interval excludes zero, wins on at least 2 of the 3 selection origins, |bias| not worse by more than 0.01, no horizon band worse by more than 0.005, and the held-out origin is not worse.
* Reproducibility: recomputing the baseline from scratch matched the stored predictions exactly (max abs difference 0.000000 on 166,074 rows).

## Headline on the held-out origin (2026-04, months 1-6 ahead)
Final ensemble WAPE **0.2553** vs seasonal naive 0.3338. On the 3 selection origins: ensemble 0.2821 vs seasonal naive 0.3525 (same rows).

## A. Is the model better than the alternatives? (negative = first model better)
| change | paired_wape_diff | ci95_lo | ci95_hi | origin_wins | heldout_diff | decision |
|---|---|---|---|---|---|---|
| ens vs snaive | -0.0705 | -0.0734 | -0.0674 | 3/3 | -0.0784 | NOT SIGNIFICANT / REJECT |
| lgb vs snaive | -0.0695 | -0.0724 | -0.0664 | 3/3 | -0.0770 | NOT SIGNIFICANT / REJECT |
| cat vs snaive | -0.0695 | -0.0724 | -0.0663 | 3/3 | -0.0781 | KEEP |
| ens vs lgb | -0.0009 | -0.0013 | -0.0006 | 2/3 | -0.0014 | KEEP |
| ens vs cat | -0.0012 | -0.0015 | -0.0008 | 2/3 | -0.0003 | KEEP |
| cat vs lgb | 0.0003 | -0.0005 | 0.0010 | 1/3 | -0.0011 | NOT SIGNIFICANT / REJECT |

Reading: all ML models beat seasonal naive by a wide margin. The ensemble beats each single model with an interval that excludes zero, but the gain is about 0.001 WAPE, which is practically small. LightGBM vs CatBoost is not significantly different.

## B. Accuracy experiments completed (candidate vs current LightGBM, one change at a time)
| change | paired_wape_diff | ci95_lo | ci95_hi | origin_wins | bias_candidate | bias_baseline | band_diffs | heldout_diff | decision |
|---|---|---|---|---|---|---|---|---|---|
| grouped_h | 0.0019 | 0.0013 | 0.0024 | 1/3 | 0.0234 | 0.0229 | {"h1-6": -0.0041, "h7-12": 0.0009, "h13-19": 0.0113} | -0.0014 | REVERT |
| cycle_models | 0.0001 | -0.0006 | 0.0008 | 1/3 | 0.0265 | 0.0229 | {"h1-6": -0.0, "h7-12": 0.0018, "h13-19": -0.002} | -0.0010 | REVERT |
| per_h | 0.0038 | 0.0030 | 0.0046 | 0/3 | 0.0200 | 0.0229 | {"h1-6": 0.0004, "h7-12": 0.0025, "h13-19": 0.01} | 0.0022 | REVERT |
| log1p_target | -0.0050 | -0.0067 | -0.0035 | 3/3 | 0.0009 | 0.0229 | {"h1-6": 0.0011, "h7-12": -0.0058, "h13-19": -0.0123} | 0.0027 | REVERT (held-out significantly worse) |
| raw_target | -0.0037 | -0.0055 | -0.0020 | 3/3 | -0.0004 | 0.0229 | {"h1-6": 0.0028, "h7-12": -0.0053, "h13-19": -0.0101} | 0.0047 | REVERT (held-out significantly worse) |

Reading: per-horizon and grouped-horizon models are worse; separate cycle-class models make no significant difference. **Log1p and raw targets improve the selection origins (and cut bias from +0.023 to about 0) but the gain is entirely at horizons 7-19; at horizons 1-6 they are worse, and the held-out origin (horizons 1-6) is significantly worse. Under the held-out rule they were NOT adopted.** A horizon-specific hybrid is a promising idea that could not be confirmed on the held-out origin because it has no horizons above 6.

## C. Evidence for the special rules
**New launches, leave-one-pair-out (n = 6 historical successor pairs, first 12 months each):**
| index | method | mean_wape | median_wape | n_pairs | months |
|---|---|---|---|---|---|
| 0 | flat = predecessor rate | 0.5951 | 0.4083 | 6 | 72 |
| 1 | ramp curve (leave-one-pair-out) | 0.5066 | 0.3891 | 6 | 72 |
| 2 | zero | 1.0000 | 1.0000 | 6 | 72 |
The ramp curve beats "same as predecessor" and "zero", but variance is high; treat launch forecasts as rough (P10/P90 = 0.5x/1.8x).

**Lost-account rule** (flag when >=8 consecutive zero months after >12 non-zero months): 178,228 series-months tested; flagged 15; precision 1.00 (15 true / 0 false). Only 4 historical series were ever flagged, so the evidence is thin. Recall is low at onset by design (the rule waits for 8 zero months).

**Customer switches** (n = 23): units 6 months after vs before: median ratio 1.16, range 0.53 to 2.51. Switches are not demand-neutral, so a customer change is treated as a real event, not an error.

**Price rises (early buying)** - Nov-Dec units over Sep-Oct units, by rise:
| rise_effective | announced_pct | novdec_over_sepoct | janfeb_over_sepoct |
|---|---|---|---|
| Jan 2020 | 2.0000 | 0.8870 | 0.8310 |
| Jan 2021 | 2.5000 | 1.0730 | 1.1330 |
| Jan 2022 | 5.0000 | 0.8450 | 0.8740 |
| Jan 2023 | 9.0000 | 1.0030 | 0.8220 |
| Jan 2024 | 4.5000 | 0.9190 | 0.9090 |
| Jan 2025 | 3.7000 | 0.9080 | 0.8910 |
| Jan 2026 | 3.7000 | 0.9080 | 0.8820 |
Only the 9% rise shows pull-forward; the 3.7-5% rises do not. The forecast-window rises (4.5%, 4.0%) are in the second group, so no early-buy effect is modelled.

**Orion shutdown factor sensitivity** (analogue: Nexon strike, measured 0.145, n = 1):
| shutdown_factor | orion_na_units_jul_aug_2027 | total_19m_units | change_vs_current_pct |
|---|---|---|---|
| 0.1000 | 579.0000 | 2714977.0000 | -0.0110 |
| 0.1500 | 868.0000 | 2715266.0000 | 0.0000 |
| 0.3000 | 1736.0000 | 2716134.0000 | 0.0320 |
| 0.5000 | 2893.0000 | 2717291.0000 | 0.0750 |
| 1.0000 | 5787.0000 | 2720185.0000 | 0.1810 |
The assumption moves the 19-month total by less than 0.1% across 0.10-0.50; it matters mainly for the Orion NA series.

**Intervals** (conformal widening fitted on other origins; scored on each left-out origin and the held-out origin; target 78-84%):
| scheme | coverage_all | coverage_heldout | pinball_P10 | pinball_P90 | pinball_P50 |
|---|---|---|---|---|---|
| raw quantile models | 0.7756 | 0.8042 | 0.0542 | 0.0783 | 0.1407 |
| conformal per horizon bucket (current) | 0.8206 | 0.8249 | 0.0534 | 0.0783 | 0.1407 |
| conformal per bucket x family | 0.8208 | 0.8254 | 0.0532 | 0.0784 | 0.1407 |
Coverage by horizon ranges 0.807-0.839; by family 0.792-0.836. Per-family calibration did not help, so the per-horizon calibration is kept.

**Hierarchy** (bottom-up vs proportional top-down vs MinT-OLS / MinT-structural-WLS; aggregate base forecasts from independent ETS models):
| method | WAPE_leaf_selection | WAPE_family_selection | WAPE_total_selection | WAPE_family_heldout | WAPE_total_heldout |
|---|---|---|---|---|---|
| MinT-ols | 0.3063 | 0.0956 | 0.0776 | 0.0587 | 0.0371 |
| MinT-wls_struct | 0.2967 | 0.0844 | 0.0712 | 0.0519 | 0.0452 |
| bottom-up (current) | 0.2847 | 0.0673 | 0.0523 | 0.0744 | 0.0734 |
| proportional top-down (family x region) | 0.2987 | 0.0945 | 0.0845 | 0.0711 | 0.0700 |
| proportional top-down (family) | 0.3015 | 0.1094 | 0.0900 | 0.0715 | 0.0507 |
| proportional top-down (total) | 0.2924 | 0.0882 | 0.0761 | 0.0491 | 0.0432 |
Bottom-up is best at every level on the three selection origins. The held-out origin (months 1-6 only) favours the ETS-based variants at family and total level; with one short origin that is not enough to override the three long-horizon origins, so bottom-up is kept. Sums are exact after rounding.

## D. Cleaning audit
Independent re-derivation from the raw files with counts and sample rows: `docs/cleaning_audit.txt` (date formats and the 2062 dates, region/channel/customer canonical values, EUR/x10/x100 price errors, units vs revenue, the India 2021 shipped mismatch, duplicates and repeated Record_IDs, missing rows kept as missing, macro fixes, SKU format, test keys, before/after profile of every file).

## Ship decision
The submitted forecast is unchanged from the validated version, because no candidate satisfied the keep rule on both the selection origins and the held-out origin.

## What I did not verify / not completed
* No true test scores are available; backtest truth for stockout months is an estimate.
* Launch ramps rest on 6 pairs; the shutdown factor on one analogue; lost-account evidence on 4 historical series.
* Not run (stopped early): ablation table (macro, unstable macro, cycle features, profiles), demand-correction variants scored on shipped units in non-stockout months, additional Optuna trials (current tuning: 19, 20 and 6 trials), ensemble weights fitted on 3 origins and tested on the held-out origin, Playwright browser screenshots, and sample-data mode.
* The dashboard was tested with Streamlit AppTest (all tabs, all filters, edge cases) but not in a real browser, and has not been deployed.
