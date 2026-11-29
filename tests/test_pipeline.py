"""Run with: pytest -q   (after python run_pipeline.py)"""
import json
import os
import pandas as pd
import pytest

C = "data/clean/"


def test_clean_sales_one_row_per_key_and_canonical_labels():
    s = pd.read_parquet(C + "clean_sales.parquet")
    assert not s.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert s.Region.nunique() == 6 and s.Sales_Channel.nunique() == 4 and s.Customer_Name.nunique() == 12
    assert (s.Units_Sold.dropna() >= 0).all()
    assert s.Date.min() == "2019-01" and s.Date.max() == "2026-10"


def test_revenue_reconciles():
    s = pd.read_parquet(C + "clean_sales.parquet").dropna(subset=["Units_Sold", "Unit_Price_USD"])
    assert ((s.Units_Sold * s.Unit_Price_USD - s.Revenue_USD).abs() < 0.02).all()


def test_prices_same_across_regions():
    s = pd.read_parquet(C + "clean_sales.parquet").dropna(subset=["Unit_Price_USD"])
    assert (s.groupby(["SKU_ID", "Date"]).Unit_Price_USD.nunique() == 1).all()


def test_quality_report_machine_readable():
    r = json.load(open(C + "data_quality_report.json"))
    assert {"before", "after", "issues"} <= set(r) and len(r["issues"]) > 20


def test_submission_format_without_raw_data():
    sub = pd.read_csv("submission.csv")
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"] and len(sub) == 58219
    assert not sub.Units_Sold_Forecast.isna().any() and (sub.Units_Sold_Forecast >= 0).all() and (sub.Units_Sold_Forecast % 1 == 0).all()
    assert not sub.duplicated(["Date", "SKU_ID", "Region"]).any() and sub.Date.min() == "2026-11" and sub.Date.max() == "2028-05"


@pytest.mark.skipif(not os.path.exists("data/raw/test.csv"), reason="needs the competition CSVs in data/raw/")
def test_submission_valid():
    sub = pd.read_csv("submission.csv")
    test = pd.read_csv("data/raw/test.csv")
    assert len(sub) == len(test) and not sub.Units_Sold_Forecast.isna().any() and (sub.Units_Sold_Forecast >= 0).all()
    assert len(test.merge(sub, on=["Date", "SKU_ID", "Region"])) == len(test)


def test_no_sales_after_eol_in_forecast():
    f = pd.read_parquet(C + "forecast.parquet")
    ms = pd.read_csv(C + "sku_master_clean.csv").set_index("SKU_ID")
    x = f.assign(eol=f.SKU_ID.map(ms.EOL_Date)).dropna(subset=["eol"])
    assert (x[x.Date > x.eol].P50 == 0).all()
    assert (f.P10 <= f.P50).all() and (f.P50 <= f.P90).all()


def test_hierarchy_adds_up():
    f = pd.read_parquet(C + "forecast.parquet")
    assert f.groupby("Product_Family").P50.sum().sum() == f.P50.sum()
    assert f.groupby("Region").P50.sum().sum() == f.P50.sum()


def test_whatif_and_interpretability_outputs():
    w = pd.read_parquet(C + "forecast_whatif.parquet")
    assert w.scenario.nunique() == 8 and (w.P50_scenario >= 0).all()
    assert abs(pd.read_csv(C + "feature_importance.csv").gain_share.sum() - 1) < 1e-6
    hi = pd.read_csv(C + "backtest_hierarchy.csv")
    ens = hi[hi.model == "ens"].set_index("level").wape
    assert ens["Total"] < ens["Family"] < ens["SKU x Region (leaf)"]


def test_profiles_and_structural_outputs():
    r = json.load(open(C + "data_quality_report.json"))
    assert len(r["file_profiles"]) == 7 and all(p["duplicate_keys_after"] == 0 for p in r["file_profiles"])
    sb = pd.read_csv(C + "structural_breaks.csv")
    assert {"Pandemic demand drop", "Semiconductor shortage (supply break)", "New region opening",
            "Customer capacity step", "Early buying before price rise"} <= set(sb.break_type)
    ev = pd.read_csv(C + "ev_shift.csv")
    assert ev[ev.year == 2026].set_index("powertrain").share_pct["EV"] > ev[ev.year == 2019].set_index("powertrain").share_pct["EV"]
