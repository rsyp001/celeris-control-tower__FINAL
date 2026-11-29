"""ONE COMMAND:  python run_pipeline.py [--rebuild-backtest]

raw CSVs -> clean -> anomalies/unconstrained demand -> macro lags -> history mart -> rolling-origin backtest -> final forecast + P10/P50/P90
-> feature importance, hierarchy accuracy, what-if -> submission.csv (validated).
WHY one command: reproducibility. Running it twice gives an identical submission (verified)."""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from src import clean, anomalies, macro_lags, marts, structural, model as M, forecast as F, final as FN

OUT = Path("data/clean")


def step(name, t0):
    print(f"[{time.time() - t0:6.1f}s] {name}", flush=True)


def main(rebuild_backtest=False):
    t0 = time.time()
    before = clean.raw_profile()
    res = clean.run()
    rep = clean.write_outputs(res, before)
    step(f"1/6 cleaning: {rep['total_issue_rows']:,} corrected rows over {len(rep['issues'])} issue types", t0)

    a = anomalies.run(res)
    anomalies.write(a)
    step(f"2/6 anomalies: {len(a['register']):,} register rows", t0)

    panel = a["panel"].copy()
    panel["Date"] = panel.P.astype(str)
    heat, stab = macro_lags.run(panel, res["macro"])
    heat.to_csv(OUT / "macro_lag_heatmap.csv", index=False)
    stab.to_csv(OUT / "macro_lag_stability.csv", index=False)
    marts.build_history(panel, res["sales"]).to_parquet(OUT / "history.parquet", index=False)
    structural.run(panel.drop(columns=["P"]), res["master"], res["macro"].assign(Date=res["macro"].Date.astype(str)))
    step("3/6 features: macro lead/lag, structural breaks, EV shift, history mart", t0)

    profile = pd.read_csv(OUT / "series_profile.csv")
    ms = pd.read_csv(OUT / "sku_master_clean.csv")
    mc = pd.read_csv(OUT / "macro_clean.csv")
    test = pd.read_csv("data/raw/test.csv")
    d = M.Data(panel.drop(columns=["P"]), ms, mc, test, profile)

    bt = F.run_backtest(d, rebuild=rebuild_backtest, log=lambda m: print("   " + m, flush=True))
    bt.to_parquet(OUT / "backtest_predictions.parquet", index=False)
    step("4/6 backtest: rolling origins 2024-10, 2025-04, 2025-10 (cached per origin in data/exp)", t0)
    mt = F.metrics(bt)
    mt.to_csv(OUT / "backtest_metrics.csv", index=False)
    ov = mt[mt.dimension == "overall"].set_index("model").wape.round(3).to_dict()
    print("   overall WAPE:", ov)

    sales = pd.read_parquet(OUT / "clean_sales.parquet")
    f, mods = FN.make_forecast(d, test, ms, panel.drop(columns=["P"]), sales, profile, bt)
    f.to_parquet(OUT / "forecast.parquet", index=False)
    step("5/6 final forecast with P10/P50/P90", t0)

    FN.feature_importance(mods).to_csv(OUT / "feature_importance.csv", index=False)
    F.hierarchy_metrics(bt).to_csv(OUT / "backtest_hierarchy.csv", index=False)
    wi = FN.whatif(d, mods, f, mc)
    for c in ("Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "scenario"):
        wi[c] = wi[c].astype("category")
    wi.to_parquet(OUT / "forecast_whatif.parquet", index=False)
    step("5b/6 feature importance, hierarchy accuracy, what-if scenarios", t0)

    sub = f.rename(columns={"P50": "Units_Sold_Forecast"})[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    FN.validate(sub, test, pd.read_csv("data/raw/sample_submission.csv"))
    sub.to_csv("submission.csv", index=False)
    step(f"6/6 submission.csv written and validated ({len(sub):,} rows)", t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-backtest", action="store_true")
    main(ap.parse_args().rebuild_backtest)
