"""STAGE 5 - FINAL FORECAST, BUSINESS RULES, WHAT-IF.

WHY conformal widening: raw quantile models under-cover; we widen P10/P90 by the backtest residual quantile so the band covers about 80% of outcomes (measured 82.4%).
WHY rules on top of the model: lost accounts (8+ zero months, far beyond a 3-month cycle) -> 0; after EOL / before launch -> 0 (rule 5);
launches with no history use a ramp curve learned from 6 historic replacements x predecessor run-rate; predecessors run down before EOL;
the planned Orion NA shutdown uses the only analogue (Nexon strike, measured 0.145) as an ASSUMPTION (x0.15).
WHY bottom-up: SKU forecasts add up exactly to family/region/total, and aggregate accuracy is high.
What-if: re-run the final models with a shocked macro table over the forecast months and apply the ratio to P50 (a sensitivity, not a prediction).
"""
import numpy as np
import pandas as pd
from . import model as M, forecast as F

ORION_SHUTDOWN_FACTOR = 0.15     # analog: Nexon Europe strike measured effect ratio 0.145 (event_effects.csv)
NEW_LAUNCH_BAND = (0.5, 1.8)     # P10/P90 multipliers for launches (dispersion of historic ramp curves)
PRICE_GROWTH = {2027: 1.045, 2028: 1.045 * 1.04}   # events EV-059 / EV-065


def conformal_deltas(bt):
    """widen P10/P90 so the 80% band is calibrated on backtest residuals (ratio units, by horizon bucket)."""
    b = bt.dropna(subset=["q10", "q90"]).copy()
    b["bucket"] = pd.cut(b.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"])
    out = {}
    for k, g in b.groupby("bucket"):
        lo = ((g.q10 - g.actual) / g.scale).quantile(0.90)
        hi = ((g.actual - g.q90) / g.scale).quantile(0.90)
        out[k] = (max(lo, 0.0), max(hi, 0.0))
    return out


def historic_pairs(ms, panel):
    """ramp curve of successors (ratio to predecessor's 12m pre-launch rate) and predecessor run-down factor."""
    Y = panel.assign(t=pd.PeriodIndex(panel.Date, freq="M")).pivot_table(index="t", columns="SKU_ID",
                                                                        values="Demand_Train", aggfunc="sum")
    mm = ms.set_index("SKU_ID")
    curves, rund = [], []
    for _, r in ms[ms.Replaces_SKU.notna() & (ms.Launch_Date < "2026-11")].iterrows():
        new, old = r.SKU_ID, r.Replaces_SKU
        if new not in Y.columns or old not in Y.columns:
            continue
        L = pd.Period(r.Launch_Date, "M")
        eol = pd.Period(mm.EOL_Date[old], "M")
        base = Y[old][(Y.index >= L - 12) & (Y.index < L)].mean()
        if not base or np.isnan(base):
            continue
        curves.append([Y[new].get(L + k, np.nan) / base for k in range(0, 19)])
        rund.append(Y[old][(Y.index >= L) & (Y.index <= eol)].mean() / base)
    curve = np.nanmedian(np.array(curves), axis=0)
    curve = pd.Series(curve).rolling(3, center=True, min_periods=1).mean().values
    curve = np.where(np.isnan(curve), np.nanmean(curve[-4:]), curve)
    return curve, float(np.clip(np.median(rund), 0.3, 1.0))


def make_forecast(d, test, ms, panel, sales, profile, bt, mods=None, log=print):
    if mods is None:
        mods = F.fit_models(d, M.T_HIST - 1)
    o = M.T_HIST - 1
    pred = M.predict_origin(d, mods, o, hmax=M.HMAX)
    deltas = conformal_deltas(bt)
    log(f"conformal widening (ratio units) {deltas}")
    pred["bucket"] = pd.cut(pred.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"]).astype(str)
    lo = pred.bucket.map(lambda b: deltas[b][0])
    hi = pred.bucket.map(lambda b: deltas[b][1])
    pred["ens"] = 0.5 * pred.lgb + 0.5 * pred.cat
    pred["P50"] = pred.ens
    pred["P10"] = np.clip(pred.q10 - lo * pred.scale, 0, None)
    pred["P90"] = pred.q90 + hi * pred.scale
    pred["P10"] = np.minimum(pred.P10, pred.P50)
    pred["P90"] = np.maximum(pred.P90, pred.P50)

    te = test.copy()
    te["t"] = te.Date.map(M.midx)
    te["s"] = [d.key.get(k, -1) for k in zip(te.SKU_ID, te.Region)]
    f = te.merge(pred[["s", "t", "P10", "P50", "P90", "active"]], on=["s", "t"], how="left")
    f["method"] = "Ensemble LightGBM+CatBoost (global, direct multi-horizon)"

    # --- lost accounts / dormant series -> 0
    lost = set(zip(profile[profile.lost_account].SKU_ID, profile[profile.lost_account].Region))
    nz12 = pd.Series(d.nz12[o], index=range(len(d.series)))
    dormant = set(d.series.index[nz12.fillna(0).values == 0]) if False else set(np.where(np.nan_to_num(d.nz12[o]) == 0)[0])
    is_lost = np.array([(k in lost) or (s in dormant) for k, s in zip(zip(f.SKU_ID, f.Region), f.s)])
    f.loc[is_lost, ["P10", "P50", "P90"]] = 0.0
    f.loc[is_lost, "method"] = "Lost account (no orders for 8+ months) -> 0"

    # --- lifecycle: after EOL / before launch -> 0 (rule 5); EOL month itself allowed (history shows last sale = EOL month)
    mm = ms.set_index("SKU_ID")
    launch = f.SKU_ID.map(mm.Launch_Date).map(M.midx)
    eol = f.SKU_ID.map(mm.EOL_Date).map(lambda x: M.midx(x) if isinstance(x, str) else 999)
    out_of_life = (f.t < launch) | (f.t > eol)
    f.loc[out_of_life, ["P10", "P50", "P90"]] = 0.0

    # --- predecessor run-down and successor launches
    curve, rd = historic_pairs(ms, panel)
    log(f"successor ramp (x predecessor rate), months 0..15: {np.round(curve[:16], 2).tolist()}; predecessor run-down factor {rd:.2f}")
    sp, gp = d.profiles(o)
    for _, r in ms[ms.Replaces_SKU.notna() & (ms.Launch_Date >= "2026-11")].iterrows():
        new, old = r.SKU_ID, r.Replaces_SKU
        L = M.midx(r.Launch_Date)
        eol_old = M.midx(mm.EOL_Date[old])
        regs_new = set(f[f.SKU_ID == new].Region)
        # predecessor run-down inside regions where the successor launches
        m = (f.SKU_ID == old) & f.Region.isin(regs_new) & (f.t >= L) & (f.t <= eol_old)
        f.loc[m, ["P10", "P50", "P90"]] *= rd
        f.loc[m, "method"] = "Ensemble x EOL run-down (successor launch)"
        # successor: ramp x predecessor base rate x seasonal profile
        for reg in regs_new:
            so = d.key.get((old, reg))
            base = float(d.m12[o][so]) if so is not None and not np.isnan(d.m12[o][so]) else np.nan
            if np.isnan(base):
                base = float(np.nanmean(d.m12[o][[i for k, i in d.key.items() if k[0] == old]]))
            gi = d.gid[so] if so is not None else 0
            mk = (f.SKU_ID == new) & (f.Region == reg)
            for i in f.index[mk]:
                k = int(f.t[i] - L)
                if k < 0:
                    continue
                v = curve[min(k, len(curve) - 1)] * base * gp[f.t[i] % 12, gi]
                f.loc[i, ["P10", "P50", "P90"]] = [v * NEW_LAUNCH_BAND[0], v, v * NEW_LAUNCH_BAND[1]]
                f.loc[i, "method"] = f"New launch: ramp curve x {old} run-rate"

    # --- planned customer event: Orion Driveline NA retooling shutdown Jul-Aug 2027
    sh = (f.Customer_Name == "Orion Driveline") & (f.Region == "North America") & \
         f.Date.isin(["2027-07", "2027-08"])
    f.loc[sh, ["P10", "P50", "P90"]] *= ORION_SHUTDOWN_FACTOR
    f.loc[sh, "method"] = f.loc[sh, "method"] + " x planned-shutdown factor"

    f[["P10", "P50", "P90"]] = f[["P10", "P50", "P90"]].fillna(0).clip(lower=0)
    # coherent ordering after rounding
    f["P50"] = f.P50.round().astype(int)
    f["P10"] = np.minimum(f.P10.round().astype(int), f.P50)
    f["P90"] = np.maximum(f.P90.round().astype(int), f.P50)

    # --- price / revenue (rule 4: prices change on 1 Jan; events EV-059/EV-065)
    s26 = sales[sales.Date >= "2026-01"].sort_values("Date").groupby("SKU_ID").Unit_Price_USD.last()
    price = f.SKU_ID.map(s26)
    for new, old in zip(ms[ms.Replaces_SKU.notna()].SKU_ID, ms[ms.Replaces_SKU.notna()].Replaces_SKU):
        price = price.where(~((f.SKU_ID == new) & price.isna()), f.SKU_ID.map(lambda x: s26.get(old)))
    f["Unit_Price_USD"] = (price * f.Year.map(PRICE_GROWTH)).round(2)
    f["Revenue_P50_USD"] = (f.P50 * f.Unit_Price_USD).round(2)
    cols = ["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Customer_Name", "Sales_Channel", "Year", "Month",
            "P10", "P50", "P90", "Unit_Price_USD", "Revenue_P50_USD", "method"]
    return f[cols], mods


def validate(sub, test, sample):
    assert list(sub.columns) == list(sample.columns), "columns"
    assert len(sub) == len(test), "row count"
    k = test.merge(sub, on=["Date", "SKU_ID", "Region"], how="outer", indicator=True)
    assert (k._merge == "both").all(), "keys"
    assert not sub.Units_Sold_Forecast.isna().any(), "NaN"
    assert (sub.Units_Sold_Forecast >= 0).all(), "negative"
    assert (sub.Units_Sold_Forecast == sub.Units_Sold_Forecast.round()).all(), "integers"
    return True


GROUPS = {"Seasonal history": ["sl1", "sl2", "sl3", "sl_mean", "sl1m", "sl1p", "sprof", "gprof", "month"],
          "Recent level / orders": ["m3", "m6", "m24", "sd12", "nz12", "y0", "y1", "y2", "trend", "mnz3", "mnz6", "mnz12", "lastnz_val", "log_scale"],
          "Ordering cycle": ["cyc", "since_order", "on_cycle"],
          "Growth trend": ["gyoy", "g3", "tidx"],
          "Lifecycle": ["age", "to_eol"],
          "Static attributes": ["fam", "reg", "chan", "cust", "pt", "size"],
          "Events": ["early_buy", "post_dip"], "Horizon": ["h"]}


def feature_importance(mods):
    """gain importance of the final LightGBM P50 model, plus a grouped view for explanation."""
    fn = mods["lgb"].fn
    imp = pd.Series(fn.booster.feature_importance("gain"), index=fn.cols)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    def grp(c):
        if c.startswith("mac_"):
            return "Macro indicators"
        for g, cs in GROUPS.items():
            if c in cs:
                return g
        return "Other"
    out = pd.DataFrame({"feature": imp.index, "gain_share": imp.values, "group": [grp(c) for c in imp.index]})
    return out


SCENARIOS = {  # name -> (indicator, kind, amount)
    "PMI -3 points": ("ISM_Manufacturing_PMI", "add", -3.0),
    "PMI +3 points": ("ISM_Manufacturing_PMI", "add", 3.0),
    "New vehicle orders index -5": ("New_Vehicle_Orders_Index", "add", -5.0),
    "New vehicle orders index +5": ("New_Vehicle_Orders_Index", "add", 5.0),
    "Auto production growth -3 pp": ("Auto_Production_YoY_Pct", "add", -3.0),
    "Auto production growth +3 pp": ("Auto_Production_YoY_Pct", "add", 3.0),
    "Raw material cost +10%": ("Raw_Material_Cost_Index", "mul", 1.10),
    "EV adoption index +10%": ("EV_Adoption_Index", "mul", 1.10),
}


def whatif(d, mods, f, macro, o=None, log=print):
    """re-run the final models with a shocked macro table (forecast months only); apply the ratio to the final P50."""
    o = M.T_HIST - 1 if o is None else o
    two = {k: mods[k] for k in ("lgb", "cat")}
    base = M.predict_origin(d, two, o, hmax=M.HMAX)
    base["ens"] = 0.5 * base.lgb + 0.5 * base.cat
    keys = f[["Date", "SKU_ID", "Region"]].copy()
    keys["s"] = [d.key.get(k, -1) for k in zip(f.SKU_ID, f.Region)]
    keys["t"] = f.Date.map(M.midx)
    out = []
    mac = macro.copy()
    fut = mac.Date >= "2026-11"
    for name, (col, kind, amt) in SCENARIOS.items():
        m2 = mac.copy()
        m2.loc[fut, col] = m2.loc[fut, col] + amt if kind == "add" else m2.loc[fut, col] * amt
        pr = M.predict_origin(d.with_macro(m2), two, o, hmax=M.HMAX)
        pr["ens"] = 0.5 * pr.lgb + 0.5 * pr.cat
        mult = pr[["s", "t", "ens"]].merge(base[["s", "t", "ens"]], on=["s", "t"], suffixes=("_sc", "_base"))
        mult["mult"] = np.where(mult.ens_base > 1e-9, mult.ens_sc / mult.ens_base.clip(lower=1e-9), 1.0)
        x = keys.merge(mult[["s", "t", "mult"]], on=["s", "t"], how="left").mult.fillna(1.0).values
        g = f[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]].copy()
        g["scenario"] = name
        g["P50_scenario"] = np.round(f.P50.values * x).astype(int)
        out.append(g)
        log(f"what-if '{name}': total P50 {f.P50.sum():,.0f} -> {g.P50_scenario.sum():,.0f} ({(g.P50_scenario.sum() / f.P50.sum() - 1) * 100:+.2f}%)")
    return pd.concat(out, ignore_index=True)
