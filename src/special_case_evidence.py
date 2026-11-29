"""Evidence for the special rules (launch ramp, lost accounts, switches, price rises, shutdown factor, intervals). Run: python -m src.special_case_evidence"""
import json, re, warnings
import numpy as np
import pandas as pd
from . import eval_harness as H, model as M
warnings.filterwarnings("ignore")
OUT = "data/clean/validation/"
P = pd.read_parquet("data/clean/panel.parquet")
MS = pd.read_csv("data/clean/sku_master_clean.csv")


def launches_lopo():
    Y = P.assign(t=P.Date.map(M.midx)).pivot_table(index="t", columns="SKU_ID", values="Demand_Train", aggfunc="sum")
    pairs = MS[MS.Replaces_SKU.notna() & (MS.Launch_Date < "2026-11")][["SKU_ID", "Replaces_SKU", "Launch_Date"]]
    curves, meta = {}, {}
    for _, r in pairs.iterrows():
        new, old, L = r.SKU_ID, r.Replaces_SKU, M.midx(r.Launch_Date)
        if new not in Y.columns or old not in Y.columns:
            continue
        base = Y[old].reindex(range(L - 12, L)).mean()
        ratio = np.array([Y[new].get(L + k, np.nan) / base for k in range(16)])
        curves[new], meta[new] = ratio, (old, base, L)
    rows = []
    for new, ratio in curves.items():
        others = np.array([c for k, c in curves.items() if k != new])
        med = np.nanmedian(others, axis=0)
        med = pd.Series(med).rolling(3, center=True, min_periods=1).mean().values
        ok = ~np.isnan(ratio)
        K = [k for k in range(12) if ok[k]]                     # first 12 months where actuals exist
        a = ratio[K]
        for name, f in (("ramp curve (leave-one-pair-out)", med[K]), ("flat = predecessor rate", np.ones(len(K))),
                        ("zero", np.zeros(len(K)))):
            rows.append(dict(successor=new, predecessor=meta[new][0], months_scored=len(K), method=name,
                             wape=float(np.abs(a - f).sum() / a.sum()), bias=float((f.sum() - a.sum()) / a.sum())))
    df = pd.DataFrame(rows); df.to_csv(OUT + "launch_lopo.csv", index=False)
    s = df.groupby("method").agg(mean_wape=("wape", "mean"), median_wape=("wape", "median"), n_pairs=("successor", "nunique"), months=("months_scored", "sum"))
    s.to_csv(OUT + "launch_lopo_summary.csv"); return df, s


def lost_accounts():
    W = P.assign(t=P.Date.map(M.midx)).pivot_table(index="t", columns=["SKU_ID", "Region"], values="Demand_Train", aggfunc="sum")
    Wv = W.reindex(range(94)).values
    T, S = Wv.shape
    pos = np.nan_to_num(Wv, nan=0) > 0
    rows = []
    flagged_first = {}
    for t in range(24, 88):
        for s in range(S):
            if np.isnan(Wv[t, s]) or np.isnan(Wv[t + 1:t + 7, s]).any():
                continue
            hist = pos[:t + 1, s]; tz = 0
            for v in hist[::-1]:
                if v: break
                tz += 1
            active_before = pos[max(0, t - 23):t - tz + 1, s].sum() if tz < 24 else 0
            flag = (tz >= 8) and pos[:t - tz + 1, s].sum() > 12
            future_zero = (Wv[t + 1:t + 7, s] == 0).all()
            truth = future_zero and pos[max(0, t - 23):t + 1, s].sum() >= 3 or (future_zero and tz >= 3 and pos[:t - tz + 1, s].sum() > 12)
            rows.append((t, s, flag, bool(future_zero), bool(truth)))
            if flag and s not in flagged_first:
                flagged_first[s] = t
    d = pd.DataFrame(rows, columns=["t", "s", "flag", "future_zero", "truth"])
    tp = (d.flag & d.future_zero).sum(); fp = (d.flag & ~d.future_zero).sum(); fn = (~d.flag & d.truth).sum()
    first = {s: t for s, t in flagged_first.items()}
    ser_flag = len(first); ser_ok = sum(1 for s, t in first.items() if (Wv[t + 1:t + 7, s] == 0).all() if t + 7 <= 93)
    ser_eval = sum(1 for s, t in first.items() if t + 7 <= 93)
    res = dict(rule="flag when >=8 consecutive zero months after >12 non-zero months", series_months_evaluated=len(d), flagged=int(d.flag.sum()),
               true_positive=int(tp), false_positive=int(fp), precision=float(tp / max(tp + fp, 1)),
               false_negative_vs_truth=int(fn), recall_vs_truth=float(tp / max(tp + fn, 1)),
               series_ever_flagged=ser_flag, series_flagged_with_6m_future=ser_eval, series_stayed_zero_6m=ser_ok)
    json.dump(res, open(OUT + "lost_account_rule.json", "w"), indent=2); return res


def switches():
    sw = pd.read_csv("data/clean/customer_switches.csv")
    pv = P.pivot_table(index="Date", columns=["SKU_ID", "Region"], values="Demand_Train", aggfunc="sum")
    rows = []
    for _, r in sw.iterrows():
        s = pv[(r.SKU_ID, r.Region)].dropna(); i = list(s.index).index(r.Date) if r.Date in s.index else None
        if i is None or i < 6 or i + 6 > len(s): continue
        b, a = s.iloc[i - 6:i].sum(), s.iloc[i:i + 6].sum()
        rows.append(dict(SKU_ID=r.SKU_ID, Region=r.Region, switch_month=r.Date, from_customer=r.from_customer, to_customer=r.to_customer,
                         units_6m_before=round(b), units_6m_after=round(a), ratio_after_before=round(a / b, 2) if b else np.nan))
    d = pd.DataFrame(rows); d.to_csv(OUT + "customer_switch_transfer.csv", index=False); return d


def events():
    ev = pd.read_csv("data/clean/events_clean.csv"); ee = pd.read_csv("data/clean/event_effects.csv")
    pc = ev[ev.Event_Type == "Price Change"][["Event_ID", "Start", "Description"]].copy()
    pc["pct"] = pc.Description.str.extract(r"(\d+(?:\.\d+)?)\s*%")[0].astype(float)
    tot = P.groupby("Date").Demand_Unconstrained.sum()
    rows = []
    for y in range(2019, 2026):
        nd, so, jf = tot[[f"{y}-11", f"{y}-12"]].sum(), tot[[f"{y}-09", f"{y}-10"]].sum(), tot[[f"{y + 1}-01", f"{y + 1}-02"]].sum()
        rise = pc[pc.Start.str.startswith(f"{y + 1}-01")].pct
        rows.append(dict(rise_effective=f"Jan {y + 1}", announced_pct=float(rise.iloc[0]) if len(rise) else np.nan,
                         novdec_over_sepoct=round(nd / so, 3), janfeb_over_sepoct=round(jf / so, 3)))
    price = pd.DataFrame(rows); price.to_csv(OUT + "price_rise_evidence.csv", index=False)
    cust = ee[ee.Scope.str.startswith("Customer")][["Event_ID", "Event_Type", "Scope", "Start", "End", "n_rows", "effect_ratio", "Description"]]
    cust.to_csv(OUT + "customer_event_evidence.csv", index=False)
    hol = ee[ee.Event_Type == "Holiday"][["Event_ID", "Scope", "Start", "End", "effect_ratio", "Description"]]
    hol.to_csv(OUT + "holiday_evidence.csv", index=False)
    f = pd.read_parquet("data/clean/forecast.parquet")
    sh = f[f.method.str.contains("planned-shutdown")]
    base = sh.P50.sum() / 0.15; tot_u = f.P50.sum(); rest = tot_u - sh.P50.sum()
    sens = pd.DataFrame([dict(shutdown_factor=x, orion_na_units_jul_aug_2027=round(base * x), total_19m_units=round(rest + base * x),
                              change_vs_current_pct=round((rest + base * x) / tot_u * 100 - 100, 3)) for x in (0.10, 0.15, 0.30, 0.50, 1.0)])
    sens.to_csv(OUT + "shutdown_sensitivity.csv", index=False)
    return price, pc, cust, sens


def intervals():
    D = pd.read_parquet("data/exp/frame4.parquet").dropna(subset=["q10", "q90"]).merge(
        pd.DataFrame({"s": range(0)}), on="s", how="left") if False else pd.read_parquet("data/exp/frame4.parquet").dropna(subset=["q10", "q90"])
    fam = pd.read_parquet("data/clean/panel.parquet", columns=["SKU_ID", "Region", "Product_Family"]).drop_duplicates()
    from . import experiments as E
    d = E.load_data(); meta = pd.DataFrame({"s": range(len(d.series)), "Family": d.fam_name}); D = D.merge(meta, on="s")
    D["bucket"] = pd.cut(D.h, [0, 6, 12, 19], labels=["1-6", "7-12", "13-19"]).astype(str)

    def deltas(tr, by):
        out = {}
        for k, g in tr.groupby(by):
            out[k] = (max(((g.q10 - g.actual) / g.scale).quantile(0.90), 0), max(((g.actual - g.q90) / g.scale).quantile(0.90), 0))
        return out

    def apply(te, dl, by):
        key = te[by] if isinstance(by, str) else te[by].apply(tuple, axis=1)
        lo = key.map(lambda k: dl.get(k, (0, 0))[0]); hi = key.map(lambda k: dl.get(k, (0, 0))[1])
        return np.clip(te.q10 - lo * te.scale, 0, None), te.q90 + hi * te.scale

    def pin(a, q, alpha): return float(np.maximum(alpha * (a - q), (alpha - 1) * (a - q)).sum() / a.sum())
    sel, held = D[D.origin.isin(H.SELECTION)].copy(), D[D.origin.isin(H.HELDOUT)].copy()
    D["fb"] = D.bucket + "|" + D.Family; sel["fb"] = sel.bucket + "|" + sel.Family; held["fb"] = held.bucket + "|" + held.Family
    rows = []
    for scheme, by in (("raw quantile models", None), ("conformal per horizon bucket (current)", "bucket"), ("conformal per bucket x family", "fb")):
        # leave-one-origin-out on the selection origins + the held-out origin
        parts = []
        for o in list(H.SELECTION) + list(H.HELDOUT):
            te = D[D.origin == o]; tr = D[D.origin.isin(H.SELECTION) & (D.origin != o)]
            if by is None: lo, hi = te.q10, te.q90
            else: lo, hi = apply(te, deltas(tr, by), by)
            parts.append(te.assign(P10=lo, P90=hi))
        R = pd.concat(parts)
        cov = ((R.actual >= R.P10) & (R.actual <= R.P90)).mean()
        rows.append(dict(scheme=scheme, coverage_all=round(cov, 4), coverage_heldout=round(((R[R.origin == "2026-04"].actual >= R[R.origin == "2026-04"].P10) & (R[R.origin == "2026-04"].actual <= R[R.origin == "2026-04"].P90)).mean(), 4),
                         pinball_P10=round(pin(R.actual, R.P10, .1), 4), pinball_P90=round(pin(R.actual, R.P90, .9), 4), pinball_P50=round(pin(R.actual, R.ens, .5), 4)))
        if scheme.startswith("conformal per horizon"):
            R["cov"] = (R.actual >= R.P10) & (R.actual <= R.P90)
            R.groupby("h")["cov"].mean().round(3).to_csv(OUT + "coverage_by_horizon.csv")
            R.groupby("Family")["cov"].mean().round(3).to_csv(OUT + "coverage_by_family.csv")
    t = pd.DataFrame(rows); t.to_csv(OUT + "interval_calibration.csv", index=False); return t


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
    d, s = launches_lopo(); print("== LAUNCH RAMP, leave-one-pair-out (n pairs =", d.successor.nunique(), ")"); print(s.round(3)); print(d[d.method.str.startswith("ramp")][["successor", "predecessor", "months_scored", "wape", "bias"]].round(3).to_string(index=False))
    print("\n== LOST ACCOUNT RULE"); print(json.dumps(lost_accounts(), indent=1))
    print("\n== CUSTOMER SWITCHES (demand transfer)"); sw = switches(); print(sw.ratio_after_before.describe().round(2).to_dict()); print(sw.head(6).to_string(index=False))
    price, pc, cust, sens = events(); print("\n== PRICE-RISE EVIDENCE"); print(pc[["Event_ID", "Start", "pct"]].to_string(index=False)); print(price.to_string(index=False))
    print("\n== CUSTOMER-SCOPED EVENTS"); print(cust[["Event_ID", "Scope", "Start", "End", "n_rows", "effect_ratio"]].to_string(index=False)); print("\n== SHUTDOWN SENSITIVITY"); print(sens.to_string(index=False))
    print("\n== INTERVAL CALIBRATION (leave-one-origin-out + held-out)"); print(intervals().to_string(index=False))
    print(pd.read_csv(OUT + "coverage_by_family.csv").to_string(index=False)); print(pd.read_csv(OUT + "coverage_by_horizon.csv").T.to_string(header=False))
