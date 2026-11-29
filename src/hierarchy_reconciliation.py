"""Hierarchy: bottom-up vs proportional top-down vs MinT (OLS / structural WLS). Hierarchy = Total > Family > Family x Region > leaf (SKU x Region).
Aggregate base forecasts come from independent AutoETS models on the aggregated histories; leaf base forecasts are the final ensemble."""
import warnings
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from statsforecast import StatsForecast
from statsforecast.models import AutoETS
from . import experiments as E, eval_harness as H
warnings.filterwarnings("ignore")


def ets_forecasts(Yagg, o, hmax):
    """Yagg: (T, G) aggregated history; returns (hmax, G) forecasts from AutoETS(12)."""
    rows = []
    for g in range(Yagg.shape[1]):
        y = Yagg[: o + 1, g]
        nz = np.where(y > 0)[0]
        a = nz[0] if len(nz) else 0
        ds = pd.period_range(pd.Period("2019-01", "M") + int(a), periods=len(y) - a, freq="M").to_timestamp()
        rows.append(pd.DataFrame({"unique_id": g, "ds": ds, "y": y[a:].astype(float)}))
    fc = StatsForecast(models=[AutoETS(season_length=12)], freq="MS", n_jobs=1).forecast(df=pd.concat(rows), h=hmax).reset_index()
    out = np.zeros((hmax, Yagg.shape[1]))
    for g, gg in fc.groupby("unique_id"):
        out[:, int(g)] = np.clip(gg.AutoETS.values, 0, None)
    return out


def main():
    d = E.load_data()
    D = pd.read_parquet("data/exp/frame4.parquet")
    S = len(d.series)
    fam = pd.factorize(d.fam_name)[0]; fr = pd.factorize(pd.Series(list(zip(d.fam_name, d.reg_name))))[0]
    nF, nFR = fam.max() + 1, fr.max() + 1
    MF, MFR = np.eye(nF)[fam], np.eye(nFR)[fr]
    cnt_F, cnt_FR = MF.sum(0), MFR.sum(0)
    # Total/ Family / FR aggregated histories
    Y0 = np.nan_to_num(d.Y, nan=0.0)
    agg = np.column_stack([Y0.sum(1)] + [Y0[:, fam == i].sum(1) for i in range(nF)] + [Y0[:, fr == i].sum(1) for i in range(nFR)])
    # reconciliation operators (factorised once): A = S' W^-1 S
    def operator(kind):
        wT, wF, wFR = (S, cnt_F, cnt_FR) if kind == "wls_struct" else (1.0, np.ones(nF), np.ones(nFR))
        A = np.eye(S) + MFR @ np.diag(1 / wFR) @ MFR.T + MF @ np.diag(1 / wF) @ MF.T + np.ones((S, S)) / wT
        return cho_factor(A), (wT, wF, wFR)
    ops = {k: operator(k) for k in ("ols", "wls_struct")}
    rows = []
    for oname, o in H.ALL_ORIGINS.items():
        P = D[D.origin == oname]
        hmax = int(P.h.max())
        ets = ets_forecasts(agg, o, hmax)
        for h in range(1, hmax + 1):
            g = P[P.h == h]
            leaf = np.zeros(S); act = np.zeros(S); leaf[g.s.values] = g.ens.values; act[g.s.values] = g.actual.values
            eT, eF, eFR = ets[h - 1, 0], ets[h - 1, 1:1 + nF], ets[h - 1, 1 + nF:]
            res = {"bottom-up (current)": leaf}
            for lvl, grp, E_ in (("family", fam, eF), ("family x region", fr, eFR)):
                s_ = np.bincount(grp, weights=leaf); sc = np.where(s_ > 0, E_ / np.maximum(s_, 1e-9), 1.0)
                res[f"proportional top-down ({lvl})"] = leaf * sc[grp]
            res["proportional top-down (total)"] = leaf * (eT / max(leaf.sum(), 1e-9))
            for k, (cf, (wT, wF, wFR)) in ops.items():
                rhs = leaf + MFR @ (eFR / wFR) + MF @ (eF / wF) + np.ones(S) * (eT / wT)
                res[f"MinT-{k}"] = np.clip(cho_solve(cf, rhs), 0, None)
            for m, f in res.items():
                rows.append(dict(origin=oname, h=h, method=m, **{f"A_{n}": v for n, v in {"leaf": act, "fr": np.bincount(fr, weights=act), "fam": np.bincount(fam, weights=act), "tot": np.array([act.sum()])}.items() for _ in [0]} if False else {},
                                 leaf_abs=np.abs(f - act).sum(), leaf_act=act.sum(), leaf_sum=f.sum(),
                                 fr_abs=np.abs(np.bincount(fr, weights=f) - np.bincount(fr, weights=act)).sum(),
                                 fam_abs=np.abs(np.bincount(fam, weights=f) - np.bincount(fam, weights=act)).sum(),
                                 tot_abs=abs(f.sum() - act.sum())))
    R = pd.DataFrame(rows)
    def summarise(df):
        g = df.groupby("method")[["leaf_abs", "fr_abs", "fam_abs", "tot_abs", "leaf_act", "leaf_sum"]].sum()
        return pd.DataFrame({"WAPE_leaf": g.leaf_abs / g.leaf_act, "WAPE_family_x_region": g.fr_abs / g.leaf_act, "WAPE_family": g.fam_abs / g.leaf_act,
                             "WAPE_total": g.tot_abs / g.leaf_act, "Bias_total": (g.leaf_sum - g.leaf_act) / g.leaf_act})
    sel, held = R[R.origin.isin(H.SELECTION)], R[R.origin.isin(H.HELDOUT)]
    S1, S2 = summarise(sel), summarise(held)
    out = S1.add_suffix("_selection").join(S2.add_suffix("_heldout"))
    out.to_csv("data/clean/validation/hierarchy_methods.csv")
    per = pd.concat({o: summarise(R[R.origin == o])[["WAPE_family", "WAPE_total"]] for o in H.ALL_ORIGINS}, axis=1)
    per.to_csv("data/clean/validation/hierarchy_per_origin.csv")
    return out, per


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out, per = main()
    print(out.round(4).T.to_string()); print(); print(per.round(4).to_string())
