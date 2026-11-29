"""STAGE 4 - BASELINES, BACKTEST AND METRICS.

WHY a rolling-origin backtest: it is a rehearsal. Retrain at past dates (2024-10, 2025-04, 2025-10), predict the following months the model never saw, compare with reality.
Random splits would leak the future and flatter the model.
WHY baselines: a model is only good relative to something simple: seasonal naive (same month last year) and trailing-12m mean x seasonal index; Croston-SBA for intermittent demand.
WAPE = sum|actual - forecast| / sum actual (weights big SKUs, survives zero months). Bias = sum(forecast - actual) / sum actual (positive = over-forecast).
Final P50 = average of tuned LightGBM and tuned CatBoost; P10/P90 = LightGBM quantile models. Hierarchy metrics show that aggregates are far more accurate than leaves.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import model as M, experiments as E

ORIGINS = {"2024-10": 69, "2025-04": 75, "2025-10": 81}


def croston_sba(y, alpha=0.1):
    y = np.nan_to_num(y, nan=0.0)
    nz = np.where(y > 0)[0]
    if len(nz) == 0:
        return 0.0
    z = y[nz[0]]
    p = float(nz[0] + 1)
    last = nz[0]
    for i in nz[1:]:
        z = z + alpha * (y[i] - z)
        p = p + alpha * ((i - last) - p)
        last = i
    return (1 - alpha / 2) * z / max(p, 1.0)


def baselines(d, o, pred):
    """add baseline B (trailing-12m mean x group seasonal profile) and Croston-SBA to a prediction frame."""
    sp, gp = d.profiles(o)
    s = pred.s.values
    t = pred.t.values
    m12 = np.maximum(np.nan_to_num(d.m12[o], nan=0.0), 0)
    pred["base_b"] = m12[s] * gp[t % 12, d.gid[s]]
    cr = np.array([croston_sba(d.Y[: o + 1, i]) for i in range(d.Y.shape[1])])
    pred["croston"] = cr[s]
    return pred


class _Wrap:
    """gives closures from the experiment harness the .predict/_cols interface used by predict_origin."""
    def __init__(self, fn, cols):
        self.fn, self._cols = fn, cols

    def predict(self, A):
        return self.fn(A)


def best_params(name):
    f = Path("data/params") / f"best_{name}.json"
    return json.load(open(f))["best_params"] if f.exists() else None


def fit_models(d, cutoff, rounds=200, quantiles=True, max_rows=400000):
    """P50 = average of tuned LightGBM (L1) and tuned CatBoost (MAE); P10/P90 from LightGBM quantile models."""
    X = M.build_train(d, cutoff, max_rows=max_rows)
    cols = E.cols_of(X)
    lp, cp = best_params("lgb"), best_params("cat")
    mods = {"lgb": _Wrap(E.fit_lgb(X, params=dict(lp) if lp else None), cols),
            "cat": _Wrap(E.fit_cat(X, params=dict(cp) if cp else None, max_rows=200000), cols)}
    if quantiles:
        mods["q10"] = M.fit(X, rounds=rounds, objective="quantile", alpha=0.10)
        mods["q90"] = M.fit(X, rounds=rounds, objective="quantile", alpha=0.90)
    return mods


def run_backtest(d, origins=ORIGINS, quantiles=True, log=print, rebuild=False):
    out = []
    for name, o in origins.items():
        cache = Path("data/exp") / f"bt_{name}.parquet"
        if cache.exists() and not rebuild:
            log(f"backtest origin {name}: cached")
            out.append(pd.read_parquet(cache))
            continue
        hmax = min(M.HMAX, M.T_HIST - 1 - o)
        log(f"backtest origin {name} (idx {o}), horizons 1..{hmax}")
        mods = fit_models(d, o, quantiles=quantiles)
        pred = M.predict_origin(d, mods, o, hmax=hmax)
        pred = baselines(d, o, pred)
        pred["origin"] = name
        pred["actual"] = [d.Yact[t, s] for t, s in zip(pred.t, pred.s)]
        pred.to_parquet(cache, index=False)
        out.append(pred)
    bt = pd.concat(out, ignore_index=True)
    bt = bt[bt.active & bt.actual.notna()].copy()
    meta = pd.DataFrame({"s": np.arange(len(d.series)), "SKU_ID": d.series.SKU_ID.values, "Region": d.series.Region.values,
                         "Family": d.fam_name, "cyc": d.cyc[M.T_HIST - 1]})
    bt = bt.merge(meta, on="s", how="left")
    # final P50: simple average of the two best tuned models (lower bias and steadier across origins than either alone)
    bt["ens"] = 0.5 * bt.lgb + 0.5 * bt.cat
    return bt


def metrics(bt, models=("snaive", "base_b", "croston", "lgb", "cat", "ens")):
    rows = []
    bt = bt.copy()
    bt["cycle_class"] = np.where(bt.cyc <= 1, "monthly", "multi-month")
    dims = {"overall": lambda g: "all", "family": lambda g: g.Family, "region": lambda g: g.Region,
            "horizon": lambda g: g.h, "cycle_class": lambda g: g.cycle_class, "origin": lambda g: g.origin}
    for dim, f in dims.items():
        keys = f(bt)
        for m in models:
            ok = bt[m].notna()
            g = bt[ok].assign(key=(keys[ok] if hasattr(keys, "__getitem__") and not isinstance(keys, str) else keys))
            for k, gg in g.groupby("key"):
                a = gg.actual.sum()
                if a <= 0:
                    continue
                rows.append(dict(dimension=dim, key=str(k), model=m, wape=(gg[m] - gg.actual).abs().sum() / a,
                                 bias=(gg[m] - gg.actual).sum() / a, n=len(gg)))
    return pd.DataFrame(rows)


def hierarchy_metrics(bt, models=("ens", "snaive")):
    """WAPE of bottom-up aggregated forecasts at every level of the hierarchy (noise cancels when aggregating)."""
    levels = {"SKU x Region (leaf)": ["SKU_ID", "Region"], "SKU": ["SKU_ID"], "Family x Region": ["Family", "Region"],
              "Family": ["Family"], "Region": ["Region"], "Total": []}
    rows = []
    for lv, keys in levels.items():
        g = bt.groupby(["origin", "t"] + keys)[["actual", *models]].sum().reset_index()
        for m in models:
            a = g.actual.sum()
            rows.append(dict(level=lv, model=m, n_series=int(g[keys].drop_duplicates().shape[0]) if keys else 1,
                             wape=float((g[m] - g.actual).abs().sum() / a), bias=float((g[m] - g.actual).sum() / a)))
    return pd.DataFrame(rows)
