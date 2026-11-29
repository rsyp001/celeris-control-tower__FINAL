"""Retrain candidates at the 3 reporting origins (69, 75, 81) and store predictions in units."""
import json, sys, time, warnings
import numpy as np
import pandas as pd
from . import experiments as E

warnings.filterwarnings("ignore")
ORIGINS = {"2024-10": 69, "2025-04": 75, "2025-10": 81}


def best(name):
    f = E.EXP / f"best_{name}.json"
    return json.load(open(f))["best_params"] if f.exists() else None


def candidates():
    lp, xp, cp = best("lgb"), best("xgb"), best("cat")
    c = {"lgb_default": lambda X: E.fit_lgb(X)}
    if lp: c["lgb_tuned"] = lambda X: E.fit_lgb(X, params=dict(lp))
    if xp: c["xgb_tuned"] = lambda X: E.fit_xgb(X, params=dict(xp))
    c["cat_default"] = lambda X: E.fit_cat(X)
    if cp: c["cat_tuned"] = lambda X: E.fit_cat(X, params=dict(cp), max_rows=200000)
    return c


def main(only=None):
    d = E.load_data()
    rows = []
    for name, o in ORIGINS.items():
        X, P = E.cached_set(d, o)
        base = P[["s", "t", "h", "actual", "scale"]].copy()
        base["origin"] = name
        base["snaive"] = np.nan_to_num(P.sl1.values, nan=np.nan) * P.scale.values
        for m, fit in candidates().items():
            if only and m not in only:
                continue
            t0 = time.time()
            f = E.EXP / f"pred_{o}_{m}.npy"
            if f.exists():
                base[m] = np.load(f)
                continue
            base[m] = fit(X)(P) * P.scale.values
            np.save(f, base[m].values)
            print(f"{name} {m:14s} WAPE {E.wape(base.actual.values, base[m].values):.4f}  {time.time()-t0:.0f}s", flush=True)
        rows.append(base)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(E.EXP / "eval_preds.parquet", index=False)
    return out


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
