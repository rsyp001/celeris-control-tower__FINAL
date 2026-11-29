"""Accuracy experiments: one change at a time vs the current LightGBM (tuned). Each variant is evaluated at the 4 origins; the decision uses the
3 selection origins (rule in eval_harness.keep_rule); the held-out origin is only a confirmation."""
import sys, json, time, warnings
import numpy as np
import pandas as pd
from . import experiments as E, eval_harness as H, experiments_log as L, model as M
warnings.filterwarnings("ignore")
EXP = E.EXP
LP = json.load(open("data/params/best_lgb.json"))["best_params"]
BANDS = [(1, 6), (7, 12), (13, 19)]
UNSTABLE = None


def base_fit(X, P, drop=(), params=None):
    return E.fit_lgb(X, params=dict(params or LP), drop=drop)(P) * P.scale.values


def v_base(X, P):
    return base_fit(X, P)


def v_grouped_h(X, P):
    out = np.zeros(len(P))
    for a, b in BANDS:
        mt, mp = (X.h >= a) & (X.h <= b), ((P.h >= a) & (P.h <= b)).values
        if mp.any():
            out[mp] = (E.fit_lgb(X[mt], params=dict(LP))(P[mp]) * P.scale.values[mp])
    return out


def v_per_h(X, P):
    out = np.zeros(len(P))
    for h in sorted(P.h.unique()):
        mt, mp = (X.h == h), (P.h == h).values
        out[mp] = (E.fit_lgb(X[mt], params=dict(LP, min_data_in_leaf=40))(P[mp]) * P.scale.values[mp])
    return out


def v_cycle_models(X, P):
    cls = lambda c: np.where(c <= 1, 1, np.where(c <= 2, 2, 3))   # monthly / bi-monthly / quarterly+irregular
    cx, cp = cls(X.cyc.values), cls(P.cyc.values)
    out = np.zeros(len(P))
    for k in (1, 2, 3):
        mt, mp = cx == k, cp == k
        if mp.any():
            out[mp] = (E.fit_lgb(X[mt], params=dict(LP))(P[mp]) * P.scale.values[mp])
    return out


def v_log1p(X, P):
    Xc = X.copy(); Xc["y"] = np.log1p(X.y * X.scale)
    f = E.fit_lgb(Xc, params=dict(LP))
    return np.expm1(f(P))


def v_raw(X, P):
    Xc = X.copy(); Xc["y"] = X.y * X.scale; Xc["scale"] = 1.0
    return E.fit_lgb(Xc, params=dict(LP))(P)


def macro_cols(X, keep=None):
    return [c for c in X.columns if c.startswith("mac_")]


def v_no_macro(X, P):
    return base_fit(X, P, drop=macro_cols(X))


def unstable_prefixes():
    st = pd.read_csv("data/clean/macro_lag_stability.csv")
    bad = st[~((st.lag_early - st.lag_late).abs().le(1) & (np.sign(st.corr_early) == np.sign(st.corr_late)))].indicator
    return {c[:6] for c in bad}


def v_no_unstable_macro(X, P):
    up = unstable_prefixes()
    drop = [c for c in macro_cols(X) if any(c.startswith(f"mac_{u}") for u in up)]
    drop += [c for c in ("mac_ev_lvl",) if "EV_Ado" in up] + [c for c in ("mac_pmi_lvl",) if "ISM_Ma" in up]
    return base_fit(X, P, drop=[c for c in drop if c in X.columns])


def _add_next_in(df):
    df = df.copy()
    df["next_in"] = (df.cyc - ((df.h + df.since_order) % df.cyc)) % df.cyc
    return df


def v_add_next_in(X, P):
    X2, P2 = _add_next_in(X), _add_next_in(P)
    return E.fit_lgb(X2, params=dict(LP))(P2) * P.scale.values


def v_no_cycle(X, P):
    return base_fit(X, P, drop=["cyc", "since_order", "on_cycle"])


def v_no_profiles(X, P):
    return base_fit(X, P, drop=["sprof", "gprof"])


def v_no_events(X, P):
    return base_fit(X, P, drop=["early_buy", "post_dip"])


def v_default_params(X, P):     # tests whether Optuna tuning mattered
    return E.fit_lgb(X)(P) * P.scale.values


VARIANTS = {"base_repro": v_base, "grouped_h": v_grouped_h, "per_h": v_per_h, "cycle_models": v_cycle_models, "log1p_target": v_log1p,
            "raw_target": v_raw, "no_macro": v_no_macro, "no_unstable_macro": v_no_unstable_macro, "add_next_in": v_add_next_in,
            "no_cycle_feats": v_no_cycle, "no_profiles": v_no_profiles, "no_event_flags": v_no_events, "default_params": v_default_params}


def run(name, d=None):
    d = d or E.load_data()
    for oname, o in H.ALL_ORIGINS.items():
        f = EXP / f"p2_{name}_{oname}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        X, P = E.make_set(d, o, max_rows=400000)
        pred = VARIANTS[name](X, P)
        out = P[["s", "t", "h"]].copy(); out["origin"] = oname; out["cand"] = np.clip(pred, 0, None); out["actual"] = P.actual.values
        out.to_parquet(f, index=False)
        print(f"  {name} {oname} done {time.time() - t0:.0f}s", flush=True)


def evaluate(name, frame, decide=True):
    c = pd.concat([pd.read_parquet(EXP / f"p2_{name}_{o}.parquet") for o in H.ALL_ORIGINS], ignore_index=True)
    df = c.merge(frame[["origin", "s", "t", "lgb"]], on=["origin", "s", "t"], how="inner")
    sel, held = df[df.origin.isin(H.SELECTION)], df[df.origin.isin(H.HELDOUT)]
    r, h = H.compare(sel, "cand", "lgb"), H.compare(held, "cand", "lgb")
    keep = H.keep_rule(r) and h["diff"] <= 0.005
    return r, h, keep, len(df)


if __name__ == "__main__":
    d = E.load_data()
    for n in sys.argv[1].split(","):
        print("running", n, flush=True)
        run(n, d)
