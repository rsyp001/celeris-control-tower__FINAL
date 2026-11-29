"""FROZEN evaluation harness. Do not change after experiments start.

* Selection origins (used for tuning/selection decisions): 2024-10, 2025-04, 2025-10  (month index 69, 75, 81)
* Held-out origin (final check only, never for tuning or selection): 2026-04 (index 87, horizons 1..6 because data ends 2026-10)
* Scored rows: series active at the target month, with an actual (unconstrained demand) available. One row = (origin, series, month).
* WAPE = sum|a-f| / sum(a);  Bias = (sum f - sum a) / sum(a)
* Significance: paired difference in WAPE on the same rows, 95% bootstrap interval resampling SERIES (not rows).
"""
import numpy as np
import pandas as pd

SELECTION = {"2024-10": 69, "2025-04": 75, "2025-10": 81}
HELDOUT = {"2026-04": 87}
ALL_ORIGINS = {**SELECTION, **HELDOUT}
HBANDS = [(1, 6), (7, 12), (13, 19)]
B = 2000
SEED = 20261124


def wape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.abs(a - f).sum() / a.sum())


def bias(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float((f.sum() - a.sum()) / a.sum())


def paired_bootstrap(df, m1, m2, series_col="s", B=B, seed=SEED):
    """WAPE(m1) - WAPE(m2) on identical rows with a 95% CI from resampling series. Negative = m1 better."""
    d = df.dropna(subset=[m1, m2, "actual"])
    g = d.assign(e1=(d[m1] - d.actual).abs(), e2=(d[m2] - d.actual).abs()).groupby(series_col)[["e1", "e2", "actual"]].sum()
    e1, e2, A = g.e1.values, g.e2.values, g.actual.values
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(len(g), np.ones(len(g)) / len(g), size=B).astype(np.float64)
    diff = (cnt @ (e1 - e2)) / (cnt @ A)
    point = (e1.sum() - e2.sum()) / A.sum()
    return point, float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def compare(df, m1, m2, origins=None):
    """full comparison record: pooled paired diff + CI, per-origin wins, bias, horizon-band diffs."""
    d = df if origins is None else df[df.origin.isin(origins)]
    d = d.dropna(subset=[m1, m2, "actual"])            # paired: identical rows for both models (bug fix: NaN rows broke per-origin/band diffs)
    pt, lo, hi = paired_bootstrap(d, m1, m2)
    per = {}
    for o, g in d.groupby("origin"):
        per[o] = wape(g.actual, g[m1]) - wape(g.actual, g[m2])
    bands = {}
    for a, b in HBANDS:
        g = d[(d.h >= a) & (d.h <= b)]
        if len(g):
            bands[f"h{a}-{b}"] = wape(g.actual, g[m1]) - wape(g.actual, g[m2])
    return dict(m1=m1, m2=m2, diff=pt, ci_lo=lo, ci_hi=hi, significant_better=(hi < 0), significant_worse=(lo > 0),
                origin_wins_m1=int(sum(v < 0 for v in per.values())), n_origins=len(per), per_origin=per, bands=bands,
                wape_m1=wape(d.actual, d[m1]), wape_m2=wape(d.actual, d[m2]), bias_m1=bias(d.actual, d[m1]), bias_m2=bias(d.actual, d[m2]))


def keep_rule(rec, max_bias_worsen=0.01, max_band_worsen=0.005):
    """accuracy experiments acceptance: significant paired improvement, |bias| not worse by >0.01, no horizon band worse by >0.005,
    and wins on at least 2 of the 3 selection origins (the held-out origin is only a confirmation)."""
    bias_ok = abs(rec["bias_m1"]) - abs(rec["bias_m2"]) <= max_bias_worsen
    band_ok = all(v <= max_band_worsen for v in rec["bands"].values())
    wins_ok = rec["origin_wins_m1"] >= 2
    return bool(rec["significant_better"] and bias_ok and band_ok and wins_ok)
