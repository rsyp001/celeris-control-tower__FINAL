"""STAGE 3a - WHICH MACRO INDICATOR LEADS WHICH FAMILY, AND IS THAT STABLE?

WHY year-over-year changes: levels trend and give false correlations; YoY change removes trend and seasonality.
WHY lags 0-12: an economic signal usually reaches orders with a delay; the best lag is the lead time.
WHY compare two sub-periods: if the best lag changes (it does), a fixed-lag rule would be unreliable, so macro is used cautiously as features.
"""
import numpy as np
import pandas as pd


def xcorr(ind, units, lags=range(0, 13), start="2022-01", end="2026-10"):
    idx = units.index[(units.index >= pd.Period(start)) & (units.index <= pd.Period(end))]
    out = {}
    for L in lags:
        x = ind.shift(L).reindex(idx)
        y = units.reindex(idx)
        out[L] = y.corr(x)
    return pd.Series(out)


def run(panel, macro):
    m = macro.copy()
    m.index = pd.PeriodIndex(m.Date, freq="M")
    inds = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    yi = m[inds].diff(12)
    fam = panel.groupby(["Product_Family", "Date"]).Demand_Train.sum().unstack(0)
    fam.index = pd.PeriodIndex(fam.index, freq="M")
    yu = np.log(fam).diff(12)
    rows = []
    for f in fam.columns:
        for i in inds:
            c = xcorr(yi[i], yu[f])
            for L, v in c.items():
                rows.append(dict(family=f, indicator=i, lag=L, corr=v))
    heat = pd.DataFrame(rows)
    tot = np.log(fam.sum(axis=1)).diff(12)
    stab = []
    for i in inds:
        c1 = xcorr(yi[i], tot, start="2022-01", end="2024-06")
        c2 = xcorr(yi[i], tot, start="2024-07", end="2026-10")
        stab.append(dict(indicator=i, lag_early=int(c1.abs().idxmax()), corr_early=round(c1[c1.abs().idxmax()], 2),
                         lag_late=int(c2.abs().idxmax()), corr_late=round(c2[c2.abs().idxmax()], 2)))
    return heat, pd.DataFrame(stab)
