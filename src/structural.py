"""Structural breaks (Advanced) and the EV shift (Expert), quantified from the cleaned panel.

Breaks are identified from the events calendar plus aggregate series, then measured:
COVID, ELA chip shortage, MEA market opening, Helios India capacity step, early buying before the Jan-2023 price rise.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/clean")


def _monthly(df, col):
    return df.groupby("Date")[col].sum()


def structural_breaks(p):
    rows = []
    tot = _monthly(p, "Demand_Train")
    # ---- COVID: trough and recovery vs Jan-Feb 2020, total and by region
    def covid(series, scope):
        """compare every month with the SAME calendar month of 2019 (removes seasonality, e.g. Lunar New Year)."""
        win = series["2020-03":"2021-12"]
        base = pd.Series([series[f"2019-{m[5:]}"] for m in win.index], index=win.index)
        ratio = win / base
        trough = ratio.idxmin()
        rec = ratio[(ratio.index > trough) & (ratio >= 1.0)]
        rows.append(dict(break_type="Pandemic demand drop", scope=scope, start="2020-03", end=trough,
                         measure="worst month vs same month of 2019", value=round(float(ratio.min()), 3),
                         detail=f"trough {trough}; back to the 2019 level in {rec.index[0] if len(rec) else 'not by 2021-12'}",
                         how_handled="Real event: kept in history; model targets start at 2022-01 so the shock does not drive training"))
    covid(tot, "Total")
    for r, g in p.groupby("Region"):
        if r != "Middle East & Africa":
            covid(_monthly(g, "Demand_Train"), r)
    # ---- ELA chip shortage: shipped vs unconstrained
    e = p[(p.Product_Family == "Electrical Assemblies") & (p.Date >= "2021-03") & (p.Date <= "2022-09")]
    rows.append(dict(break_type="Semiconductor shortage (supply break)", scope="Electrical Assemblies", start="2021-03", end="2022-09",
                     measure="shipped / unconstrained demand", value=round(float(e.Units_Observed.sum() / e.Demand_Unconstrained.sum()), 3),
                     detail=f"{(1 - e.Units_Observed.sum() / e.Demand_Unconstrained.sum()) * 100:.0f}% of demand could not be shipped",
                     how_handled="Supply-limited, not demand: replaced by requested units / baseline (unconstrained demand)"))
    # ---- MEA opening
    m = p[(p.Region == "Middle East & Africa") & (p.Units_Observed > 0)]
    first = m.Date.min()
    mm = _monthly(p[p.Region == "Middle East & Africa"], "Demand_Train")
    y1, y2 = mm[first:].iloc[:12].sum(), mm[first:].iloc[12:24].sum()
    share = mm["2026-01":"2026-10"].sum() / tot["2026-01":"2026-10"].sum()
    rows.append(dict(break_type="New region opening", scope="Middle East & Africa", start=first, end="",
                     measure="year-2 / year-1 units", value=round(float(y2 / y1), 2),
                     detail=f"first sales {first}; {share * 100:.0f}% of total units in 2026",
                     how_handled="Real structural growth: series start at first sale; recent-level features follow the ramp"))
    # ---- Helios India capacity step (2025-09)
    ind = p[p.Region == "India"]
    def step(g):
        pre = _monthly(g, "Demand_Train")["2024-09":"2025-08"].sum()
        post = _monthly(g, "Demand_Train")["2025-09":"2026-08"].sum()
        return post / pre
    hel, ctrl = step(ind[ind.Customer_Name == "Helios Auto Parts"]), step(ind[ind.Customer_Name != "Helios Auto Parts"])
    rows.append(dict(break_type="Customer capacity step", scope="Helios Auto Parts | India", start="2025-09", end="",
                     measure="12m post/pre vs control customers", value=round(float(hel / ctrl - 1), 3),
                     detail=f"Helios {np.round((hel - 1) * 100, 1)}% vs other India customers {np.round((ctrl - 1) * 100, 1)}%",
                     how_handled="Permanent step: recent-level features (12m mean) pick up the new level"))
    # ---- early buying before the Jan-2023 price rise
    def around(months, ref):
        a = tot[months].sum()
        b = np.mean([tot[[f"{y}-{m[5:]}" for m in months]].sum() for y in ref])
        return a / b
    pull = around(["2022-11", "2022-12"], [2021, 2023])
    dip = around(["2023-01", "2023-02"], [2022, 2024])
    rows.append(dict(break_type="Early buying before price rise", scope="Total", start="2022-11", end="2022-12",
                     measure="Nov-Dec 2022 vs same months of adjacent years", value=round(float(pull), 3),
                     detail=f"followed by Jan-Feb 2023 at {dip:.3f} of adjacent years (9% price rise announced 15-Nov-2022)",
                     how_handled="Real pull-forward: modelled with early-buy and post-dip flags, not deleted"))
    return pd.DataFrame(rows)


def ev_shift(p, master, macro):
    """units by powertrain type and year (ICE falling, EV rising) next to the EV adoption index."""
    pt = master.set_index("SKU_ID").Powertrain_Application
    d = p.assign(pt=p.SKU_ID.map(pt), Year=p.Date.str[:4].astype(int))
    d = d[d.Date <= "2026-10"]
    # partial-year 2026 (10 months): compare like-for-like with Jan-Oct of the previous year as well
    y = d.groupby(["Year", "pt"]).Demand_Train.sum().unstack()
    jo = d[d.Date.str[5:7].astype(int) <= 10].groupby(["Year", "pt"]).Demand_Train.sum().unstack()
    yoy = jo.pct_change() * 100
    yoy = yoy.where(jo.shift(1) >= 1000)   # hide growth rates computed off a tiny base
    share = jo.div(jo.sum(axis=1), axis=0) * 100
    ev = macro.assign(Year=macro.Date.str[:4].astype(int)).groupby("Year").EV_Adoption_Index.mean()
    out = []
    for yr in jo.index:
        for c in jo.columns:
            out.append(dict(year=yr, powertrain=c, units_jan_oct=round(float(jo.loc[yr, c])), share_pct=round(float(share.loc[yr, c]), 1),
                            yoy_pct=None if np.isnan(yoy.loc[yr, c]) else round(float(yoy.loc[yr, c]), 1),
                            ev_adoption_index=round(float(ev.get(yr, np.nan)), 1)))
    return pd.DataFrame(out)


def run(panel, master, macro):
    sb = structural_breaks(panel)
    ev = ev_shift(panel, master, macro)
    sb.to_csv(OUT / "structural_breaks.csv", index=False)
    ev.to_csv(OUT / "ev_shift.csv", index=False)
    return sb, ev
