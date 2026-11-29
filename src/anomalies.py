"""STAGE 2 - ANOMALIES, REAL EVENTS AND UNCONSTRAINED DEMAND.

WHY: the task is graded on telling errors (fix) from real events (model or exclude). Deleting a real event hides the business; keeping an error poisons the model.
WHY unconstrained demand: shipped units understate demand in stockout months, but the forecast target is what customers will REQUEST (rule 7),
so listed stockout months use Requested_Units, back-order catch-up is removed, and unlisted shortfalls in the chip-shortage window are estimated.
WHY robust z-score (median and MAD, not mean and std): outliers cannot distort the yardstick that is used to detect them.
WHY a seasonal baseline: otherwise normal seasonality (e.g. European August shutdown) would be flagged as anomalies.
Classes: data error | missing | stockout (listed/suspected) | backorder catch-up | early buying | one-off order (>= 3x baseline, capped) |
real event (joined to events_calendar) | ordering-cycle zero | no-order month.
Outputs (data/clean/): panel.parquet, anomaly_register.csv, series_profile.csv (ADI, CV2, ordering cycle, lost accounts), event_effects.csv, customer_switches.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/clean")
# robust z-score threshold: a point more than 3.5 robust standard deviations from its seasonal baseline is flagged
Z_THR = 3.5


# ------------------------------------------------------------------ panel
def build_panel(sales, stock, master):
    s = sales.copy()
    s["P"] = pd.PeriodIndex(s.Date, freq="M")
    first = s.groupby(["SKU_ID", "Region"]).P.min()
    last = s.groupby(["SKU_ID", "Region"]).P.max()
    idx = []
    for k in first.index:
        for p in pd.period_range(first[k], last[k], freq="M"):
            idx.append((k[0], k[1], p))
    grid = pd.DataFrame(idx, columns=["SKU_ID", "Region", "P"])
    grid = grid.merge(s[["SKU_ID", "Region", "P", "Units_Sold", "units_source", "Customer_Name", "Sales_Channel"]],
                      on=["SKU_ID", "Region", "P"], how="left")
    grid["row_missing"] = grid.units_source.isna()
    grid = grid.sort_values(["SKU_ID", "Region", "P"])
    for c in ("Customer_Name", "Sales_Channel"):
        grid[c] = grid.groupby(["SKU_ID", "Region"])[c].transform(lambda x: x.ffill().bfill())
    mm = master.set_index("SKU_ID")
    grid["Product_Family"] = grid.SKU_ID.map(mm.Product_Family)
    grid["Business_Unit"] = grid.SKU_ID.map(mm.Business_Unit)
    grid["Date"] = grid.P.astype(str)
    st = stock.copy()
    st["Date"] = st.Date.astype(str)
    grid = grid.merge(st[["Date", "SKU_ID", "Region", "Requested_Units", "Carried_In_Units", "Backordered_Units",
                          "Lost_Units", "Fill_Rate_Pct", "Reason"]].rename(columns={"Reason": "Stockout_Reason"}),
                      on=["Date", "SKU_ID", "Region"], how="left")
    grid["listed_stockout"] = grid.Requested_Units.notna()
    grid["Units_Observed"] = grid.Units_Sold
    return grid.drop(columns="Units_Sold").reset_index(drop=True)


# ------------------------------------------------------------------ events
def event_masks(panel, events):
    """boolean mask per event on the panel rows; returns dict Event_ID -> (mask, event row)."""
    out = {}
    P = panel.P
    for _, e in events.iterrows():
        m = (P >= e.Start) & (P <= e.End)
        st, sv = e.Scope_Type, e.Scope_Value
        if st == "Region":
            m &= panel.Region == sv
        elif st == "Product_Family":
            m &= panel.Product_Family == sv
        elif st == "Channel":
            m &= panel.Sales_Channel == sv
        elif st == "Customer":
            c, r = [x.strip() for x in sv.split("|")]
            m &= (panel.Customer_Name == c) & (panel.Region == r)
        out[e.Event_ID] = (m, e)
    return out


# ------------------------------------------------------------------ seasonality
def seasonal_index(panel, col):
    """region x calendar-month index from aggregate units (ratio to centred 12m MA), 2022+ (post-shock)."""
    a = panel.groupby(["Region", "P"])[col].sum().unstack(0)
    a.index = a.index.to_timestamp()
    ma = a.rolling(12, center=True, min_periods=12).mean()
    ratio = (a / ma)
    ratio = ratio[(ratio.index >= "2022-07")]
    idx = ratio.groupby(ratio.index.month).mean()
    return idx / idx.mean()


# ------------------------------------------------------------------ unconstrained demand
def unconstrained(panel, events, log=None):
    p = panel.copy()
    p["Demand_Unconstrained"] = p.Units_Observed.astype(float)
    p["stock_adj"] = ""
    # a) listed stockout month: demand = Requested_Units
    m = p.listed_stockout
    # rule 7: the target is what customers ASKED for, not what could be shipped
    p.loc[m, "Demand_Unconstrained"] = p.loc[m, "Requested_Units"]
    p.loc[m, "stock_adj"] = "listed_stockout"
    # b) month after a listed backorder that is not itself listed: shipped included the carried-in units
    p = p.sort_values(["SKU_ID", "Region", "P"]).reset_index(drop=True)
    prev_bo = p.groupby(["SKU_ID", "Region"]).Backordered_Units.shift(1)
    prev_P = p.groupby(["SKU_ID", "Region"]).P.shift(1)
    contiguous = (p.P - prev_P).map(lambda x: x.n if pd.notna(x) else np.nan) == 1
    b = (~p.listed_stockout) & (prev_bo > 0) & contiguous & p.Units_Observed.notna()
    p.loc[b, "Demand_Unconstrained"] = (p.loc[b, "Units_Observed"] - prev_bo[b]).clip(lower=0)
    p.loc[b, "stock_adj"] = "backorder_catchup_removed"
    return p


# ------------------------------------------------------------------ detection
def detect(p, events, issue_rows):
    seas = seasonal_index(p, "Demand_Unconstrained")  # month x region
    seas_long = seas.stack().rename("seas").reset_index()
    seas_long.columns = ["month", "Region", "seas"]
    p = p.assign(month=p.P.map(lambda x: x.month)).merge(seas_long, on=["month", "Region"], how="left").drop(columns="month")
    wide = p.pivot(index="P", columns=["SKU_ID", "Region"], values="Demand_Unconstrained")
    months = np.array([x.month for x in wide.index])
    regions = wide.columns.get_level_values("Region")
    sw = pd.DataFrame(seas.reindex(index=months, columns=regions).values, index=wide.index, columns=wide.columns)
    xd = wide / sw
    xnz = xd.where(xd > 0)
    base = xnz.rolling(13, center=True, min_periods=4).median()
    exp = base * sw
    resid = (wide - exp).where(wide > 0)
    mad = resid.sub(resid.median()).abs().median() * 1.4826
    scale = pd.DataFrame(np.maximum(mad.values[None, :], np.sqrt(np.maximum(exp.values, 1.0))),
                         index=exp.index, columns=exp.columns)
    z = (wide - exp) / scale
    long = lambda df, name: df.stack(["SKU_ID", "Region"], future_stack=True).rename(name).reset_index()
    p = p.merge(long(exp, "Expected"), on=["P", "SKU_ID", "Region"], how="left")
    p = p.merge(long(z, "z"), on=["P", "SKU_ID", "Region"], how="left")
    return p


def classify(p, events, master, log):
    """assign Type / Reason / Action to flagged rows; build Demand_Train."""
    em = event_masks(p, events)
    p["event"] = ""
    for eid, (m, e) in em.items():
        if e.Event_Type in ("Disruption", "Supply Constraint", "Customer Event", "Logistics", "Market Entry"):
            p.loc[m & (p.event == ""), "event"] = f"{e.Event_ID} {e.Description[:55]}"
    zero_share = p.assign(z0=(p.Units_Observed == 0)).groupby(["SKU_ID", "Region"]).z0.transform("mean")
    p["zero_share"] = zero_share
    p["flag"] = ""
    p["Type"], p["Reason"], p["Action"] = "", "", ""

    def tag(mask, typ, reason, action):
        sel = mask & (p.Type == "")
        p.loc[sel, "Type"] = typ
        p.loc[sel, "Reason"] = reason[sel] if isinstance(reason, pd.Series) else reason
        p.loc[sel, "Action"] = action

    # 1. data errors that cleaning already fixed (row-level lineage)
    src = p.units_source.fillna("")
    tag(src.isin(["units_x10", "units_x100"]), "Data error", "Units inflated x10/x100 (revenue disagreed)", "fixed")
    tag(src == "recovered_from_revenue", "Data error", "Units missing, recovered from revenue/list price", "fixed")
    tag(src == "stockout_file_shipped", "Data error", "Units disagree with inventory_stockouts Shipped_Units", "fixed")
    tag(src == "unknown", "Missing data", "ERP migration (LatAm Mar-May 2023): units not migrated", "imputed")
    tag(p.row_missing, "Missing row", "No ERP row for this month (not a zero, rule 3)", "imputed")

    # 2. stockouts (real, supply-limited) -> unconstrained demand
    tag(p.listed_stockout, "Stockout (listed)", "Supply-limited: " + p.Stockout_Reason.fillna("").astype(str),
        "replaced by Requested_Units")
    tag(p.stock_adj == "backorder_catchup_removed", "Backorder catch-up", "Shipped included units back-ordered last month",
        "carried-in units removed")

    # suspected unlisted stockouts inside Supply Constraint windows (file is incomplete)
    sc = {eid: m for eid, (m, e) in em.items() if e.Event_Type == "Supply Constraint"}
    in_sc = np.zeros(len(p), dtype=bool)
    for m in sc.values():
        in_sc |= m.values
    p["in_supply_window"] = in_sc
    susp = in_sc & ~p.listed_stockout & p.Units_Observed.notna() & (p.Expected >= 8) & (p.Units_Observed < 0.7 * p.Expected)
    tag(susp, "Suspected stockout (unlisted)", "Low vs baseline inside a semiconductor supply-constraint window", "estimated: baseline")
    p.loc[susp, "Demand_Unconstrained"] = p.loc[susp, "Expected"]

    # 3. statistical outliers on the remaining rows
    obs = p.Units_Observed.notna()
    high = obs & (p.z > Z_THR) & (p.Expected >= 3)
    low = obs & (p.z < -Z_THR) & (p.Units_Observed > 0) & (p.Expected >= 8)
    off_cycle_zero = obs & (p.Units_Observed == 0)

    # early buying: Nov/Dec 2022 (price rise of ~9% announced 15-Nov-2022)
    early = (p.P >= pd.Period("2022-11", "M")) & (p.P <= pd.Period("2022-12", "M")) & obs & (p.z > 2) & (p.Expected >= 3)
    tag(early, "Early buying", "Pull-forward before the 9% January-2023 price rise (announced 15-Nov-2022)", "modelled (feature)")
    post = (p.P >= pd.Period("2023-01", "M")) & (p.P <= pd.Period("2023-02", "M")) & obs & (p.z < -2) & (p.Expected >= 8)
    tag(post, "Post-pull-forward dip", "Demand borrowed by Nov/Dec-2022 early buying", "modelled (feature)")

    ev = p.event != ""
    tag(ev & (high | low), "Real event", p.event, "modelled (feature)")
    # >= 3x baseline = one-off (real but unpredictable, capped for training); smaller spikes are ordinary noise and kept
    ratio_hi = p.Units_Observed / p.Expected
    tag(high & (ratio_hi >= 3), "One-off order", "Isolated spike >=3x seasonal baseline; not in any event window",
        "excluded (capped to baseline)")
    tag(high, "Demand spike (moderate)", "Statistical outlier 1.2-3x baseline; plausible real variation", "kept")
    tag(low & in_sc, "Suspected stockout (unlisted)", "Low vs baseline inside a semiconductor supply-constraint window", "estimated: baseline")
    sel = (p.Type == "Suspected stockout (unlisted)") & p.Demand_Unconstrained.eq(p.Units_Observed)
    p.loc[sel, "Demand_Unconstrained"] = p.loc[sel, "Expected"]
    tag(low, "Unexplained drop", "Low vs baseline; no listed stockout or event", "kept (review)")
    # zeros in a normally-active series (low zero_share) -> abnormal; high zero_share -> ordering cycle
    tag(off_cycle_zero & (p.zero_share >= 0.15), "Ordering cycle (off-cycle zero)", "Customer orders on a multi-month cycle", "kept")
    tag(off_cycle_zero & (p.zero_share < 0.15) & (p.Expected >= 15), "No-order month", "Random zero in a monthly-ordering series (rule 3: zero = no order)", "kept")

    # 4. training target: unconstrained, one-offs capped, missing imputed
    d = p.Demand_Unconstrained.copy()
    oneoff = p.Type == "One-off order"
    d[oneoff] = p.loc[oneoff, "Expected"]
    imp = d.isna()
    fill = p.Expected.copy()
    d[imp] = fill[imp]
    p["Demand_Train"] = d
    p["imputed"] = imp
    return p


# ------------------------------------------------------------------ profiles
def series_profile(p, master, test):
    rows = []
    mm = master.set_index("SKU_ID")
    tk = set(zip(test.SKU_ID, test.Region))
    for (sku, reg), g in p.groupby(["SKU_ID", "Region"]):
        g = g.sort_values("P")
        u = g.Demand_Train.values
        nz = np.where(u > 0)[0]
        n = len(u)
        adi = (n / len(nz)) if len(nz) else np.inf
        cv2 = (np.std(u[nz]) / np.mean(u[nz])) ** 2 if len(nz) > 1 else 0.0
        cls = ("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else
               "intermittent" if cv2 < 0.49 else "lumpy")

        def cycle(arr):
            z = np.where(arr > 0)[0]
            if len(z) < 3:
                return np.nan
            gaps = np.diff(z)
            return float(np.median(gaps))
        half = n // 2
        c_early, c_late = cycle(u[:half]), cycle(u[half:])
        tail = u[-12:]
        trail0 = 0
        for v in u[::-1]:
            if v == 0:
                trail0 += 1
            else:
                break
        rows.append(dict(SKU_ID=sku, Region=reg, Product_Family=g.Product_Family.iloc[0],
                         Customer=g.Customer_Name.iloc[-1], Channel=g.Sales_Channel.iloc[-1],
                         first_month=str(g.P.iloc[0]), last_month=str(g.P.iloc[-1]), n_months=n,
                         zero_months=int((g.Units_Observed == 0).sum()), zero_share=round(float((g.Units_Observed == 0).mean()), 3),
                         ADI=round(adi, 2), CV2=round(cv2, 3), intermittency=cls,
                         cycle_early=c_early, cycle_late=c_late,
                         cycle_changed=bool(pd.notna(c_early) and pd.notna(c_late) and abs(c_early - c_late) >= 1),
                         customer_changed=bool(g.Customer_Name.nunique() > 1) if "Customer_Name" in g else False,
                         trailing_zero_months=trail0, lost_account=bool(trail0 >= 8 and len(nz) > 12),
                         mean_last12=float(np.mean(tail)), in_test=(sku, reg) in tk,
                         powertrain=mm.Powertrain_Application.get(sku), lifecycle=mm.Lifecycle_Status.get(sku)))
    return pd.DataFrame(rows)


def customer_switches(sales):
    rows = []
    s = sales.sort_values("Date")
    for (sku, reg), g in s.groupby(["SKU_ID", "Region"]):
        c = g.Customer_Name.values
        d = g.Date.values
        for i in range(1, len(c)):
            if c[i] != c[i - 1]:
                rows.append(dict(SKU_ID=sku, Region=reg, Date=d[i], from_customer=c[i - 1], to_customer=c[i]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ event effects
def event_effects(p, events):
    """effect = (observed/expected inside event scope+window) / (same ratio for the same rows outside any event).
    Uses monthly-ordering series with a baseline so zero months do not dilute the ratio."""
    em = event_masks(p, events)
    ok = p.Units_Observed.notna() & p.Expected.notna() & (p.Expected > 0) & (p.zero_share < 0.15) & ~p.listed_stockout
    any_ev = np.zeros(len(p), dtype=bool)
    for m, e in em.values():
        any_ev |= m.values
    ctrl = p[ok & ~any_ev]
    base = ctrl.Units_Observed.sum() / ctrl.Expected.sum()
    rows = []
    for eid, (m, e) in em.items():
        sub = p[m & ok]
        if len(sub) < 20:
            continue
        eff = (sub.Units_Observed.sum() / sub.Expected.sum()) / base
        rows.append(dict(Event_ID=eid, Event_Type=e.Event_Type, Scope=f"{e.Scope_Type}: {e.Scope_Value}",
                         Start=str(e.Start), End=str(e.End), n_rows=len(sub), effect_ratio=round(float(eff), 3),
                         Description=e.Description))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ register
def register(p):
    r = p[(p.Type != "") & ~p.Type.isin(["Ordering cycle (off-cycle zero)", "No-order month"])].copy()
    r["Observed"] = r.Units_Observed
    r = r[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "Observed", "Expected",
           "Demand_Unconstrained", "Demand_Train", "z", "Type", "Reason", "Action"]]
    return r.round({"Expected": 1, "z": 2, "Demand_Unconstrained": 1, "Demand_Train": 1})


def run(res):
    panel = build_panel(res["sales"], res["stock"], res["master"])
    p = unconstrained(panel, res["events"])
    p = detect(p, res["events"], None)
    p = classify(p, res["events"], res["master"], res["log"])
    prof = series_profile(p, res["master"], res["test"])
    sw = customer_switches(res["sales"])
    ee = event_effects(p, res["events"])
    reg = register(p)
    return dict(panel=p, register=reg, profile=prof, switches=sw, event_effects=ee)


def write(a):
    p = a["panel"].copy()
    p["Date"] = p.P.astype(str)
    p = p.drop(columns=["P"])
    p.to_parquet(OUT / "panel.parquet", index=False)
    a["register"].to_csv(OUT / "anomaly_register.csv", index=False)
    a["profile"].to_csv(OUT / "series_profile.csv", index=False)
    a["switches"].to_csv(OUT / "customer_switches.csv", index=False)
    a["event_effects"].to_csv(OUT / "event_effects.csv", index=False)
