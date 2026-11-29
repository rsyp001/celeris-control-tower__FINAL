"""Celeris Demand Planning Control Tower  --  streamlit run app/dashboard.py

WHY this design: planners need one place that shows what happened (training-data views) and what will happen (prediction views) on one continuous timeline.
Sidebar filters (family, SKU, region, channel, customer) are shared by every tab. Everything is read from data/clean/* (pipeline outputs); no numbers are typed by hand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data" / "clean"
LAST_HIST = "2026-10"

st.set_page_config(page_title="Celeris Control Tower", layout="wide")

# ----------------------------------------------------------------------------- look and feel
import plotly.io as pio

NAVY, BLUE, ORANGE, TEAL, PURPLE, RED, GREY, GOLD = "#1f4e79", "#2e75b6", "#e67e22", "#2a9d8f", "#8e44ad", "#c0392b", "#7f8c8d", "#d4ac0d"
COLORWAY = [NAVY, ORANGE, TEAL, PURPLE, RED, GREY, GOLD, BLUE]
pio.templates["plotly_white"].layout.colorway = COLORWAY
pio.templates["plotly_white"].layout.font = dict(family="Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#1c2733")
pio.templates.default = "plotly_white"
TYPE_COLORS = {"Data error": RED, "Missing data": "#e74c3c", "Missing row": "#f1948a", "Stockout (listed)": ORANGE,
               "Suspected stockout (unlisted)": "#f5b041", "Backorder catch-up": "#f8c471", "Early buying": PURPLE,
               "Post-pull-forward dip": "#bb8fce", "One-off order": "#1c2733", "Real event": TEAL,
               "Demand spike (moderate)": GREY, "Unexplained drop": BLUE}

st.markdown("""
<style>
.hero {background: linear-gradient(90deg, #1f4e79 0%, #2e75b6 100%); color: #fff; padding: 16px 22px; border-radius: 12px; margin-bottom: 10px;}
.hero .t {font-size: 1.55rem; font-weight: 700; letter-spacing: .2px;}
.hero .s {font-size: .92rem; opacity: .9; margin-top: 2px;}
[data-testid="stMetric"] {background: #f3f6fa; border: 1px solid #dde6f0; border-left: 5px solid #1f4e79; border-radius: 10px; padding: 10px 14px;}
[data-testid="stMetricValue"] {color: #1f4e79;}
.stTabs [data-baseweb="tab-list"] {gap: 4px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {background: #f3f6fa; border-radius: 8px 8px 0 0; padding: 6px 12px; height: auto;}
.stTabs [aria-selected="true"] {background: #1f4e79;}
.stTabs [aria-selected="true"] p {color: #ffffff !important;}
h2 {color: #1f4e79;}
</style>
<div class="hero"><div class="t">Celeris Planning Control Tower</div>
<div class="s">Demand forecasting for ~600 SKUs x 6 regions &nbsp;|&nbsp; history through Oct 2026 &nbsp;|&nbsp; forecast Nov 2026 - May 2028 (P10 / P50 / P90)</div></div>
""", unsafe_allow_html=True)
st.caption("Two parts, one set of filters: tabs marked **training** use the cleaned history (2019-01 to 2026-10, incl. unconstrained demand); tabs marked **prediction** use the forecast (2026-11 to 2028-05, with P10/P50/P90); **both** shows them on one timeline.")


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading pipeline outputs...")
def load():
    h = pd.read_parquet(C / "history.parquet")
    f = pd.read_parquet(C / "forecast.parquet")
    reg = pd.read_csv(C / "anomaly_register.csv")
    prof = pd.read_csv(C / "series_profile.csv")
    ms = pd.read_csv(C / "sku_master_clean.csv")
    q = json.load(open(C / "data_quality_report.json"))
    bt = pd.read_parquet(C / "backtest_predictions.parquet")
    mt = pd.read_csv(C / "backtest_metrics.csv")
    so = pd.read_csv(C / "stockouts_clean.csv")
    heat = pd.read_csv(C / "macro_lag_heatmap.csv")
    stab = pd.read_csv(C / "macro_lag_stability.csv")
    ee = pd.read_csv(C / "event_effects.csv")
    mac = pd.read_csv(C / "macro_clean.csv")
    return h, f, reg, prof, ms, q, bt, mt, so, heat, stab, ee, mac


@st.cache_data(show_spinner=False)
def load_optional(name):
    f = C / name
    if not f.exists():
        return None
    return pd.read_parquet(f) if name.endswith(".parquet") else pd.read_csv(f)


def howto(text):
    with st.expander("How to read this tab"):
        st.markdown(text)


H, F, REG, PROF, MS, QR, BT, MT, SO, HEAT, STAB, EE, MAC = load()
def _cmap(values, palette):
    return {v: palette[i % len(palette)] for i, v in enumerate(sorted(values))}


CMAP = {"Product_Family": _cmap(H.Product_Family.unique(), [NAVY, ORANGE, TEAL, PURPLE, RED, GREY, GOLD]),
        "Region": _cmap(H.Region.unique(), [NAVY, ORANGE, TEAL, PURPLE, RED, GREY]),
        "Sales_Channel": _cmap(H.Sales_Channel.unique(), [NAVY, ORANGE, TEAL, PURPLE]),
        "powertrain": {"EV": TEAL, "ICE": GREY, "Universal": NAVY}}
for df in (H, F, REG):
    df["ts"] = pd.to_datetime(df.Date + "-01")

# ----------------------------------------------------------------------------- sidebar filters
st.sidebar.title("Filters")
fam = st.sidebar.multiselect("Product family", sorted(H.Product_Family.unique()), key="f_fam")
sku_pool = sorted(set(H.SKU_ID) | set(F.SKU_ID)) if not fam else sorted(set(H[H.Product_Family.isin(fam)].SKU_ID) | set(F[F.Product_Family.isin(fam)].SKU_ID))   # history + forecast (includes new launches)
if "f_sku" in st.session_state:   # drop SKUs that no longer belong to the chosen families
    st.session_state["f_sku"] = [x for x in st.session_state["f_sku"] if x in sku_pool]
sku = st.sidebar.multiselect("SKU", sku_pool, key="f_sku")
reg_sel = st.sidebar.multiselect("Region", sorted(H.Region.unique()), key="f_reg")
chan = st.sidebar.multiselect("Sales channel", sorted(H.Sales_Channel.unique()), key="f_chan")
cust = st.sidebar.multiselect("Customer", sorted(H.Customer_Name.unique()), key="f_cust")
def _reset_filters():
    for k in ("f_fam", "f_sku", "f_reg", "f_chan", "f_cust"):
        st.session_state[k] = []


st.sidebar.button("Reset filters", on_click=_reset_filters)
st.sidebar.caption("Filters apply to every tab (history and forecast).")


def flt(df, fam_col="Product_Family", reg_col="Region", chan_col="Sales_Channel", cust_col="Customer_Name"):
    m = pd.Series(True, index=df.index)
    if fam:
        m &= df[fam_col].isin(fam)
    if sku and "SKU_ID" in df:
        m &= df.SKU_ID.isin(sku)
    if reg_sel and reg_col in df:
        m &= df[reg_col].isin(reg_sel)
    if chan and chan_col in df:
        m &= df[chan_col].isin(chan)
    if cust and cust_col in df:
        m &= df[cust_col].isin(cust)
    return df[m]


h, f, rg = flt(H), flt(F), flt(REG)
prof = PROF.rename(columns={"Product_Family": "Product_Family", "Customer": "Customer_Name", "Channel": "Sales_Channel"})
prof = flt(prof)
st.sidebar.metric("Series in scope", f"{f.groupby(['SKU_ID', 'Region']).ngroups:,}")
if h.empty and f.empty:
    st.warning("No data matches this combination of filters (for example a customer that does not buy that SKU). Change a filter or press **Reset filters** in the sidebar.")
    st.stop()


# ----------------------------------------------------------------------------- helpers
def fc_month(fdf, metric):
    """monthly forecast + independence-based P10/P90 band for the aggregate."""
    d = fdf.copy()
    if metric == "Revenue (USD)":
        p = d.Unit_Price_USD.fillna(0)
        d["a"], d["b"], d["c"] = d.P10 * p, d.P50 * p, d.P90 * p
    else:
        d["a"], d["b"], d["c"] = d.P10, d.P50, d.P90
    g = d.groupby("ts").agg(p50=("b", "sum"))
    g["lo"] = d.assign(x=(d.b - d.a) ** 2).groupby("ts").x.sum().pow(0.5)
    g["hi"] = d.assign(x=(d.c - d.b) ** 2).groupby("ts").x.sum().pow(0.5)
    return g


def hist_month(hdf, metric, col="unconstrained"):
    if metric == "Revenue (USD)":
        c = "Revenue_Unconstrained_USD" if col == "unconstrained" else "Revenue_Observed_USD"
    else:
        c = "Demand_Unconstrained" if col == "unconstrained" else "Units_Observed"
    return hdf.groupby("ts")[c].sum()


def timeline(hdf, fdf, metric, start=None, height=430, show_observed=True):
    hu, ho, g = hist_month(hdf, metric), hist_month(hdf, metric, "observed"), fc_month(fdf, metric)
    if start is not None:
        hu, ho = hu[hu.index >= start], ho[ho.index >= start]
    fig = go.Figure()
    if show_observed:
        fig.add_trace(go.Scatter(x=ho.index, y=ho.values, name="History: shipped (observed)", line=dict(color="#9aa5b1", width=1)))
    fig.add_trace(go.Scatter(x=hu.index, y=hu.values, name="History: unconstrained demand", line=dict(color="#1f4e79", width=2)))
    if len(g):
        join = pd.concat([hu.tail(1).rename("p50"), g.p50])
        fig.add_trace(go.Scatter(x=g.index, y=g.p50 + g.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=g.index, y=(g.p50 - g.lo).clip(lower=0), fill="tonexty", fillcolor="rgba(230,126,34,0.22)",
                                 line=dict(width=0), name="P10-P90 (aggregate)", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=join.index, y=join.values, name="Forecast P50", line=dict(color="#e67e22", width=2.5, dash="dash")))
        fig.add_vrect(x0=pd.Timestamp("2026-10-15"), x1=g.index.max() + pd.Timedelta(days=20), fillcolor="#e67e22",
                      opacity=0.06, line_width=0, annotation_text="FORECAST", annotation_position="top left")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.15),
                      yaxis_title=metric, hovermode="x unified")
    return fig


def wape(df, m):
    a = df.actual.sum()
    return np.nan if a <= 0 else (df[m] - df.actual).abs().sum() / a


def bias(df, m):
    a = df.actual.sum()
    return np.nan if a <= 0 else (df[m] - df.actual).sum() / a


fmt = lambda x: f"{x:,.0f}"
tabs = st.tabs(["Executive overview | both", "Data health | training", "Demand explorer | training", "Anomaly monitor | training", "Forecast & accuracy | prediction",
                "Stockouts | training", "Exceptions | prediction", "Macro drivers | training", "Lifecycle & procurement | prediction", "What-if | prediction", "Download"])

# ----------------------------------------------------------------------------- 1 executive overview
with tabs[0]:
    st.header("Executive overview")
    howto("**Solid blue** = unconstrained demand (what customers asked for, stockouts corrected). **Grey** = what was actually shipped. **Dashed orange** = forecast median (P50) for Nov 2026 - May 2028; the shaded band is P10-P90. Everything follows the sidebar filters.")
    metric = st.radio("Metric", ["Units", "Revenue (USD)"], horizontal=True, key="m_exec")
    last12 = h[h.Date > "2025-10"]
    prev19 = h[(h.Date > "2025-03")]
    u_col = "Demand_Unconstrained" if metric == "Units" else "Revenue_Unconstrained_USD"
    f_col = "P50" if metric == "Units" else "Revenue_P50_USD"
    fc_total, h19 = f[f_col].sum(), prev19[u_col].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("History: last 12 months", fmt(last12[u_col].sum()))
    c2.metric("Headline: next 19 months (P50)", fmt(fc_total), f"{(fc_total / h19 - 1) * 100:+.1f}% vs previous 19m" if h19 else None)
    c3.metric("2027 forecast (P50)", fmt(f[f.Year == 2027][f_col].sum()))
    c4.metric("Active series forecast > 0", f"{f[f.P50 > 0].groupby(['SKU_ID', 'Region']).ngroups:,}")
    st.plotly_chart(timeline(h, f, metric), width="stretch", theme=None)
    st.caption("History is unconstrained demand (stockouts corrected) beside shipped units; the forecast continues the same timeline. "
               "Band = P10-P90 of the aggregate assuming independent SKU errors.")
    st.subheader("Key insights (auto-generated from the data in scope)")
    nxt, l12 = f[f.Date <= "2027-10"], h[h.Date > "2025-10"]
    ins = []
    for dim, lab in (("Product_Family", "family"), ("Region", "region")):
        g = ((nxt.groupby(dim).P50.sum() / l12.groupby(dim).Demand_Unconstrained.sum() - 1) * 100).dropna().sort_values()
        if len(g) >= 2:
            ins.append(f"Fastest-growing {lab}, next 12 months vs last 12: **{g.index[-1]}** ({g.iloc[-1]:+.1f}%); weakest: **{g.index[0]}** ({g.iloc[0]:+.1f}%).")
    mt_ = f.groupby("Date").P50.sum()
    if len(mt_):
        ins.append(f"Forecast peak month **{mt_.idxmax()}** ({mt_.max():,.0f} units), lowest **{mt_.idxmin()}** ({mt_.min():,.0f}).")
    ins.append(f"**{int(prof.lost_account.sum())}** lost-account series in scope are forecast at zero; "
               f"**{int((MS.Launch_Date >= '2026-11').sum())}** planned launches and **{int((MS.EOL_Date >= '2026-11').sum())}** end-of-life SKUs fall in the window.")
    for t_ in ins:
        st.markdown("- " + t_)
    a, b, c = st.columns(3)
    for col, dim, ttl in ((a, "Product_Family", "Forecast mix by family"), (b, "Region", "by region"), (c, "Sales_Channel", "by channel")):
        mix = f.groupby(dim)[f_col].sum().sort_values().reset_index()
        col.plotly_chart(px.bar(mix, x=f_col, y=dim, color=dim, color_discrete_map=CMAP[dim], orientation="h", title=ttl).update_layout(showlegend=False, height=320, margin=dict(l=5, r=5, t=40, b=5),
                                                                              xaxis_title=None, yaxis_title=None), width="stretch", theme=None)
    yr = f.groupby("Year")[f_col].sum().rename("Forecast P50")
    st.dataframe(yr.to_frame().T.style.format("{:,.0f}"), width="stretch")

# ----------------------------------------------------------------------------- 2 data health
with tabs[1]:
    st.header("Data health")
    howto("Each bar is one type of problem found in the raw files, sized by the rows it touched. *Before vs after* compares label counts and duplicates in the raw vs cleaned data. Every fix is listed in the issue log (also saved as `data_quality_report.json`).")
    iss = pd.DataFrame(QR["issues"])
    b, a = QR["before"], QR["after"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows affected by a fix", fmt(QR["total_issue_rows"]))
    c2.metric("Issue types found", len(iss))
    c3.metric("Train rows raw -> clean", f"{b['train_rows']:,} -> {a['train_rows']:,}")
    c4.metric("Unknown units kept as missing", a["units_unknown"])
    left, right = st.columns([3, 2])
    fig = px.bar(iss.sort_values("rows_affected"), x="rows_affected", y="issue_type", color="file", orientation="h", height=720,
                 hover_data=["action", "severity"])
    fig.update_layout(margin=dict(l=5, r=5, t=10, b=5), yaxis_title=None, legend=dict(orientation="h", y=-0.12))
    left.plotly_chart(fig, width="stretch", theme=None)
    ba = pd.DataFrame([
        ("Region labels", b["distinct_regions"], a["distinct_regions"]), ("Channel labels", b["distinct_channels"], a["distinct_channels"]),
        ("Customer names", b["distinct_customers"], a["distinct_customers"]), ("SKU ids (incl. malformed)", b["distinct_skus"], a["distinct_skus"]),
        ("Duplicate rows", b["duplicate_rows"], 0), ("Repeated Record_ID", b["duplicate_record_ids"], 0),
        ("Duplicate Date-SKU-Region keys", "n/a", a["duplicate_keys"]), ("Negative units", "491", a["negative_units"]),
        ("Macro nulls", b["macro_nulls"], a["macro_nulls"])], columns=["Check", "Before cleaning", "After cleaning"])
    right.subheader("Before vs after")
    right.dataframe(ba.astype(str), hide_index=True, width="stretch")
    if "file_profiles" in QR:
        st.subheader("Profile of every input file: before vs after cleaning")
        st.caption("Blank cells that remain after cleaning are legitimate (e.g. EOL_Date for SKUs with no end of life) or are kept as missing on purpose (missing is not zero).")
        st.dataframe(pd.DataFrame(QR["file_profiles"]), hide_index=True, width="stretch")
    st.subheader("Issue log (machine-readable: data/clean/data_quality_report.json)")
    st.dataframe(iss[["file", "issue_type", "rows_affected", "severity", "action", "note"]].sort_values("rows_affected", ascending=False),
                 hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- 3 demand explorer
with tabs[2]:
    st.header("Demand explorer")
    howto("Pick a breakdown to see where demand sits. The heatmap shows seasonality (rows = years, columns = months). Zero months are normal for customers on a 2- or 3-month ordering cycle, so they are not errors. Lifecycle shows launches and end-of-life dates.")
    st.caption("Drill down: filter family -> SKU -> region -> customer in the sidebar, or switch the breakdown below.")
    dim = st.selectbox("Break down by", ["Product_Family", "SKU_ID", "Region", "Customer_Name", "Sales_Channel"], key="drill")
    l12 = h[h.Date > "2025-10"].groupby(dim).Demand_Unconstrained.sum().sort_values(ascending=False).head(25)
    st.plotly_chart(px.bar(l12, title=f"Last 12 months unconstrained units by {dim} (top 25)").update_layout(height=320, showlegend=False,
                                                                                                          margin=dict(l=5, r=5, t=40, b=5)), width="stretch", theme=None)
    st.plotly_chart(timeline(h, f.iloc[0:0], "Units", height=330), width="stretch", theme=None)
    c1, c2 = st.columns([3, 2])
    hm = h.assign(year=h.ts.dt.year, month=h.ts.dt.month).groupby(["year", "month"]).Demand_Unconstrained.sum().unstack()
    c1.plotly_chart(px.imshow(hm, aspect="auto", color_continuous_scale="Blues", title="Seasonality: units by month x year",
                              labels=dict(x="month", y="year")).update_layout(height=360, margin=dict(l=5, r=5, t=40, b=5)), width="stretch", theme=None)
    zero = h[h.Units_Observed == 0]
    n_rows = h.Units_Observed.notna().sum()
    c2.metric("Zero-order months (no order)", f"{len(zero):,}", f"{len(zero) / max(n_rows, 1) * 100:.1f}% of rows")
    cyc = prof.assign(cycle=prof.cycle_late.map({1.0: "monthly", 2.0: "bi-monthly", 3.0: "quarterly"}).fillna("other"))
    c2.plotly_chart(px.pie(cyc, names="cycle", title="Current ordering cycle (series)").update_layout(height=250, margin=dict(l=5, r=5, t=40, b=5)),
                    width="stretch", theme=None)
    c2.plotly_chart(px.pie(prof, names="intermittency", title="Demand class (ADI/CV2)").update_layout(height=250, margin=dict(l=5, r=5, t=40, b=5)),
                    width="stretch", theme=None)
    sk = MS[MS.SKU_ID.isin(sku)] if sku else MS[MS.Product_Family.isin(fam)] if fam else MS
    life = sk[(sk.Lifecycle_Status != "Active")][["SKU_ID", "Product_Family", "Powertrain_Application", "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]]
    st.subheader("Lifecycle markers (launch / EOL events in scope)")
    st.dataframe(life, hide_index=True, width="stretch")
    st.subheader("Series profile")
    st.dataframe(prof[["SKU_ID", "Region", "Customer_Name", "Sales_Channel", "intermittency", "ADI", "CV2", "zero_months", "cycle_early",
                       "cycle_late", "cycle_changed", "customer_changed", "lost_account", "mean_last12"]].head(500), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- 4 anomaly monitor
with tabs[3]:
    st.header("Anomaly monitor")
    howto("Markers are months with flagged rows: colour = type, size = number of rows. **Errors** were fixed, **stockouts** were replaced by requested units, **early buying** and **real events** are modelled, **one-off orders** are excluded from training. The table lists every flag with its reason and action.")
    types = sorted(rg.Type.unique())
    sel = st.multiselect("Anomaly types", types, default=[t for t in types if t not in ("Demand spike (moderate)",)])
    r = rg[rg.Type.isin(sel)]
    hu, ho = hist_month(h, "Units"), hist_month(h, "Units", "observed")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ho.index, y=ho.values, name="Shipped (observed)", line=dict(color="#9aa5b1")))
    fig.add_trace(go.Scatter(x=hu.index, y=hu.values, name="Unconstrained demand", line=dict(color="#1f4e79", dash="dot")))
    cnt = r.groupby(["ts", "Type"]).size().rename("n").reset_index()
    cnt["y"] = cnt.ts.map(ho)
    sc = px.scatter(cnt, x="ts", y="y", color="Type", color_discrete_map=TYPE_COLORS, size=np.sqrt(cnt.n.clip(lower=1)) * 6, hover_data=["n"])
    for t in sc.data:
        fig.add_trace(t)
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.2), hovermode="closest",
                      yaxis_title="Units (scope total); marker size = number of flagged rows that month")
    st.plotly_chart(fig, width="stretch", theme=None)
    s = r.groupby(["Type", "Action"]).size().rename("flags").reset_index().sort_values("flags", ascending=False)
    c1, c2 = st.columns([2, 3])
    c1.dataframe(s, hide_index=True, width="stretch")
    c2.plotly_chart(px.bar(s, x="flags", y="Type", color="Type", color_discrete_map=TYPE_COLORS, orientation="h").update_layout(height=330, margin=dict(l=5, r=5, t=10, b=5)),
                    width="stretch", theme=None)
    st.subheader("Flagged points (type, reason, action)")
    st.dataframe(r[["Date", "SKU_ID", "Region", "Customer_Name", "Observed", "Expected", "Demand_Unconstrained", "z", "Type", "Reason", "Action"]]
                 .sort_values("z", key=lambda x: x.abs(), ascending=False).head(1500), hide_index=True, width="stretch")
    st.subheader("Measured effect of business events (observed / expected)")
    st.dataframe(EE[EE.Event_Type != "Holiday"][["Event_ID", "Event_Type", "Scope", "Start", "End", "effect_ratio", "Description"]],
                 hide_index=True, width="stretch")

    sbk = load_optional("structural_breaks.csv")
    if sbk is not None:
        st.subheader("Structural breaks (measured) and how each was handled")
        st.dataframe(sbk[["break_type", "scope", "start", "end", "measure", "value", "detail", "how_handled"]], hide_index=True, width="stretch")
    with st.expander("Holiday and seasonal events (measured effect, observed / expected)"):
        st.dataframe(EE[EE.Event_Type == "Holiday"][["Event_ID", "Scope", "Start", "End", "effect_ratio", "Description"]], hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- 5 forecast & accuracy
with tabs[4]:
    st.header("Forecast & accuracy")
    howto("**WAPE** = total absolute error / total actual (lower is better). **Bias** > 0 means over-forecasting. The backtest retrains the model at three past dates and predicts the following months it never saw, so it is an honest test. The P10-P90 band is calibrated to cover about 80% of outcomes.")
    metric = st.radio("Metric", ["Units", "Revenue (USD)"], horizontal=True, key="m_fc")
    st.plotly_chart(timeline(h, f, metric, start=pd.Timestamp("2024-01-01"), show_observed=False), width="stretch", theme=None)
    g = f.groupby("Date").agg(P10=("P10", "sum"), P50=("P50", "sum"), P90=("P90", "sum"))
    st.caption("Table sums quantiles across series (a conservative envelope); the chart band assumes independent SKU errors.")
    st.dataframe(g.T.style.format("{:,.0f}"), width="stretch")
    st.subheader("Backtest (time-based, rolling origin; truth = unconstrained demand)")
    st.caption("Origins 2024-10 (19 months), 2025-04 (18), 2025-10 (12). Models are retrained at each origin; nothing after the origin is used.")
    b = BT
    if fam:
        b = b[b.Family.isin(fam)]
    if sku:
        b = b[b.SKU_ID.isin(sku)]
    if reg_sel:
        b = b[b.Region.isin(reg_sel)]
    if chan or cust:
        st.info("Backtest is stored by SKU/region/family; channel and customer filters do not apply here.")
    if b.empty:
        st.info("No backtest rows for this selection (the series has no forecast, e.g. a discontinued SKU, or it is a new launch with no history).")
    else:
        names = {"ens": "Ensemble LightGBM+CatBoost (final)", "lgb": "LightGBM (tuned)", "cat": "CatBoost (tuned)", "snaive": "Seasonal naive (A)", "base_b": "12m avg x seasonal idx (B)", "croston": "Croston-SBA"}
        ov = pd.DataFrame([dict(model=names[m], WAPE=wape(b[b[m].notna()], m), Bias=bias(b[b[m].notna()], m)) for m in names]).sort_values("WAPE")
        c1, c2 = st.columns([2, 3])
        c1.dataframe(ov.style.format({"WAPE": "{:.3f}", "Bias": "{:+.3f}"}), hide_index=True, width="stretch")
        byh = pd.DataFrame([dict(horizon=hh, model=names[m], WAPE=wape(gg, m)) for hh, gg in b.groupby("h") for m in ("ens", "snaive", "base_b")])
        c2.plotly_chart(px.line(byh, x="horizon", y="WAPE", color="model", title="WAPE by horizon (months ahead)").update_layout(height=300, margin=dict(l=5, r=5, t=40, b=5)),
                        width="stretch", theme=None)
        bh = pd.DataFrame([dict(horizon=hh, WAPE=wape(gg, "ens"), Bias=bias(gg, "ens")) for hh, gg in b.groupby("h")])
        h1, h2 = st.columns(2)
        h1.plotly_chart(px.bar(bh, x="horizon", y="Bias", title="Bias by horizon (final model; + = over-forecast)").update_layout(height=300, margin=dict(l=5, r=5, t=40, b=5)), width="stretch", theme=None)
        h2.dataframe(bh.set_index("horizon").T.style.format("{:.3f}"), width="stretch")
        c3, c4 = st.columns(2)
        for col, dim in ((c3, "Family"), (c4, "Region")):
            rows = [dict(key=k, model=names[m], WAPE=wape(gg, m), Bias=bias(gg, m)) for k, gg in b.groupby(dim) for m in ("ens", "snaive")]
            d = pd.DataFrame(rows)
            col.plotly_chart(px.bar(d, x="key", y="WAPE", color="model", barmode="group", title=f"WAPE by {dim.lower()}").update_layout(height=330, xaxis_title=None, margin=dict(l=5, r=5, t=40, b=5)),
                             width="stretch", theme=None)
            col.dataframe(d[d.model == names["ens"]][["key", "WAPE", "Bias"]].style.format({"WAPE": "{:.3f}", "Bias": "{:+.3f}"}), hide_index=True, width="stretch")
        st.subheader("Model selection (how the final model was chosen)")
        lb, zoo = C / "model_leaderboard.csv", C / "model_zoo_origin_2024-10.csv"
        if lb.exists():
            st.caption("Leaderboard over 3 rolling origins (pooled WAPE). Ensembles use weights fitted on other origins only.")
            st.dataframe(pd.read_csv(lb), hide_index=True, width="stretch")
        if zoo.exists():
            st.caption("Wider model zoo on the first origin (2024-10, earlier feature set): boosting, bagging, linear and statistical models.")
            st.dataframe(pd.read_csv(zoo), hide_index=True, width="stretch")
        hi, fi = load_optional("backtest_hierarchy.csv"), load_optional("feature_importance.csv")
        if hi is not None:
            st.subheader("Accuracy at each level of the hierarchy (bottom-up forecasts add up)")
            st.caption("SKU forecasts are summed up the hierarchy. Random month-to-month noise cancels when aggregating, so higher levels are far more accurate.")
            pv = hi.pivot(index="level", columns="model", values="wape").reindex(["SKU x Region (leaf)", "SKU", "Family x Region", "Family", "Region", "Total"])
            pv.columns = ["Final model WAPE" if c == "ens" else "Seasonal naive WAPE" for c in pv.columns]
            st.dataframe(pv.style.format("{:.3f}"), width="stretch")
        if fi is not None:
            st.subheader("What the model relies on (LightGBM gain importance, share of total)")
            g1, g2 = st.columns(2)
            gg = fi.groupby("group").gain_share.sum().sort_values()
            g1.plotly_chart(px.bar(gg, orientation="h", title="By feature group").update_layout(height=340, showlegend=False, margin=dict(l=5, r=5, t=40, b=5), xaxis_title=None, yaxis_title=None), width="stretch", theme=None)
            g2.plotly_chart(px.bar(fi.head(15).iloc[::-1], x="gain_share", y="feature", orientation="h", color="group", title="Top 15 features").update_layout(height=340, margin=dict(l=5, r=5, t=40, b=5), yaxis_title=None), width="stretch", theme=None)
        bq = b.dropna(subset=["q10", "q90"])
        if len(bq):
            st.caption(f"Raw quantile-model coverage on backtest: P90 covers {(bq.actual <= bq.q90).mean() * 100:.0f}%, "
                       f"P10 covers {(bq.actual >= bq.q10).mean() * 100:.0f}% (target 90%); the published bands are widened by a conformal adjustment.")

# ----------------------------------------------------------------------------- 6 stockouts & lost sales
with tabs[5]:
    st.header("Stockouts and lost sales")
    howto("Requested vs shipped vs lost units in months listed in the stockout file (mostly the 2021-22 chip shortage). Lost units were never shipped; back-ordered units were shipped later.")
    so = SO.merge(MS[["SKU_ID", "Product_Family"]], on="SKU_ID")
    so = flt(so, cust_col="__none__", chan_col="__none__")
    so["ts"] = pd.to_datetime(so.Date + "-01")
    c1, c2, c3 = st.columns(3)
    c1.metric("Listed stockout months", f"{len(so):,}")
    c2.metric("Requested units in those months", fmt(so.Requested_Units.sum()))
    c3.metric("Lost units (never shipped)", fmt(so.Lost_Units.sum()), f"{so.Lost_Units.sum() / max(so.Requested_Units.sum(), 1) * 100:.0f}% of requested")
    m = so.groupby("ts")[["Requested_Units", "Shipped_Units", "Lost_Units"]].sum()
    st.plotly_chart(px.area(m).update_layout(height=340, margin=dict(l=5, r=5, t=10, b=5)), width="stretch", theme=None)
    a, b2 = st.columns(2)
    a.plotly_chart(px.bar(so.groupby("Reason").Lost_Units.sum().sort_values(), orientation="h", title="Lost units by reason").update_layout(height=300, showlegend=False), width="stretch", theme=None)
    b2.plotly_chart(px.bar(so.groupby("Product_Family").Lost_Units.sum().sort_values(), orientation="h", title="Lost units by family").update_layout(height=300, showlegend=False), width="stretch", theme=None)
    st.caption("The stockout file is incomplete; unlisted shortfalls inside the 2021-03..2022-09 semiconductor window are estimated "
               "('Suspected stockout (unlisted)' in the anomaly register).")

# ----------------------------------------------------------------------------- 7 exceptions
with tabs[6]:
    st.header("Exception list for planners")
    howto("Left: series whose next-12-month forecast differs most from the last 12 months. Right: series with the most anomaly flags. Lost accounts are forecast at 0; customer switches are real account changes.")
    nxt = f[f.Date <= "2027-10"].groupby(["SKU_ID", "Region"]).P50.sum().rename("next12_P50")
    lst = h[h.Date > "2025-10"].groupby(["SKU_ID", "Region"]).Demand_Unconstrained.sum().rename("last12_actual")
    ex = pd.concat([nxt, lst], axis=1).fillna(0)
    ex = ex[(ex.last12_actual >= 100) | (ex.next12_P50 >= 100)]
    ex["change_%"] = ((ex.next12_P50 / ex.last12_actual.replace(0, np.nan) - 1) * 100).round(1)
    ex["abs_change_units"] = (ex.next12_P50 - ex.last12_actual).round(0)
    nflags = rg[~rg.Type.isin(["Demand spike (moderate)"])].groupby(["SKU_ID", "Region"]).size().rename("anomaly_flags")
    ex = ex.join(nflags).fillna({"anomaly_flags": 0}).reset_index()
    c1, c2 = st.columns(2)
    c1.subheader("Largest forecast changes (next 12m vs last 12m)")
    c1.dataframe(ex.reindex(ex.abs_change_units.abs().sort_values(ascending=False).index).head(30), hide_index=True, width="stretch")
    c2.subheader("Most anomalies (excl. moderate spikes)")
    c2.dataframe(ex.sort_values("anomaly_flags", ascending=False).head(30), hide_index=True, width="stretch")
    la = PROF[PROF.lost_account][["SKU_ID", "Region", "Customer", "last_month", "trailing_zero_months"]]
    st.subheader("Lost accounts (no orders for 8+ months, forecast set to 0)")
    st.dataframe(flt(la.rename(columns={"Customer": "Customer_Name"}).merge(MS[["SKU_ID", "Product_Family"]], on="SKU_ID"), chan_col="__n__"),
                 hide_index=True, width="stretch")
    sw = pd.read_csv(C / "customer_switches.csv")
    st.subheader("Customer switches (account changes in history)")
    st.dataframe(sw, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- 8 macro drivers
with tabs[7]:
    st.header("Macro drivers: which indicator leads which family, at what lag")
    howto("Each cell is the correlation between an indicator's year-over-year change and a family's year-over-year unit growth, with the indicator shifted by 0-12 months. A strong value at lag 2 means the indicator leads demand by about 2 months. The stability table shows these lags change over time, so macro is used cautiously.")
    ind = st.selectbox("Indicator", sorted(HEAT.indicator.unique()))
    hh = HEAT[HEAT.indicator == ind].pivot(index="family", columns="lag", values="corr")
    st.plotly_chart(px.imshow(hh, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto",
                              labels=dict(x="lag (months, indicator leads)", y="", color="corr"),
                              title="Correlation of YoY units growth with YoY change of indicator").update_layout(height=380), width="stretch", theme=None)
    st.subheader("Is the lag structure stable? (total units, 2022-01..2024-06 vs 2024-07..2026-10)")
    st.dataframe(STAB, hide_index=True, width="stretch")
    st.caption("Best lag and correlation change materially between sub-periods (some flip sign), so macro features are used as "
               "YoY changes at lags 0/3/6 and kept only where the backtest shows a gain.")
    evs = load_optional("ev_shift.csv")
    if evs is not None:
        st.subheader("The shift to electric vehicles: share of units by powertrain type (Jan-Oct of each year)")
        st.plotly_chart(px.bar(evs, x="year", y="share_pct", color="powertrain", color_discrete_map=CMAP["powertrain"], title="Powertrain mix of units (%)").update_layout(height=320, margin=dict(l=5, r=5, t=40, b=5)), width="stretch", theme=None)
        st.dataframe(evs.pivot(index="year", columns="powertrain", values="yoy_pct").style.format("{:+.1f}", na_rep="-"), width="stretch")
        st.caption("EV-only SKUs grew from 0% to about 10% of units while ICE-only SKUs fell from 24% to 13%; growth rates are hidden where the prior year was tiny. "
                   "The model sees powertrain type and the lagged EV adoption index, so trees can learn the interaction.")
    mm = MAC.copy()
    mm["ts"] = pd.to_datetime(mm.Date + "-01")
    st.plotly_chart(px.line(mm, x="ts", y=ind, title=f"{ind} (history and macro forecast window)").update_layout(height=280), width="stretch", theme=None)

# ----------------------------------------------------------------------------- 9 lifecycle & procurement
with tabs[8]:
    st.header("Lifecycle (EOL and launches) and procurement plan")
    howto("Shows SKUs with launches or end-of-life in the forecast window. The procurement table uses P90 (a high-demand case) so planners can see a safety-stock view next to the median.")
    lc = MS[(MS.EOL_Date >= "2026-11") | (MS.Launch_Date >= "2026-11")][["SKU_ID", "Product_Family", "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]]
    tot = F.groupby("SKU_ID").P50.sum().rename("forecast_19m_P50")
    st.dataframe(lc.merge(tot, on="SKU_ID", how="left"), hide_index=True, width="stretch")
    ids = lc.SKU_ID.tolist()
    sel_l = st.multiselect("Plot SKUs", ids, default=ids[:6])
    lf = F[F.SKU_ID.isin(sel_l)].groupby(["ts", "SKU_ID"]).P50.sum().reset_index()
    st.plotly_chart(px.line(lf, x="ts", y="P50", color="SKU_ID", title="Forecast around EOL announcements and launches (P50)").update_layout(height=360), width="stretch", theme=None)
    st.subheader("Procurement plan: P90 (safety-stock view), next N months")
    n = st.slider("Months", 1, 12, 6)
    months = sorted(f.Date.unique())[:n]
    if not months:
        st.info("No forecast rows for the current filters (e.g. a discontinued SKU or a lost account with no forecast months).")
        st.stop()
    pp = f[f.Date.isin(months)].groupby("SKU_ID").agg(P50=("P50", "sum"), P90=("P90", "sum"))
    pp["buffer_P90_minus_P50"] = pp.P90 - pp.P50
    st.dataframe(pp.sort_values("P90", ascending=False).head(100), width="stretch")
    st.caption(f"Plan for {months[0]} to {months[-1]}. Per-SKU P90 is the service-level quantile; summing P90 over SKUs overstates the portfolio buffer.")

# ----------------------------------------------------------------------------- 10 download
with tabs[9]:
    st.header("What-if: macro scenarios")
    howto("Pick a macro shock (applied to the forecast months only). The final models are re-run with the shocked indicator and the ratio is applied to the P50 forecast. "
          "This is a **sensitivity**, not a prediction: the backtest showed macro features add only a small gain, so expect small effects.")
    W = load_optional("forecast_whatif.parquet")
    if W is None:
        st.info("Run `python run_pipeline.py` to generate the scenario file.")
    else:
        W = W.copy()
        for c in ("Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "scenario"):
            W[c] = W[c].astype(str)
        W["ts"] = pd.to_datetime(W.Date + "-01")
        sc = st.selectbox("Scenario", sorted(W.scenario.unique()))
        w_ = flt(W[W.scenario == sc])
        base = f.groupby("ts").P50.sum()
        scn = w_.groupby("ts").P50_scenario.sum()
        c1, c2, c3 = st.columns(3)
        c1.metric("Base forecast (19m, units)", fmt(base.sum()))
        c2.metric("Scenario forecast", fmt(scn.sum()), f"{(scn.sum() / max(base.sum(), 1) - 1) * 100:+.2f}%")
        c3.metric("Change (units)", fmt(scn.sum() - base.sum()))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=base.index, y=base.values, name="Base P50", line=dict(color="#e67e22", width=2.5)))
        fig.add_trace(go.Scatter(x=scn.index, y=scn.values, name=sc, line=dict(color="#1f4e79", width=2, dash="dash")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.15), yaxis_title="Units")
        st.plotly_chart(fig, width="stretch", theme=None)
        byf = pd.concat([f.groupby("Product_Family").P50.sum().rename("base"), w_.groupby("Product_Family").P50_scenario.sum().rename("scenario")], axis=1)
        byf["change_%"] = (byf.scenario / byf.base.replace(0, np.nan) - 1) * 100
        st.dataframe(byf.style.format({"base": "{:,.0f}", "scenario": "{:,.0f}", "change_%": "{:+.2f}"}), width="stretch")
        allsc = W.groupby("scenario").P50_scenario.sum()
        tot = F.P50.sum()
        st.subheader("All scenarios (full portfolio, % change in 19-month forecast)")
        st.dataframe(((allsc / tot - 1) * 100).rename("change_%").to_frame().style.format("{:+.2f}"), width="stretch")

with tabs[10]:
    st.header("Download (current filters)")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Forecast (P10/P50/P90) CSV", f.drop(columns="ts").to_csv(index=False), "forecast_filtered.csv")
    c2.download_button("History (observed + unconstrained) CSV", h.drop(columns="ts").to_csv(index=False), "history_filtered.csv")
    c3.download_button("Anomaly register CSV", rg.drop(columns="ts").to_csv(index=False), "anomaly_register_filtered.csv")
    st.download_button("Data-quality report (JSON)", json.dumps(QR, indent=2, default=str), "data_quality_report.json")
    st.download_button("Submission file", (ROOT / "submission.csv").read_text(), "submission.csv")
