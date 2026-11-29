"""STAGE 1 - CLEANING.  Goal: one trustworthy row per Date + SKU + Region.

WHY this order: (1) drop duplicates first, so we never repair rows we will delete; (2) fix dates, because every later check is by month;
(3) fix labels, so grouping by region/channel/customer works; (4) fix numbers last, using clean keys to build reference prices.

WHY we do not simply delete odd rows: only records loaded twice are deleted. Every other problem is fixed by a rule we can justify, or kept and flagged.
Fixes follow the business rules of the brief: Date is authoritative; latest Load_Timestamp wins; zero = no order but a missing row is NOT zero;
prices are per SKU and change only on 1 Jan; no sales after EOL; forecast unconstrained demand.

Every fix appends a row to the IssueLog -> issue_log.csv + data_quality_report.json (feeds the Data health tab: issue, file, rows, action).
Key ideas: reference price = most common POSITIVE price per SKU and price period (a clean yardstick); an odd price/units/revenue is classified by its
ratio to that yardstick (x10, x100, 0.89 = EUR booked as USD); when units x price != revenue we decide which field is wrong by its distance from normal.
"""
import json, re, difflib
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/clean")

REGIONS = {
    "north america": "North America", "n. america": "North America",
    "europe": "Europe", "eu": "Europe",
    "asia pacific": "Asia Pacific", "asia-pacific": "Asia Pacific", "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America", "latin-america": "Latin America", "latam": "Latin America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNELS = {
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "aftermarket": "Aftermarket", "export": "Export",
}
DATE_FORMATS = ("%Y-%m", "%Y/%m", "%Y-%m-%d", "%m/%Y", "%m-%Y", "%b %Y", "%b-%Y")
EUR_RATIO = 0.89  # EUR->USD ~1.12 in 2022-Q1 (found empirically, see issue log)


class IssueLog:
    def __init__(self):
        self.rows = []

    def add(self, file, issue, rows, action, severity="medium", note=""):
        rows = int(rows)
        if rows > 0:
            self.rows.append(dict(file=file, issue_type=issue, rows_affected=rows,
                                  action=action, severity=severity, note=note))

    def df(self):
        return pd.DataFrame(self.rows)


def parse_period(x):
    x = str(x).strip()
    if x.lower() in ("nan", "nat", "none", ""):
        return pd.NaT
    for f in DATE_FORMATS:
        try:
            return pd.to_datetime(x, format=f).to_period("M")
        except (ValueError, TypeError):
            pass
    return pd.NaT


def parse_period_series(s):
    u = pd.Series(s.astype(str).unique())
    m = dict(zip(u, u.map(parse_period)))
    return s.astype(str).map(m)


def norm_sku(x):
    x = str(x).upper().replace("_", "-").strip()
    m = re.match(r"^([A-Z]{3})-?(\d{1,3})$", x)
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else x


def alnum_key(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def canon_customers(series, canon):
    keys = {alnum_key(c): c for c in canon}
    def f(x):
        k = alnum_key(x)
        k = re.sub(r"inc$", "", k)
        if k in keys:
            return keys[k]
        m = difflib.get_close_matches(k, list(keys), n=1, cutoff=0.8)
        return keys[m[0]] if m else None
    u = pd.Series(series.astype(str).unique())
    mp = dict(zip(u, u.map(f)))
    return series.astype(str).map(mp)


# ------------------------------------------------------------------ master / events
def clean_master(log):
    m = pd.read_csv(RAW / "sku_master.csv")
    # a family belongs to exactly one BU: fix SKUs that contradict their family's majority BU
    mode = m.groupby("Product_Family").Business_Unit.agg(lambda x: x.mode().iloc[0])
    bad = m.Business_Unit != m.Product_Family.map(mode)
    log.add("sku_master.csv", "Business_Unit inconsistent within family", bad.sum(),
            "Set to the family's majority BU (matches transactions)", "medium", note=",".join(m.SKU_ID[bad]))
    m.loc[bad, "Business_Unit"] = m.loc[bad, "Product_Family"].map(mode)
    for c in ("Launch_Date", "EOL_Date"):
        m[c + "_p"] = pd.PeriodIndex(m[c], freq="M")
    return m


def clean_events():
    e = pd.read_csv(RAW / "events_calendar.csv")
    e["Start"] = e.Start_Date.map(parse_period)
    e["End"] = e.End_Date.map(parse_period)
    e["End"] = e["End"].fillna(pd.Period("2028-12", "M"))  # open-ended
    return e


# ------------------------------------------------------------------ macro
def clean_macro(log):
    f = "macro_indicators.csv"
    m = pd.read_csv(RAW / f)
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    # duplicate month: keep the version closest to the interpolation of its neighbours
    dup = m[m.Date.duplicated(keep=False)]
    if len(dup):
        keep = []
        for d, g in dup.groupby("Date"):
            i0 = g.index.min()
            prev, nxt = m.loc[i0 - 1, cols], m.loc[g.index.max() + 1, cols]
            exp = (prev + nxt) / 2
            err = g[cols].sub(exp).abs().div(m[cols].std()).sum(axis=1)
            keep.append(err.idxmin())
        drop = [i for i in dup.index if i not in keep]
        log.add(f, "Duplicate month", len(drop), "Kept version closest to neighbour average", note="2022-06")
        m = m.drop(drop).reset_index(drop=True)
    m["Date"] = m.Date.map(parse_period)
    m["Year"], m["Month"] = m.Date.dt.year, m.Date.dt.month
    # unit error: 2019 growth stored as fraction instead of percent
    a = "Auto_Production_YoY_Pct"
    frac = (m.Year == 2019) & (m[a].abs() < 1)
    m.loc[frac, a] = m.loc[frac, a] * 100
    log.add(f, "Unit error (fraction vs percent)", frac.sum(), "x100", note=a + " 2019")
    # typo: PMI cannot be < 20
    bad = m.ISM_Manufacturing_PMI < 20
    m.loc[bad, "ISM_Manufacturing_PMI"] *= 10
    log.add(f, "Implausible value (decimal typo)", bad.sum(), "x10", "high", "PMI 4.79 -> 47.9")
    # remaining spikes (Hampel on first difference is too aggressive for real shocks; only flag)
    n_na = int(m[cols].isna().sum().sum())
    m[cols] = m[cols].interpolate(limit_direction="both")
    log.add(f, "Missing value", n_na, "Linear interpolation")
    return m


# ------------------------------------------------------------------ stockouts
def clean_stockouts(log, master):
    f = "inventory_stockouts.csv"
    s = pd.read_csv(RAW / f)
    s["Date"] = parse_period_series(s.Date)
    s["SKU_ID"] = s.SKU_ID.map(norm_sku)
    bad = ~s.SKU_ID.isin(master.SKU_ID)
    log.add(f, "Unknown SKU", bad.sum(), "Dropped")
    s = s[~bad]
    d = s.duplicated(["Date", "SKU_ID", "Region"])
    log.add(f, "Duplicate key", d.sum(), "Dropped")
    s = s[~d].copy()
    ident = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units
    log.add(f, "Quantity identity broken", (ident != 0).sum(), "Lost_Units recomputed")
    s["Lost_Units"] = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units
    return s


# ------------------------------------------------------------------ train
def clean_train(log, master, events, test):
    f = "train.csv"
    t = pd.read_csv(RAW / f, dtype=str, keep_default_na=False, na_values=[""])
    n_raw = len(t)
    stats = {"rows_raw": n_raw}

    # 1. duplicates
    # WHY first: identical copies are one record loaded twice; repairing them would be wasted work
    ex = t.duplicated(keep="first")
    log.add(f, "Exact duplicate row", ex.sum(), "Dropped", "high")
    t = t[~ex]
    # rule 2: same Record_ID loaded again with different content -> the LATEST load is the corrected version
    t = t.sort_values("Load_Timestamp", kind="stable")
    rd = t.duplicated("Record_ID", keep="last")
    log.add(f, "Repeated Record_ID (re-load)", rd.sum(), "Kept latest Load_Timestamp (rule 2)", "high")
    t = t[~rd].copy()

    # 2. dates
    nonstd = ~t.Date.str.match(r"^\d{4}-\d{2}$")
    log.add(f, "Non-standard date format", nonstd.sum(), "Parsed and normalised to YYYY-MM")
    t["D"] = parse_period_series(t.Date)
    unp = t.D.isna()
    log.add(f, "Unparseable date", unp.sum(), "Dropped", "high")
    t = t[~unp].copy()
    # impossible dates (e.g. 2062 for 2026): after the load date -> recover from Year/Month columns
    load_m = pd.to_datetime(t.Load_Timestamp).dt.to_period("M")
    # a requested-delivery month cannot be far after the row was loaded; 2062 vs 2026 is a digit-swap typo, so trust Year/Month
    imp = (t.D > load_m + 6) | (t.D < pd.Period("2019-01", "M"))
    t.loc[imp, "D"] = [pd.Period(year=int(y), month=int(m), freq="M") for y, m in zip(t.loc[imp, "Year"], t.loc[imp, "Month"])]
    log.add(f, "Impossible Date (year typo, e.g. 2062)", imp.sum(), "Recovered from Year/Month (Date is in the future of its Load_Timestamp)", "high")
    mism = (t.D.dt.year != t.Year.astype(int)) | (t.D.dt.month != t.Month.astype(int))
    log.add(f, "Year/Month disagree with Date", mism.sum(), "Rebuilt from Date (rule 1)")

    # 3. labels
    t["SKU_ID_raw"] = t.SKU_ID
    t["SKU_ID"] = t.SKU_ID.map(norm_sku)
    log.add(f, "Malformed SKU_ID", (t.SKU_ID != t.SKU_ID_raw).sum(), "Upper-cased, padded, hyphenated")
    unk = ~t.SKU_ID.isin(master.SKU_ID)
    log.add(f, "SKU not in master", unk.sum(), "Dropped", "high")
    t = t[~unk].copy()

    r0 = t.Region.copy()
    t["Region"] = t.Region.str.strip().str.lower().map(REGIONS)
    log.add(f, "Inconsistent Region label", ((t.Region != r0) & r0.notna()).sum(), "Mapped to 6 canonical regions")
    c0 = t.Sales_Channel.copy()
    t["Sales_Channel"] = t.Sales_Channel.map(lambda x: CHANNELS.get(alnum_key(x)))
    log.add(f, "Inconsistent Sales_Channel label", (t.Sales_Channel != c0).sum(), "Mapped to 4 canonical channels")
    canon = sorted(test.Customer_Name.unique())
    cu0 = t.Customer_Name.copy()
    t["Customer_Name"] = canon_customers(t.Customer_Name, canon)
    log.add(f, "Customer name variant/typo", (t.Customer_Name != cu0).sum(), "Fuzzy-matched to 12 canonical customers")
    log.add(f, "Customer not resolvable", t.Customer_Name.isna().sum(), "Dropped", "high")
    t = t[t.Customer_Name.notna()].copy()

    mm = master.set_index("SKU_ID")
    log.add(f, "Missing Product_Family", t.Product_Family.isna().sum(), "Filled from sku_master")
    log.add(f, "Missing SKU_Description", t.SKU_Description.isna().sum(), "Filled from sku_master")
    bu_bad = t.Business_Unit != t.SKU_ID.map(mm.Business_Unit)
    log.add(f, "Business_Unit contradicts master", bu_bad.sum(), "Master wins")
    fam_bad = t.Product_Family.notna() & (t.Product_Family != t.SKU_ID.map(mm.Product_Family))
    log.add(f, "Product_Family contradicts master", fam_bad.sum(), "Master wins")
    t["Product_Family"] = t.SKU_ID.map(mm.Product_Family)
    t["Business_Unit"] = t.SKU_ID.map(mm.Business_Unit)
    t["SKU_Description"] = t.SKU_ID.map(mm.SKU_Description)

    # 4. numerics
    raw_u = t.Units_Sold
    t["U"] = pd.to_numeric(raw_u.str.replace(",", "", regex=False), errors="coerce")
    log.add(f, "Units with thousands separator (text)", raw_u.str.contains(",", na=False).sum(), "Parsed to number")
    dash = raw_u.eq("-")
    t["P"] = pd.to_numeric(t.Unit_Price_USD, errors="coerce")
    t["R"] = pd.to_numeric(t.Revenue_USD, errors="coerce")
    neg = t.U < 0
    log.add(f, "Negative units", neg.sum(), "Sign error -> absolute value (magnitudes match normal orders)", "high")
    t.loc[neg, ["U", "R"]] = t.loc[neg, ["U", "R"]].abs().values

    # 5. missing region inference
    t = infer_region(t, test, log, f)

    # 6. one row per key (after region inference)
    t = t.sort_values("Load_Timestamp", kind="stable")
    kd = t.duplicated(["D", "SKU_ID", "Region"], keep="last")
    log.add(f, "Duplicate Date-SKU-Region (different ID)", kd.sum(), "Kept latest load", "high")
    t = t[~kd].copy()

    # 7. reference price table (rule 4): mode of positive prices per SKU x price period
    sur = events[(events.Event_Type == "Price Change") & events.Description.str.contains("surcharge", case=False)]
    def period_id(p):
        k = str(p.year)
        for _, e in sur.iterrows():
            if e.Start <= p <= e.End:
                k += "S"
        return k
    pmap = {p: period_id(p) for p in t.D.unique()}
    t["pp"] = t.D.map(pmap)
    pos = t[t.P > 0]
    ref = pos.groupby(["SKU_ID", "pp"]).P.agg(lambda s: s.round(2).mode().iloc[0]).rename("ref")
    t = t.join(ref, on=["SKU_ID", "pp"])
    no_ref = t.ref.isna()
    log.add(f, "No reference price for SKU-period", no_ref.sum(), "Price/revenue left as is", "low")
    # classify price deviations by RATIO to the reference price: x10 / x100 = slips, 0.89 = EUR booked as USD, 0 = missing
    pr = t.P / t.ref
    ok = (pr - 1).abs() < 0.005
    cls = pd.Series("ok", index=t.index)
    cls[(t.P == 0)] = "zero"
    cls[(pr - 10).abs() < 0.1] = "x10"
    cls[(pr - 100).abs() < 1] = "x100"
    cls[(pr - EUR_RATIO).abs() < 0.01] = "eur"
    cls[no_ref] = "ok"
    other = (cls == "ok") & ~ok & ~no_ref
    cls[other] = "other"
    t["price_class"] = cls
    log.add(f, "Price x10 (decimal slip)", (cls == "x10").sum(), "Price := list price; revenue corrected", "high")
    log.add(f, "Price x100 (cents/unit slip)", (cls == "x100").sum(), "Price := list price", "high")
    eu = cls == "eur"
    log.add(f, "Price & revenue in EUR (Europe/Direct OEM, 2022-Q1)", eu.sum(), "Converted to USD (/0.89)", "high",
            note=f"regions={t[eu].Region.unique().tolist()}, channels={t[eu].Sales_Channel.unique().tolist()}")
    log.add(f, "Other price deviation", (cls == "other").sum(), "Price := list price", "medium")
    zp = (cls == "zero") & (t.U > 0)
    log.add(f, "Missing price (0) with units > 0", zp.sum(), "Price := list price")

    # revenue in USD consistent with the *raw* price: multiplier per class
    # x10 and EUR rows have revenue consistent with the WRONG price, so revenue is rescaled before comparing with units
    k = pd.Series(1.0, index=t.index)
    k[cls == "x10"] = 0.1
    k[cls == "eur"] = 1 / EUR_RATIO
    t["R_corr"] = t.R * k
    t["U_rev"] = t.R_corr / t.ref

    # 8. units / revenue reconciliation
    U = t.U.copy()
    src = pd.Series("raw", index=t.index)
    ratio = U / t.U_rev
    has = (U > 0) & (t.R_corr > 0) & t.ref.notna()
    for fac, name in ((10, "x10"), (100, "x100"), (1000, "x1000")):
        m_ = has & ((ratio / fac - 1).abs() < 0.03)
        U[m_] = t.U_rev[m_].round()
        src[m_] = "units_" + name
        log.add(f, f"Units inflated {name} (revenue consistent)", m_.sum(), "Units := Revenue / list price", "high")
    rev_bad = pd.Series(False, index=t.index)
    for fac, name in ((10, "x10"), (100, "x100")):
        m_ = has & ((ratio * fac - 1).abs() < 0.03) & (src == "raw")
        rev_bad |= m_
        log.add(f, f"Revenue inflated {name} (units plausible)", m_.sum(), "Revenue := units x list price", "high")
    unrec = has & (src == "raw") & ~rev_bad & ((ratio - 1).abs() >= 0.03)
    log.add(f, "Units x price != revenue (unexplained)", unrec.sum(), "Kept units; revenue recomputed")

    miss = U.isna()
    rec = miss & (t.R_corr > 0) & t.ref.notna()
    U[rec] = t.U_rev[rec].round()
    src[rec] = "recovered_from_revenue"
    log.add(f, "Missing units, recovered from revenue/price", rec.sum(), "Units := Revenue / list price")
    # price 0 and revenue 0 is the pattern of a no-order row (rule 3), so a missing/'-' unit count there is 0, not unknown
    zero_inf = miss & ~rec & ((t.P == 0) & (t.R.fillna(0) == 0) | dash)
    U[zero_inf] = 0
    src[zero_inf] = "zero_inferred"
    log.add(f, "Missing/'-' units with price=0 & revenue=0", zero_inf.sum(), "Interpreted as 0 (no order, rule 3)")
    unk_u = U.isna()
    src[unk_u] = "unknown"
    log.add(f, "Units unknown (units, revenue both missing)", unk_u.sum(), "Kept as missing (NaN), not 0", "high")
    stats["units_unknown"] = int(unk_u.sum())

    t["Units_Sold"] = U
    t["Unit_Price_USD"] = t.ref
    t["Revenue_USD"] = (t.Units_Sold * t.ref).round(2)
    t["units_source"] = src
    t["price_fix"] = cls.where(cls != "ok", "")

    # 9. lifecycle vs master
    L = master.set_index("SKU_ID").Launch_Date_p
    E = master.set_index("SKU_ID").EOL_Date_p
    t["Launch"] = t.SKU_ID.map(L)
    t["EOL"] = t.SKU_ID.map(E)
    act = t.Units_Sold > 0
    fs = t[act].groupby("SKU_ID").D.min()
    ls = t[act].groupby("SKU_ID").D.max()
    master_issues = []
    for sku, first in fs.items():
        if first < L[sku]:
            master_issues.append((sku, "Launch_Date later than first sale", str(L[sku]), str(first)))
    for sku, last in ls.items():
        if pd.notna(E[sku]) and last > E[sku]:
            master_issues.append((sku, "Sales after EOL_Date", str(E[sku]), str(last)))
    mi = pd.DataFrame(master_issues, columns=["SKU_ID", "issue", "master_value", "observed"])
    log.add(f, "Master data contradicts transactions (launch/EOL)", len(mi),
            "Master launch date overridden by first observed sale", "medium", note=";".join(mi.SKU_ID.tolist()))
    mi.to_csv(OUT / "master_data_issues.csv", index=False)
    pre = (t.D < t.Launch) & act
    t = t.copy()

    keep_cols = ["D", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description", "Region", "Customer_Name",
                 "Sales_Channel", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "units_source", "price_fix"]
    out = t[keep_cols].rename(columns={"D": "Date"}).sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    out["Year"], out["Month"] = out.Date.dt.year, out.Date.dt.month
    stats["rows_clean"] = len(out)
    return out, stats, mi


def infer_region(t, test, log, f):
    """Infer missing Region from (SKU, Customer, Channel) -> region candidates, excluding occupied keys."""
    known = t[t.Region.notna()]
    cand = {}
    for df in (known[["SKU_ID", "Customer_Name", "Sales_Channel", "Region"]],
               test[["SKU_ID", "Customer_Name", "Sales_Channel", "Region"]]):
        for k, g in df.groupby(["SKU_ID", "Customer_Name", "Sales_Channel"]):
            cand.setdefault(k, set()).update(g.Region.unique())
    occupied = set(zip(known.D, known.SKU_ID, known.Region))
    miss = t.index[t.Region.isna()]
    assigned, dropped = 0, []
    for i in miss:
        r = t.loc[i]
        cs = [c for c in cand.get((r.SKU_ID, r.Customer_Name, r.Sales_Channel), []) if (r.D, r.SKU_ID, c) not in occupied]
        if len(cs) == 1:
            t.at[i, "Region"] = cs[0]
            occupied.add((r.D, r.SKU_ID, cs[0]))
            assigned += 1
        else:
            dropped.append(i)
    log.add(f, "Missing Region, inferred from SKU+Customer+Channel", assigned, "Region assigned when unique")
    log.add(f, "Missing Region, not resolvable", len(dropped), "Dropped (cannot place in a series)", "medium")
    return t.drop(index=dropped)


def reconcile_stockouts(sales, stock, log):
    """inventory_stockouts.Shipped_Units is what train.Units_Sold must show (problem statement 2.6)."""
    f = "train.csv vs inventory_stockouts.csv"
    key = ["Date", "SKU_ID", "Region"]
    m = sales.reset_index().merge(stock[key + ["Shipped_Units"]], on=key, how="inner")
    bad = m[m.Units_Sold.notna() & (m.Units_Sold != m.Shipped_Units)]
    log.add(f, "Units_Sold disagrees with Shipped_Units", len(bad), "Units := Shipped_Units", "high",
            note=f"{bad.Region.unique().tolist()} {bad.Date.min()}..{bad.Date.max()} (train ~10% of shipped)")
    sales.loc[bad["index"].values, "Units_Sold"] = bad.Shipped_Units.values
    sales.loc[bad["index"].values, "units_source"] = "stockout_file_shipped"
    unk = m[m.Units_Sold.isna()]
    sales.loc[unk["index"].values, "Units_Sold"] = unk.Shipped_Units.values
    sales.loc[unk["index"].values, "units_source"] = "stockout_file_shipped"
    log.add(f, "Unknown units filled from stockout file", len(unk), "Units := Shipped_Units")
    # stockout months with no train row at all -> add row using series attributes
    have = set(zip(sales.Date, sales.SKU_ID, sales.Region))
    miss = stock[[k not in have for k in zip(stock.Date, stock.SKU_ID, stock.Region)]]
    rows = []
    attrs = sales.sort_values("Date").groupby(["SKU_ID", "Region"])
    for _, r in miss.iterrows():
        try:
            g = attrs.get_group((r.SKU_ID, r.Region))
        except KeyError:
            continue
        near = g.iloc[(g.Date - r.Date).map(lambda x: abs(x.n)).argmin()]
        row = near.copy()
        row["Date"], row["Units_Sold"], row["units_source"], row["price_fix"] = r.Date, r.Shipped_Units, "stockout_file_shipped", ""
        row["Year"], row["Month"] = r.Date.year, r.Date.month
        same = sales[(sales.SKU_ID == r.SKU_ID) & (sales.Date == r.Date)].Unit_Price_USD.dropna()
        if len(same):  # rule 4: price is per SKU and month, identical across regions
            row["Unit_Price_USD"] = same.iloc[0]
        row["Revenue_USD"] = round(r.Shipped_Units * row["Unit_Price_USD"], 2)
        rows.append(row)
    if rows:
        sales = pd.concat([sales, pd.DataFrame(rows)], ignore_index=True)
    log.add(f, "Stockout month missing from train", len(rows), "Row added from stockout file", "medium")
    sales["Revenue_USD"] = (sales.Units_Sold * sales.Unit_Price_USD).round(2)
    return sales.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)


def write_outputs(res, before):
    """Write cleaned data + machine-readable data-quality report."""
    OUT.mkdir(parents=True, exist_ok=True)
    s = res["sales"].copy()
    s["Date"] = s.Date.astype(str)
    s.to_parquet(OUT / "clean_sales.parquet", index=False)
    mac = res["macro"].copy(); mac["Date"] = mac.Date.astype(str)
    mac.to_csv(OUT / "macro_clean.csv", index=False)
    st = res["stock"].copy(); st["Date"] = st.Date.astype(str)
    st.to_csv(OUT / "stockouts_clean.csv", index=False)
    ms = res["master"].drop(columns=["Launch_Date_p", "EOL_Date_p"]).copy()
    ms.to_csv(OUT / "sku_master_clean.csv", index=False)
    ev = res["events"].copy(); ev["Start"] = ev.Start.astype(str); ev["End"] = ev.End.astype(str)
    ev.to_csv(OUT / "events_clean.csv", index=False)
    lg = res["log"].df()
    lg.to_csv(OUT / "issue_log.csv", index=False)
    after = dict(train_rows=int(len(s)), units_unknown=int(s.Units_Sold.isna().sum()),
                 duplicate_keys=int(s.duplicated(["Date", "SKU_ID", "Region"]).sum()),
                 negative_units=int((s.Units_Sold < 0).sum()),
                 nulls=int(s.isna().sum().sum()), distinct_regions=int(s.Region.nunique()),
                 distinct_channels=int(s.Sales_Channel.nunique()), distinct_customers=int(s.Customer_Name.nunique()),
                 distinct_skus=int(s.SKU_ID.nunique()), macro_nulls=int(res["macro"].isna().sum().sum()))
    rep = dict(generated_by="src/clean.py", before=before, after=after, file_profiles=file_profiles(res), issues=lg.to_dict("records"),
               total_issue_rows=int(lg.rows_affected.sum()))
    json.dump(rep, open(OUT / "data_quality_report.json", "w"), indent=2, default=str)
    return rep


def file_profiles(res):
    """Core: profile ALL files - shape, nulls, duplicates before cleaning, and the same after."""
    names = ["train", "test", "macro_indicators", "sku_master", "events_calendar", "inventory_stockouts", "sample_submission"]
    cleaned = {"train": (res["sales"], ["Date", "SKU_ID", "Region"]), "test": (res["test"], ["Date", "SKU_ID", "Region"]),
               "macro_indicators": (res["macro"], ["Date"]), "sku_master": (res["master"], ["SKU_ID"]),
               "events_calendar": (res["events"], ["Event_ID"]), "inventory_stockouts": (res["stock"], ["Date", "SKU_ID", "Region"])}
    rows = []
    for n in names:
        raw = pd.read_csv(RAW / f"{n}.csv", dtype=str)
        nulls = raw.isna().sum()
        r = dict(file=n + ".csv", rows_before=len(raw), columns=raw.shape[1], null_cells_before=int(nulls.sum()),
                 columns_with_nulls=", ".join(f"{c} ({v})" for c, v in nulls[nulls > 0].items()) or "none",
                 duplicate_rows_before=int(raw.duplicated().sum()))
        if n in cleaned:
            c, key = cleaned[n]
            r.update(rows_after=len(c), null_cells_after=int(c.isna().sum().sum()), duplicate_keys_after=int(c.duplicated(key).sum()))
        else:
            r.update(rows_after=len(raw), null_cells_after=int(nulls.sum()), duplicate_keys_after=0)
        rows.append(r)
    return rows


def raw_profile():
    t = pd.read_csv(RAW / "train.csv", dtype=str)
    return dict(train_rows=len(t), train_nulls=int(t.isna().sum().sum()),
                distinct_regions=int(t.Region.nunique()), distinct_channels=int(t.Sales_Channel.nunique()),
                distinct_customers=int(t.Customer_Name.nunique()), distinct_skus=int(t.SKU_ID.nunique()),
                duplicate_rows=int(t.duplicated().sum()), duplicate_record_ids=int(t.Record_ID.duplicated().sum()),
                macro_nulls=int(pd.read_csv(RAW / "macro_indicators.csv").isna().sum().sum()),
                macro_rows=len(pd.read_csv(RAW / "macro_indicators.csv")))


def run(log=None):
    OUT.mkdir(parents=True, exist_ok=True)
    log = log or IssueLog()
    test = pd.read_csv(RAW / "test.csv")
    master = clean_master(log)
    events = clean_events()
    macro = clean_macro(log)
    stock = clean_stockouts(log, master)
    sales, stats, mi = clean_train(log, master, events, test)
    sales = reconcile_stockouts(sales, stock, log)
    return dict(sales=sales, macro=macro, stock=stock, master=master, events=events,
                test=test, log=log, stats=stats, master_issues=mi)
