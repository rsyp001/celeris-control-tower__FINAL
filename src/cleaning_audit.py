"""Cleaning audit: independent re-verification of every cleaning claim against the RAW files (counts + sample rows)."""
import re, json, warnings
import numpy as np
import pandas as pd
from . import clean as C
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
RAW = "data/raw/"
H = lambda t: print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)

raw = pd.read_csv(RAW + "train.csv", dtype=str)
clean = pd.read_parquet("data/clean/clean_sales.parquet")
test = pd.read_csv(RAW + "test.csv"); sample = pd.read_csv(RAW + "sample_submission.csv")
stock = pd.read_csv(RAW + "inventory_stockouts.csv")

H("1. DATE FORMATS AND IMPOSSIBLE DATES")
pat = raw.Date.str.replace(r"\d", "9", regex=True).str.replace(r"[A-Za-z]{3}", "Mmm", regex=True)
print("raw date patterns:", pat.value_counts().to_dict())
nonstd = (~raw.Date.str.match(r"^\d{4}-\d{2}$")).sum(); print("non-standard format rows:", nonstd, "| clean Date format YYYY-MM:", clean.Date.str.match(r"^\d{4}-\d{2}$").all())
imp = raw[raw.Date.str[:4].astype(str).isin(["2062"]) | raw.Date.str.contains("2062")]
print("rows with year 2062 in Date:", len(imp)); print(imp[["Record_ID", "Date", "Year", "Month", "Load_Timestamp"]].head(5).to_string(index=False))
print("clean date range:", clean.Date.min(), "->", clean.Date.max())

H("2. REGION / CHANNEL CANONICAL VALUES")
print("raw Region distinct:", raw.Region.nunique(), "| clean:", sorted(clean.Region.unique()))
print("raw Channel distinct:", raw.Sales_Channel.nunique(), "| clean:", sorted(clean.Sales_Channel.unique()))
print("sample raw region variants:", raw.Region.dropna().sample(8, random_state=1).tolist())
print("sample raw channel variants:", raw.Sales_Channel.sample(8, random_state=1).tolist())

H("3. CUSTOMER CANONICALISATION")
canon = sorted(test.Customer_Name.unique())
mp = pd.DataFrame({"raw": raw.Customer_Name.unique()}); mp["canonical"] = C.canon_customers(mp.raw, canon)
print("raw distinct:", len(mp), "-> canonical:", mp.canonical.nunique(), "| unmatched:", mp.canonical.isna().sum()); print(mp.sample(6, random_state=2).to_string(index=False))

# row-level raw view with the same normalisation as the pipeline (after de-duplication) so raw and clean can be compared
r = raw.drop_duplicates().sort_values("Load_Timestamp", kind="stable"); r = r[~r.duplicated("Record_ID", keep="last")].copy()
r["D"] = C.parse_period_series(r.Date)
load_m = pd.to_datetime(r.Load_Timestamp).dt.to_period("M"); bad = (r.D > load_m + 6) | (r.D < pd.Period("2019-01", "M"))
r.loc[bad, "D"] = [pd.Period(year=int(y), month=int(m), freq="M") for y, m in zip(r.loc[bad, "Year"], r.loc[bad, "Month"])]
r["SKU_ID"] = r.SKU_ID.map(C.norm_sku); r["Region"] = r.Region.str.strip().str.lower().map(C.REGIONS)
r["U"] = pd.to_numeric(r.Units_Sold.str.replace(",", "", regex=False), errors="coerce")
r["P"] = pd.to_numeric(r.Unit_Price_USD, errors="coerce"); r["R"] = pd.to_numeric(r.Revenue_USD, errors="coerce")
r["Date_c"] = r.D.astype(str)
j = r.dropna(subset=["Region"]).merge(clean, left_on=["Date_c", "SKU_ID", "Region"], right_on=["Date", "SKU_ID", "Region"], suffixes=("_raw", "_clean"))
print("\nraw rows joined to clean rows by (Date, SKU, Region):", len(j))

H("4. PRICE AND CURRENCY ERRORS (x10, x100, EUR booked as USD)")
print("clean price_fix classes:", clean.price_fix.replace("", "none").value_counts().to_dict())
cols = ["Record_ID", "Date_c", "SKU_ID", "Region", "Sales_Channel_clean", "Unit_Price_USD_raw", "Unit_Price_USD_clean", "Revenue_USD_raw", "Revenue_USD_clean"]
for k in ("eur", "x10", "x100"):
    x = j[j.price_fix == k]; print(f"\n[{k}] rows: {len(x)}"); print(x[cols].head(5).to_string(index=False))
e = j[j.price_fix == "eur"]
print("EUR rows -> regions:", e.Region.unique().tolist(), "| channels:", e.Sales_Channel_clean.unique().tolist(), "| months:", e.Date_c.min(), "..", e.Date_c.max(),
      "| raw/clean price ratio median: %.3f" % (pd.to_numeric(e.Unit_Price_USD_raw) / e.Unit_Price_USD_clean).median())

H("5. UNIT AND REVENUE MISMATCHES")
pos = r[(r.U > 0) & (r.P > 0) & r.R.notna()]
print("raw rows where Units x Price != Revenue (>1%):", int(((pos.U * pos.P - pos.R).abs() / pos.R > 0.01).sum()), "of", len(pos))
c2 = clean.dropna(subset=["Units_Sold", "Unit_Price_USD"]); print("clean rows where Units x Price != Revenue (>0.02):", int(((c2.Units_Sold * c2.Unit_Price_USD - c2.Revenue_USD).abs() > 0.02).sum()), "of", len(c2))
print("clean units_source:", clean.units_source.value_counts().to_dict())
cols = ["Record_ID", "Date_c", "SKU_ID", "Region", "units_source", "Units_Sold_raw", "Units_Sold_clean", "Revenue_USD_raw", "Revenue_USD_clean"]
for k in ("units_x10", "units_x100", "recovered_from_revenue"):
    print(f"\n[{k}] sample"); print(j[j.units_source == k][cols].head(5).to_string(index=False))
neg = r[r.U < 0]; print("\nnegative raw units:", len(neg)); print(neg[["Record_ID", "Date_c", "SKU_ID", "Region", "Units_Sold", "Revenue_USD"]].head(5).to_string(index=False))

H("6. INDIA 2021 SHIPPED vs UNITS MISMATCH")
sk = stock.copy(); sk["Date"] = sk.Date.astype(str)
m = r.merge(sk, left_on=["Date_c", "SKU_ID", "Region"], right_on=["Date", "SKU_ID", "Region"], suffixes=("", "_so")).merge(
    clean[["Date", "SKU_ID", "Region", "Units_Sold", "units_source"]].rename(columns={"Date": "Date_cl", "Units_Sold": "clean_units"}),
    left_on=["Date_c", "SKU_ID", "Region"], right_on=["Date_cl", "SKU_ID", "Region"])
mm = m[m.U.notna() & (m.U != m.Shipped_Units)]
ind = mm[(mm.Region == "India") & (mm.Date_c >= "2021-07") & (mm.Date_c <= "2021-12")]
print("raw train units (as parsed) != stockout Shipped_Units, all regions:", len(mm), "| India Jul-Dec 2021 block:", len(ind))
print("India block median raw/shipped ratio: %.3f" % (ind.U / ind.Shipped_Units).median()); print("other mismatches by clean units_source:", mm[~mm.index.isin(ind.index)].units_source.value_counts().to_dict())
print(ind[["Date_c", "SKU_ID", "Region", "U", "Shipped_Units", "clean_units"]].rename(columns={"U": "train_units_raw"}).head(5).to_string(index=False))
print("after cleaning: rows where clean units != Shipped_Units:", int((m.clean_units != m.Shipped_Units).sum()), "of", len(m))

H("7. DUPLICATES AND REPEATED Record_IDs")
print("raw exact duplicate rows:", int(raw.duplicated().sum()), "| repeated Record_ID rows (beyond first):", int(raw.Record_ID.duplicated().sum()))
dd = raw[raw.Record_ID.duplicated(keep=False) & ~raw.duplicated(keep=False)].sort_values(["Record_ID", "Load_Timestamp"])
print("Record_IDs with DIFFERENT content across loads:", dd.Record_ID.nunique()); print(dd[["Record_ID", "Date", "Units_Sold", "Unit_Price_USD", "Load_Timestamp"]].head(6).to_string(index=False))
print("clean duplicate keys (Date,SKU,Region):", int(clean.duplicated(["Date", "SKU_ID", "Region"]).sum()))

H("8. MISSING ROWS / UNITS KEPT AS MISSING (NOT ZERO)")
print("clean rows with unknown Units (NaN):", int(clean.Units_Sold.isna().sum()), "| clean zero-unit rows:", int((clean.Units_Sold == 0).sum()))
print(clean[clean.Units_Sold.isna()].groupby(clean.Date.str[:7]).size().sort_values(ascending=False).head(4).to_dict(), "<- months with most unknown units")
pnl = pd.read_parquet("data/clean/panel.parquet", columns=["Date", "SKU_ID", "Region", "row_missing", "Units_Observed"])
print("panel months with NO ERP row (missing row, kept NaN not 0):", int(pnl.row_missing.sum()), "| of those with Units_Observed == 0:", int((pnl[pnl.row_missing].Units_Observed == 0).sum()))
print(clean[clean.Units_Sold.isna()][["Date", "SKU_ID", "Region", "Units_Sold", "Revenue_USD", "units_source"]].head(5).to_string(index=False))

H("9. MACRO FIXES")
mr = pd.read_csv(RAW + "macro_indicators.csv"); mc = pd.read_csv("data/clean/macro_clean.csv")
print("raw duplicate months:", mr.Date.duplicated().sum(), "| raw nulls:", int(mr.isna().sum().sum()), "| clean nulls:", int(mc.isna().sum().sum()), "| clean rows:", len(mc), "unique months:", mc.Date.nunique())
print("raw 2022-06 rows:"); print(mr[mr.Date == "2022-06"].iloc[:, [0, 3, 4, 7]].to_string(index=False)); print("clean 2022-06:"); print(mc[mc.Date == "2022-06"].iloc[:, [0, 3, 4, 7]].to_string(index=False))
print("raw PMI min row:", mr.loc[mr.ISM_Manufacturing_PMI.idxmin(), ["Date", "ISM_Manufacturing_PMI"]].tolist(), "-> clean:", mc[mc.Date == mr.loc[mr.ISM_Manufacturing_PMI.idxmin(), "Date"]].ISM_Manufacturing_PMI.tolist())
print("raw Auto_Production_YoY_Pct 2019 (first 4):", mr[mr.Date.str.startswith("2019")].Auto_Production_YoY_Pct.head(4).tolist(), "-> clean:", mc[mc.Date.str.startswith("2019")].Auto_Production_YoY_Pct.head(4).round(2).tolist())

H("10. SKU FORMAT AND TEST KEYS")
fmt = r"^[A-Z]{3}-\d{3}$"
print("clean SKU_ID matches [FamilyCode]-[NNN]:", bool(clean.SKU_ID.str.match(fmt).all()), "| test:", bool(test.SKU_ID.str.match(fmt).all()), "| distinct clean SKUs:", clean.SKU_ID.nunique())
sub = pd.read_csv("submission.csv"); k = lambda d: set(zip(d.Date, d.SKU_ID, d.Region))
print("test rows:", len(test), "| submission rows:", len(sub), "| keys identical:", k(test) == k(sub), "| Date format identical to sample_submission:", sample.Date.str.match(r"^\d{4}-\d{2}$").all() and sub.Date.str.match(r"^\d{4}-\d{2}$").all(),
      "| column names identical:", list(sub.columns) == list(sample.columns))

H("11. BEFORE/AFTER PROFILE OF EVERY FILE (data_quality_report.json)")
rep = json.load(open("data/clean/data_quality_report.json")); print(pd.DataFrame(rep["file_profiles"])[["file", "rows_before", "rows_after", "null_cells_before", "null_cells_after", "duplicate_rows_before", "duplicate_keys_after"]].to_string(index=False))
