"""History mart for the dashboard: unified monthly history with units (observed vs unconstrained) and revenue.
WHY: the dashboard reads ready-made tables from the pipeline, never hand-typed numbers."""
import pandas as pd


def build_history(panel, sales):
    p = panel.copy()
    price_row = sales.assign(Date=sales.Date.astype(str)).set_index(["Date", "SKU_ID", "Region"]).Unit_Price_USD
    price_sku = sales.assign(Date=sales.Date.astype(str)).groupby(["Date", "SKU_ID"]).Unit_Price_USD.first()
    p["Unit_Price_USD"] = [price_row.get((d, s, r)) for d, s, r in zip(p.Date, p.SKU_ID, p.Region)]
    miss = p.Unit_Price_USD.isna()
    p.loc[miss, "Unit_Price_USD"] = [price_sku.get((d, s)) for d, s in zip(p.Date[miss], p.SKU_ID[miss])]
    p["Revenue_Observed_USD"] = (p.Units_Observed * p.Unit_Price_USD).round(2)
    p["Revenue_Unconstrained_USD"] = (p.Demand_Unconstrained.fillna(p.Demand_Train) * p.Unit_Price_USD).round(2)
    cols = ["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Customer_Name", "Sales_Channel",
            "Units_Observed", "Demand_Unconstrained", "Demand_Train", "Unit_Price_USD", "Revenue_Observed_USD",
            "Revenue_Unconstrained_USD", "Type", "Action", "listed_stockout", "Lost_Units", "row_missing"]
    return p[cols]
