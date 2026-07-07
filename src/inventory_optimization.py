"""
Inventory optimization: computes safety stock and reorder point per category
using the standard formula:

    safety_stock = Z * sigma_demand * sqrt(lead_time)
    reorder_point = (avg_daily_demand * lead_time) + safety_stock

Z is chosen from a target service level (e.g. 1.65 for 95%).
"""
import pandas as pd
import numpy as np
from scipy.stats import norm


def compute_inventory_recommendations(df: pd.DataFrame, service_level=0.95,
                                       date_col="order date (DateOrders)",
                                       group_col="Category Name",
                                       qty_col="Order Item Quantity",
                                       lead_time_col="Days for shipment (scheduled)"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    daily = (
        df.groupby([group_col, df[date_col].dt.date])[qty_col]
        .sum()
        .reset_index()
        .rename(columns={qty_col: "daily_demand", date_col: "date"})
    )

    z = norm.ppf(service_level)
    rows = []
    for cat, grp in daily.groupby(group_col):
        avg_daily = grp["daily_demand"].mean()
        std_daily = grp["daily_demand"].std(ddof=0) or 0
        avg_lead_time = df.loc[df[group_col] == cat, lead_time_col].mean()
        avg_lead_time = avg_lead_time if pd.notna(avg_lead_time) else 3

        safety_stock = z * std_daily * np.sqrt(avg_lead_time)
        reorder_point = (avg_daily * avg_lead_time) + safety_stock

        rows.append({
            "category": cat,
            "avg_daily_demand": round(avg_daily, 2),
            "demand_std": round(std_daily, 2),
            "avg_lead_time_days": round(avg_lead_time, 2),
            "safety_stock_units": round(safety_stock, 1),
            "reorder_point_units": round(reorder_point, 1),
            "service_level": service_level,
        })

    return pd.DataFrame(rows).sort_values("reorder_point_units", ascending=False)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/clean_orders.csv")
    rec = compute_inventory_recommendations(df)
    print(rec.to_string(index=False))
