"""
Demand forecasting: monthly order volume (and sales) forecast per product
category using Holt-Winters exponential smoothing — a lightweight, reliable
classical method that works well on monthly retail-style series without
requiring a large amount of history.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def build_monthly_series(df: pd.DataFrame, date_col="order date (DateOrders)",
                          group_col="Category Name", value_col="Order Item Quantity"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    monthly = (
        df.groupby([group_col, pd.Grouper(key=date_col, freq="MS")])[value_col]
        .sum()
        .reset_index()
        .rename(columns={date_col: "month", value_col: "demand"})
    )
    return monthly


def forecast_category(monthly: pd.DataFrame, category: str, periods=3):
    series = monthly[monthly["Category Name"] == category].set_index("month")["demand"]
    series = series.asfreq("MS").fillna(0)

    if len(series) < 6:
        # Not enough history for seasonal modeling — fall back to simple trend
        avg = series.tail(3).mean() if len(series) else 0
        future_index = pd.date_range(series.index.max() + pd.offsets.MonthBegin(1), periods=periods, freq="MS") \
            if len(series) else pd.date_range(pd.Timestamp.today(), periods=periods, freq="MS")
        forecast = pd.Series([avg] * periods, index=future_index)
        return series, forecast, "insufficient_history_fallback"

    seasonal_periods = 12 if len(series) >= 24 else None
    model = ExponentialSmoothing(
        series, trend="add",
        seasonal="add" if seasonal_periods else None,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)
    forecast = fit.forecast(periods)
    forecast = forecast.clip(lower=0)
    return series, forecast, "holt_winters"


def all_category_forecasts(df: pd.DataFrame, periods=3, top_n_categories=8):
    monthly = build_monthly_series(df)
    top_cats = (
        monthly.groupby("Category Name")["demand"].sum()
        .sort_values(ascending=False).head(top_n_categories).index
    )
    results = {}
    for cat in top_cats:
        hist, fc, method = forecast_category(monthly, cat, periods)
        results[cat] = {"history": hist, "forecast": fc, "method": method}
    return results


if __name__ == "__main__":
    df = pd.read_csv("data/processed/clean_orders.csv")
    results = all_category_forecasts(df)
    for cat, r in results.items():
        print(f"\n{cat} ({r['method']}):")
        print(r["forecast"])
