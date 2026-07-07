"""
Data preparation for the DataCo Smart Supply Chain dataset.

Handles loading, cleaning, and feature engineering for downstream
delay-risk modeling, demand forecasting, and the live dashboard.

Expects the raw Kaggle CSV (or a schema-matching file) at:
    data/raw/DataCoSupplyChainDataset.csv
Encoding note: the real Kaggle file is typically 'latin-1' encoded.
"""
import pandas as pd
import numpy as np
import os

RAW_PATH_CANDIDATES = [
    "data/raw/DataCoSupplyChainDataset.csv",
    "data/raw/sample_test_data.csv",  # dev fallback
]


def load_raw(path=None):
    if path is None:
        path = next((p for p in RAW_PATH_CANDIDATES if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(
                "No dataset found. Place the DataCo CSV at data/raw/DataCoSupplyChainDataset.csv"
            )
    try:
        df = pd.read_csv(path, encoding="latin-1")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8")
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Parse dates
    for col in ["order date (DateOrders)", "shipping date (DateOrders)"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    order_date_col = "order date (DateOrders)"
    ship_date_col = "shipping date (DateOrders)"

    # Core numeric fields
    numeric_cols = [
        "Days for shipment (scheduled)", "Days for shipping (real)",
        "Order Item Quantity", "Order Item Product Price", "Sales",
        "Order Item Profit Ratio", "Late_delivery_risk",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with no order date — can't build a timeline without it
    if order_date_col in df.columns:
        df = df.dropna(subset=[order_date_col])

    # Derived features
    if "Days for shipping (real)" in df.columns and "Days for shipment (scheduled)" in df.columns:
        df["shipping_delay_days"] = df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]
    if order_date_col in df.columns:
        df["order_year_month"] = df[order_date_col].dt.to_period("M").astype(str)
        df["order_dow"] = df[order_date_col].dt.dayofweek
        df["order_month"] = df[order_date_col].dt.month

    # Standardize target
    if "Late_delivery_risk" in df.columns:
        df["is_late"] = df["Late_delivery_risk"].fillna(0).astype(int)
    elif "shipping_delay_days" in df.columns:
        df["is_late"] = (df["shipping_delay_days"] > 0).astype(int)

    df = df.sort_values(order_date_col).reset_index(drop=True)
    return df


def save_processed(df: pd.DataFrame, path="data/processed/clean_orders.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    raw = load_raw()
    clean = clean_and_engineer(raw)
    out = save_processed(clean)
    print(f"Processed {len(clean)} rows -> {out}")
    print(clean[["is_late"]].value_counts(normalize=True) if "is_late" in clean.columns else "no target col")
