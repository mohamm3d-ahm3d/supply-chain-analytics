"""
Shipment delay-risk classifier.

Predicts the probability that an order will be delivered late, based on
features known at order time (shipping mode, scheduled days, market/region,
category, order size) — i.e. features usable for a *real* early-warning
system, not ones that leak the outcome.
"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score

CATEGORICAL_FEATURES = [
    "Shipping Mode", "Market", "Order Region", "Category Name",
    "Customer Segment", "Order Country",
]
NUMERIC_FEATURES = [
    "Days for shipment (scheduled)", "Order Item Quantity",
    "Order Item Product Price", "order_dow", "order_month",
]
TARGET = "is_late"
MODEL_PATH = "data/processed/delay_model.joblib"


def _available(cols, df):
    return [c for c in cols if c in df.columns]


def train_delay_model(df: pd.DataFrame):
    cat_feats = _available(CATEGORICAL_FEATURES, df)
    num_feats = _available(NUMERIC_FEATURES, df)
    feats = cat_feats + num_feats

    data = df.dropna(subset=[TARGET] + feats)
    X = data[feats]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_feats),
    ], remainder="passthrough")

    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, preds, output_dict=False)
    auc = roc_auc_score(y_test, probs)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": feats}, MODEL_PATH)

    return {"report": report, "auc": auc, "n_train": len(X_train), "n_test": len(X_test)}


def predict_delay_risk(df_new: pd.DataFrame):
    bundle = joblib.load(MODEL_PATH)
    pipeline, feats = bundle["pipeline"], bundle["features"]
    feats_present = [f for f in feats if f in df_new.columns]
    X = df_new[feats_present].copy()
    for f in feats:
        if f not in X.columns:
            X[f] = np.nan
    X = X[feats]
    return pipeline.predict_proba(X)[:, 1]


if __name__ == "__main__":
    df = pd.read_csv("data/processed/clean_orders.csv")
    results = train_delay_model(df)
    print(f"AUC: {results['auc']:.3f}")
    print(f"Train/Test sizes: {results['n_train']} / {results['n_test']}")
    print(results["report"])
