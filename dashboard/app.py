"""
Supply Chain Analytics — Real-Time Monitoring Dashboard

Simulates a live operations dashboard by replaying historical order data
in time order. In production this same UI would sit on top of a real
streaming source (Kafka, a message queue, or a polling API) — the KPI
logic, delay-risk scoring, and alerting below are written the same either
way; only the data feed changes.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import plotly.express as px
from streamlit_autorefresh import st_autorefresh

from src.data_prep import load_raw, clean_and_engineer
from src.demand_forecast import all_category_forecasts
from src.inventory_optimization import compute_inventory_recommendations
from dashboard.replay_engine import ReplayEngine

st.set_page_config(page_title="Supply Chain Real-Time Dashboard", layout="wide")

DATE_COL = "order date (DateOrders)"


@st.cache_data
def get_clean_data():
    raw = load_raw()
    return clean_and_engineer(raw)


@st.cache_data
def get_forecasts(df):
    return all_category_forecasts(df, periods=3)


@st.cache_data
def get_inventory_recs(df):
    return compute_inventory_recommendations(df)


@st.cache_resource
def get_delay_model_available():
    return os.path.exists("data/processed/delay_model.joblib")


if "replay_engine" not in st.session_state:
    df = get_clean_data()
    st.session_state.replay_engine = ReplayEngine(df, date_col=DATE_COL, batch_size=15)
    st.session_state.full_df = df

engine = st.session_state.replay_engine
df_full = st.session_state.full_df

st.title("Supply chain real-time monitoring")
st.caption(
    "Live view replays real historical orders in time order to simulate a streaming feed. "
    "KPI and delay-risk logic below is production-shaped — swap the replay engine for a real "
    "event source (queue, polling API) without changing the analysis code."
)

col_a, col_b = st.columns([3, 1])
with col_b:
    is_playing = st.toggle("Live stream", value=True)
    speed = st.select_slider("Refresh interval", options=[2, 3, 5, 8], value=3, format_func=lambda x: f"{x}s")

if is_playing:
    st_autorefresh(interval=speed * 1000, key="autorefresh")
    new_batch = engine.get_next_batch()
else:
    new_batch = pd.DataFrame()

window = engine.get_window(n_batches_back=30)

# ---- KPI tiles ----
k1, k2, k3, k4 = st.columns(4)
if len(window):
    on_time_rate = 1 - window["is_late"].mean() if "is_late" in window.columns else None
    avg_cycle = window["Days for shipping (real)"].mean() if "Days for shipping (real)" in window.columns else None
    total_sales = window["Sales"].sum() if "Sales" in window.columns else None
    order_count = len(window)
else:
    on_time_rate = avg_cycle = total_sales = None
    order_count = 0

k1.metric("On-time delivery rate", f"{on_time_rate*100:.1f}%" if on_time_rate is not None else "—")
k2.metric("Avg delivery cycle", f"{avg_cycle:.1f} days" if avg_cycle is not None else "—")
k3.metric("Rolling window sales", f"${total_sales:,.0f}" if total_sales is not None else "—")
k4.metric("Orders in window", f"{order_count}")

st.progress(engine.progress(), text=f"Replay position: {engine.pointer:,} / {engine.total:,} historical orders")

st.divider()

left, right = st.columns([1.3, 1])

with left:
    st.subheader("Live order feed")
    if len(new_batch):
        display_cols = [c for c in [
            "Order Id", DATE_COL, "Category Name", "Order Region",
            "Shipping Mode", "Sales", "is_late"
        ] if c in new_batch.columns]
        show = new_batch[display_cols].rename(columns={"is_late": "Late risk (actual)"})
        st.dataframe(show, use_container_width=True, height=320)

        if "is_late" in new_batch.columns:
            late_orders = new_batch[new_batch["is_late"] == 1]
            if len(late_orders):
                st.warning(f"{len(late_orders)} order(s) in this batch flagged as delayed deliveries.")
    else:
        st.info("Stream paused. Toggle 'Live stream' on to resume.")

with right:
    st.subheader("Demand forecast (next 3 months)")
    forecasts = get_forecasts(df_full)
    cat_choice = st.selectbox("Category", list(forecasts.keys()))
    r = forecasts[cat_choice]
    hist = r["history"].reset_index()
    hist.columns = ["month", "demand"]
    hist["type"] = "history"
    fc = r["forecast"].reset_index()
    fc.columns = ["month", "demand"]
    fc["type"] = "forecast"
    combined = pd.concat([hist, fc])
    fig = px.line(combined, x="month", y="demand", color="type", markers=True)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("Inventory recommendations (safety stock & reorder point)")
inv = get_inventory_recs(df_full)
st.dataframe(inv, use_container_width=True, hide_index=True)

st.caption(
    "Safety stock = Z x demand std-dev x sqrt(lead time), at a 95% service level. "
    "Reorder point = (avg daily demand x lead time) + safety stock."
)
