# Supply Chain Analytics & Real-Time Delivery Monitoring

A real-time supply chain analytics platform built on the DataCo Smart Supply
Chain dataset (~180K real order and shipment records). Combines predictive
delay-risk modeling, demand forecasting, and inventory optimization behind a
live-streaming operations dashboard.

**[Live demo](#deployment)** — add your Streamlit Community Cloud URL here once deployed.

## Overview

This project simulates the kind of real-time logistics monitoring system
used by supply chain and operations teams to track on-time delivery
performance, forecast demand, and flag at-risk shipments before they become
late deliveries.

**Key capabilities:**
- **Shipment delay-risk prediction** — a Random Forest classifier scores
  incoming orders on likelihood of late delivery using shipping mode, order
  region, category, and order-size features available at order time
- **Demand forecasting** — Holt-Winters exponential smoothing projects
  monthly demand per product category 3 months ahead
- **Inventory optimization** — safety stock and reorder point calculations
  per category, based on demand variability and lead time (95% service level)
- **Real-time monitoring dashboard** — a Streamlit app that replays
  historical orders in time order to simulate a live event stream, with
  auto-refreshing KPI tiles (on-time delivery rate, delivery cycle time,
  rolling sales), a live order feed, and delay alerts

## Tech stack

`Python` · `pandas` · `scikit-learn` · `statsmodels` · `Streamlit` ·
`plotly` · `scipy`

## Architecture

```
Raw order data (CSV)
      |
      v
src/data_prep.py        -- cleaning, feature engineering
      |
      +--> src/delay_model.py            -- Random Forest delay-risk classifier
      +--> src/demand_forecast.py        -- Holt-Winters demand forecasting
      +--> src/inventory_optimization.py -- safety stock / reorder point calc
      |
      v
dashboard/app.py         -- Streamlit dashboard
      ^
      |
dashboard/replay_engine.py  -- streams historical orders in time order
                               to simulate a live feed
```

## Methodology notes

- **Delay-risk model** is trained only on features knowable at order time
  (shipping mode, scheduled lead time, region, category, order size) —
  deliberately excluding any field that would leak the outcome, so the
  model reflects a realistic early-warning use case rather than an
  inflated backward-looking score.
- **"Real-time" is a simulated replay** of real historical data, not a live
  production feed — a standard and transparent way to demo streaming-style
  analytics without requiring a live operational data source. The dashboard
  code is written the same way it would be for a true streaming source; only
  `replay_engine.py` would be swapped for a queue/API consumer in production.
- **Inventory formulas** follow the standard safety-stock model:
  `safety_stock = Z x sigma_demand x sqrt(lead_time)`, at a 95% service level
  (Z = 1.65).

## Setup

1. Download the dataset from Kaggle: [DataCo Smart Supply Chain for Big Data
   Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
   (free, requires a Kaggle account)
2. Place the CSV at `data/raw/DataCoSupplyChainDataset.csv`
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the pipeline once to build processed data and train the model:
   ```
   python src/data_prep.py
   python src/delay_model.py
   ```
5. Launch the dashboard:
   ```
   streamlit run dashboard/app.py
   ```

## Deployment

Deployed for free on **Streamlit Community Cloud**:

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click "New app"
3. Point it at this repo, main branch, `dashboard/app.py`
4. Deploy — you'll get a public URL like
   `https://your-app-name.streamlit.app`
5. Add that URL to the top of this README and to your resume/LinkedIn

Note: since the raw CSV isn't committed to the repo (see `.gitignore`), for
a public deployed demo you'll want to either commit a sampled/anonymized
version of the dataset, or add it via Streamlit Cloud's secrets/file
storage — the Kaggle license permits redistribution for non-commercial use,
but check the current terms before committing the full file.

## Results

After training on the real dataset, update this section with your actual
metrics, e.g.:
- Delay-risk model ROC-AUC: _add after training on real data_
- Forecast accuracy (MAPE) by category: _add after training on real data_

## Project structure

```
supply-chain-analytics/
├── data/
│   ├── raw/            # place DataCoSupplyChainDataset.csv here
│   └── processed/       # cleaned data + trained model (generated)
├── src/
│   ├── data_prep.py
│   ├── delay_model.py
│   ├── demand_forecast.py
│   └── inventory_optimization.py
├── dashboard/
│   ├── app.py
│   └── replay_engine.py
├── requirements.txt
└── README.md
```
## Results

Trained and evaluated on the real DataCo dataset (180,519 orders):
- Delay-risk model ROC-AUC: **0.738**
- Precision/recall on delayed shipments: 0.84 / 0.56
- Overall classification accuracy: 70%