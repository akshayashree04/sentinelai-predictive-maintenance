# SentinelAI – AI-Powered Predictive Maintenance System

A Streamlit academic demonstration for monitoring industrial machine sensor readings.

## Features
- Machine dashboard with health score, active alerts, and illustrative remaining-life estimate
- Temperature, vibration, pressure, and current monitoring
- CSV upload and processed-data export
- Random Forest training when labelled `failure` data is available
- Machine analytics and maintenance attention list

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose Create app.
3. Select this repository, branch `main`, and main file `app.py`.
4. Deploy.

## CSV format
Required numeric columns: `temperature`, `vibration`, `pressure`, `current`.
Optional: `machine_id`, `timestamp`, `operating_hours`, `failure` (0 = normal, 1 = failure).
For Random Forest training, provide at least 30 rows and both failure classes.

## Limitations
Without an uploaded dataset, the app generates illustrative sample data. Health and remaining-life values are demo heuristics, not calibrated engineering estimates. Model confidence is not calculated. Random Forest trains only with suitable labelled data. XGBoost and LSTM are future extensions in this starter version. Validate on real historical sensor data and with engineering review before operational use.
