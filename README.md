# ORBIT AI — Smart City Digital Twin (Local Python Prototype)

ORBIT AI is an intermediate-level Python portfolio project that simulates a smart city operations platform. It includes energy intelligence, traffic analytics, environmental monitoring, local machine-learning models, and an interactive what-if simulator.

**No paid APIs, cloud services, physical meters, or credentials are required.** All included data is synthetic and generated locally.

## Features

- **Command Center:** city-level KPIs, demand trend, building energy mix, operational signals.
- **Energy Intelligence:** consumption, demand, estimated costs, building filters and meter readings.
- **Traffic Intelligence:** hourly traffic volume, congestion and average speed by zone.
- **Environment:** simulated AQI, PM2.5, temperature and noise indicators.
- **Predictive Insights:** Random Forest demand forecast and Isolation Forest anomaly detection.
- **What-if Simulator:** adjust occupancy, cooling intensity and operating hours to explore a transparent scenario estimate.
- **Synthetic datasets:** 45 days of 15-minute energy readings, plus 14 days of hourly traffic and environment readings.

## Requirements

- macOS
- Python 3.10–3.12 recommended
- Internet connection only to install free Python packages; the app itself runs locally

## Installation on macOS

Open Terminal and move into the project folder:

```bash
cd orbit-ai
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Upgrade pip and install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Generate the mock datasets:

```bash
python -c "from modules.data_generator import ensure_datasets; print(ensure_datasets())"
```

Start the dashboard:

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open it in your browser.

To stop the app, press `Control + C` in Terminal. To leave the virtual environment, run `deactivate`.

## Run tests

With the virtual environment active:

```bash
pytest -q
```

## Project structure

```text
orbit-ai/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── energy_readings.csv
│   ├── traffic_readings.csv
│   └── environment_readings.csv
├── modules/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── analytics.py
│   └── simulation.py
└── tests/
    └── test_project.py
```

## How the ML works

### 1. Anomaly detection — Isolation Forest

The model uses demand, temperature, occupancy and hour-of-day to flag readings that differ from the learned pattern. It is trained on the generated dataset at runtime. An anomaly is an investigation signal, not proof of equipment failure.

### 2. Demand forecasting — Random Forest Regressor

The model aggregates building readings into hourly city demand and learns patterns from hour, day of week, weekend status, temperature and occupancy. The final historical portion is held out for a simple mean absolute error estimate. It predicts the next 24 hours using recent average temperature and occupancy assumptions.

These models are intentionally understandable and suitable for a prototype. They are not validated for real grid operations.

## Data notes

- Energy readings are recorded every 15 minutes for five simulated buildings.
- `consumption_kwh` is interval energy; `demand_kw` is estimated interval demand.
- Tariffs are illustrative: ₹8.50/kWh during the simulated daytime peak window and ₹6.50/kWh otherwise.
- Traffic and environment readings are hourly and grouped by five simulated zones.
- Regenerate datasets using the **Regenerate mock data** button in the sidebar. The generated CSVs are saved in `data/`.

## Troubleshooting

### `python3: command not found`

Install Python 3 from https://www.python.org/downloads/macos/ or with Homebrew (`brew install python`), then reopen Terminal.

### `streamlit: command not found`

Activate the environment again and install requirements:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

You can also start Streamlit through Python:

```bash
python -m streamlit run app.py
```

### `No module named 'modules'`

Run the command from the root `orbit-ai` folder, where `app.py` and the `modules` folder are located.

### Port 8501 is already in use

```bash
python -m streamlit run app.py --server.port 8502
```

## Step-by-step implementation guide

1. **Create the environment:** create and activate `.venv`, then install dependencies.
2. **Generate telemetry:** inspect `modules/data_generator.py`; it creates deterministic synthetic energy, traffic and environment data.
3. **Understand the data:** open the CSV files in VS Code, Numbers or Python. Check timestamps, buildings, zones and units.
4. **Explore analytics:** inspect `modules/analytics.py`. Start with summary calculations, then anomaly detection and forecasting.
5. **Run the app:** launch Streamlit and navigate through the six pages.
6. **Test the models:** run `pytest -q`; tests validate generation, summaries, anomaly flags, forecasting and simulation arithmetic.
7. **Experiment:** regenerate data, filter buildings, inspect flagged readings and change simulator controls.
8. **Extend:** add a map, user authentication, asset inventory, more robust time-series validation, model persistence or a live sensor connector if a future deployment requires it.

## Important limitations

This is a local demonstration using synthetic data. It does not connect to actual meters, dispatch emergency services, detect real equipment faults, or provide operational energy-saving guarantees. Forecasts and anomaly flags are educational outputs and must be validated before any real-world use.
