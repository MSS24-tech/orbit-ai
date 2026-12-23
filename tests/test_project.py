from pathlib import Path

import pandas as pd
from modules.data_generator import generate_energy_data
from modules.analytics import energy_summary, detect_anomalies, forecast_demand
from modules.simulation import simulate_energy

def test_generator_shape_and_columns():
    # Verify that the generator creates 15-minute readings for every building.
    df = generate_energy_data(days=2)
    assert len(df) == 2 * 96 * 5
    assert {"timestamp", "building", "consumption_kwh", "demand_kw"} <= set(df.columns)
    assert (df["consumption_kwh"] >= 0).all()

def test_summary_values():
    # Use a small fixture to verify totals and peak-demand calculations.
    df = pd.DataFrame({
        "consumption_kwh": [2.0, 3.0], "tariff_inr_kwh": [5.0, 10.0],
        "demand_kw": [8.0, 12.0], "building": ["A", "B"]
    })
    summary = energy_summary(df)
    assert summary["total_kwh"] == 5.0
    assert summary["estimated_cost_inr"] == 40.0
    assert summary["peak_demand_kw"] == 12.0

def test_anomaly_detector_adds_flags():
    # The detector should add a boolean flag without changing the source columns.
    df = generate_energy_data(days=3)
    result, model = detect_anomalies(df)
    assert "is_anomaly" in result.columns
    assert result["is_anomaly"].dtype == bool

def test_forecast_returns_24_rows():
    # Forecasting a full day should always return exactly 24 future rows.
    df = generate_energy_data(days=5)
    forecast, model, mae = forecast_demand(df, horizon_hours=24)
    assert len(forecast) == 24
    assert (forecast["predicted_demand_kw"] >= 0).all()
    assert mae >= 0

def test_simulator_baseline_case():
    # 80% occupancy, 100% cooling, 12 operating hours => 0.925 of baseline.
    assert round(simulate_energy(4200, 80, 100, 12), 2) == 3885.0

def test_summary_handles_missing_values():
    df = pd.DataFrame({
        "consumption_kwh": [None, 3.0],
        "tariff_inr_kwh": [None, 10.0],
        "demand_kw": [None, None],
        "building": [None, "B"],
    })
    summary = energy_summary(df)
    assert summary["total_kwh"] == 3.0
    assert summary["estimated_cost_inr"] == 30.0
    assert summary["avg_demand_kw"] == 0.0
    assert summary["peak_demand_kw"] == 0.0
    assert summary["buildings"] == 1

def test_empty_dataset_has_zero_summary():
    summary = energy_summary(pd.DataFrame())
    assert summary["total_kwh"] == 0.0
    assert summary["buildings"] == 0

def test_dashboard_keeps_section_and_updates_after_filter_change():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=120)
    app.radio(key="dashboard_section").set_value("Energy").run(timeout=120)
    all_zone_consumption = app.metric[0].value

    app.selectbox(key="zone_filter").set_value("Central").run(timeout=120)

    assert app.radio(key="dashboard_section").value == "Energy"
    assert len(app.get("plotly_chart")) == 3
    assert app.metric[0].value != all_zone_consumption
