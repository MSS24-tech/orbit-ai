from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.analytics import (
    build_recommendations,
    detect_anomalies,
    energy_summary,
    forecast_demand,
)
from modules.data_generator import ensure_datasets
from modules.simulation import simulate_energy


st.set_page_config(
    page_title="ORBIT AI | City Intelligence",
    page_icon="🌐",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --text-color: #172033;
        --background-color: #f5f7fb;
        --secondary-background-color: #ffffff;
        --primary-color: #0f766e;
    }
    .stApp {
        color: #172033 !important;
        background: linear-gradient(135deg, #f4f7fb 0%, #eef5fb 50%, #f5f3ff 100%) !important;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background: transparent !important;
        color: #172033 !important;
    }
    h1, h2, h3, h4, p, label, li,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] {
        color: #172033 !important;
    }
    .block-container {
        max-width: 1450px;
        padding-top: 1.25rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #dbe4ef;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(51, 65, 85, 0.08);
        color: #1e293b;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: #172033 !important;
    }
    [data-testid="stMetricDelta"] { color: #166534 !important; }
    [data-testid="stDataFrame"] {
        background: #ffffff;
        border: 1px solid #dbe4ef;
        border-radius: 12px;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="datepicker"] > div {
        background: #ffffff !important;
        color: #172033 !important;
        border-color: #94a3b8 !important;
    }
    [data-baseweb="select"] *,
    [data-baseweb="input"] input,
    [data-baseweb="datepicker"] input {
        color: #172033 !important;
    }
    [data-baseweb="popover"], [data-baseweb="menu"] {
        background: #ffffff !important;
        color: #172033 !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        background: rgba(255,255,255,0.78);
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 6px;
    }
    [data-testid="stRadio"] [role="radiogroup"] label {
        background: rgba(255,255,255,0.82) !important;
        border: 1px solid transparent;
        border-radius: 8px;
        color: #334155 !important;
        padding: 7px 12px;
    }
    [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
        background: #0f766e !important;
        color: #ffffff !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) * {
        color: #ffffff !important;
    }
    [data-testid="stRadio"] [role="radiogroup"] label p {
        color: #334155 !important;
        font-weight: 600;
    }
    [data-testid="stAlert"] {
        background: rgba(255,255,255,0.94);
        color: #172033 !important;
        border: 1px solid #cbd5e1;
    }
    .orbit-subtitle {
        color: #64748b;
        margin-top: -14px;
        margin-bottom: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    energy_path, traffic_path, environment_path = ensure_datasets()
    energy = pd.read_csv(energy_path, parse_dates=["timestamp"])
    traffic = pd.read_csv(traffic_path, parse_dates=["timestamp"])
    environment = pd.read_csv(environment_path, parse_dates=["timestamp"])

    for data in (energy, traffic, environment):
        data.dropna(how="all", inplace=True)
        data.replace([float("inf"), float("-inf")], pd.NA, inplace=True)
        if "timestamp" in data.columns:
            data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
            data.dropna(subset=["timestamp"], inplace=True)
        for column in data.select_dtypes(include="object").columns:
            data[column] = data[column].replace(r"^\s*$", pd.NA, regex=True)
        data.dropna(axis=1, how="all", inplace=True)

    return energy, traffic, environment


def heading(title, subtitle):
    st.title(title)
    st.markdown(f'<p class="orbit-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def metric_row(items):
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        column.metric(label, value, delta)


def show_chart(figure):
    figure.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0.96)",
        plot_bgcolor="rgba(255,255,255,0.96)",
        font=dict(color="#172033", size=13),
        title_font=dict(color="#172033", size=17),
        legend=dict(font=dict(color="#334155")),
        xaxis=dict(
            title_font=dict(color="#334155"),
            tickfont=dict(color="#334155"),
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
        ),
        yaxis=dict(
            title_font=dict(color="#334155"),
            tickfont=dict(color="#334155"),
            gridcolor="#e2e8f0",
            zerolinecolor="#cbd5e1",
        ),
    )
    st.plotly_chart(figure, use_container_width=True, theme=None)


def safe_sum(data, column):
    if column not in data.columns:
        return 0
    return pd.to_numeric(data[column], errors="coerce").fillna(0).sum()


def safe_mean(data, column):
    if column not in data.columns:
        return 0.0
    values = pd.to_numeric(data[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else 0.0


def has_values(data, columns):
    if data is None or data.empty:
        return False
    available = [column for column in columns if column in data.columns]
    return bool(available) and any(data[column].notna().any() for column in available)


def apply_zone(data, zone):
    if data.empty or zone == "All zones" or "zone" not in data.columns:
        return data
    return data[data["zone"] == zone]


energy, traffic, environment = load_data()

st.markdown("# 🌐 ORBIT AI")
st.caption("CITY DIGITAL TWIN · DEMO ENVIRONMENT · Synthetic telemetry")

header_left, header_right = st.columns([5, 1])
with header_right:
    if st.button("↻ Regenerate mock data", use_container_width=True):
        for path in (
            "data/energy_readings.csv",
            "data/traffic_readings.csv",
            "data/environment_readings.csv",
        ):
            Path(path).unlink(missing_ok=True)
        st.cache_data.clear()
        st.rerun()

zone_options = ["All zones"]
if "zone" in energy.columns:
    zone_options += sorted(energy["zone"].dropna().unique().tolist())

building_options = ["All buildings"]
if "building" in energy.columns:
    building_options += sorted(energy["building"].dropna().unique().tolist())

if "reset_filters" not in st.session_state:
    st.session_state.reset_filters = False

if st.session_state.reset_filters:
    st.session_state.zone_filter = "All zones"
    st.session_state.building_filter = "All buildings"
    st.session_state.reset_filters = False

filter_zone, filter_building, filter_start, filter_end, filter_reset = st.columns(
    [1.2, 1.2, 1.2, 1.2, 0.8]
)

with filter_zone:
    selected_zone = st.selectbox(
        "Zone",
        zone_options,
        key="zone_filter",
    )

with filter_building:
    selected_building = st.selectbox(
        "Building",
        building_options,
        key="building_filter",
    )

timestamps = pd.concat(
    [
        energy["timestamp"] if "timestamp" in energy.columns else pd.Series(dtype="datetime64[ns]"),
        traffic["timestamp"] if "timestamp" in traffic.columns else pd.Series(dtype="datetime64[ns]"),
        environment["timestamp"] if "timestamp" in environment.columns else pd.Series(dtype="datetime64[ns]"),
    ],
    ignore_index=True,
).dropna()

if timestamps.empty:
    start_date = end_date = pd.Timestamp.today().date()
else:
    start_date = timestamps.min().date()
    end_date = timestamps.max().date()

with filter_start:
    selected_start = st.date_input("From", value=start_date, min_value=start_date, max_value=end_date)

with filter_end:
    selected_end = st.date_input("To", value=end_date, min_value=start_date, max_value=end_date)

with filter_reset:
    st.write("")
    st.write("")
    if st.button("Reset", use_container_width=True):
        st.session_state.reset_filters = True
        st.rerun()

if selected_start > selected_end:
    st.warning("The start date must be before or equal to the end date.")
    selected_start, selected_end = selected_end, selected_start

start_time = pd.Timestamp(selected_start)
end_time = pd.Timestamp(selected_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)


def filter_by_date(data):
    if data.empty or "timestamp" not in data.columns:
        return data
    return data[(data["timestamp"] >= start_time) & (data["timestamp"] <= end_time)]


filtered_energy = apply_zone(energy, selected_zone)
filtered_traffic = apply_zone(traffic, selected_zone)
filtered_environment = apply_zone(environment, selected_zone)

if selected_building != "All buildings" and "building" in filtered_energy.columns:
    filtered_energy = filtered_energy[filtered_energy["building"] == selected_building]

filtered_energy = filter_by_date(filtered_energy)
filtered_traffic = filter_by_date(filtered_traffic)
filtered_environment = filter_by_date(filtered_environment)

analyzed, _ = detect_anomalies(filtered_energy)
summary = energy_summary(filtered_energy)
currency = lambda value: f"₹{value:,.0f}"


section = st.radio(
    "Dashboard section",
    [
        "Command Center",
        "Energy",
        "Traffic",
        "Environment",
        "Predictive Insights",
        "What-if Simulator",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="dashboard_section",
)

if section == "Command Center":
    heading("City Command Center", "A unified operational view of the selected data.")
    if has_values(filtered_energy, ["consumption_kwh", "demand_kw"]):
        metric_row(
            [
                ("Energy consumed", f'{summary["total_kwh"]:,.0f} kWh', "Selected filters"),
                ("Estimated energy cost", currency(summary["estimated_cost_inr"]), "Illustrative tariff"),
                ("Active buildings", str(summary["buildings"]), "Monitored assets"),
                ("Unusual energy readings", f'{int(analyzed["is_anomaly"].sum()):,}', "Model-flagged"),
            ]
        )
    else:
        st.info("No energy readings are available for the selected filters.")

    if not filtered_energy.empty:
        c1, c2 = st.columns([1.5, 1])
        with c1:
            hourly = (
                filtered_energy.assign(hour=filtered_energy["timestamp"].dt.floor("h"))
                .groupby("hour", as_index=False)["demand_kw"]
                .sum()
            )
            hourly = hourly.dropna(subset=["demand_kw"])
            if not hourly.empty:
                fig = px.area(
                    hourly.tail(24 * 7),
                    x="hour",
                    y="demand_kw",
                    title="City electricity demand · recent 7 days",
                )
                show_chart(fig)
        with c2:
            by_building = (
                filtered_energy.groupby("building", as_index=False)["consumption_kwh"]
                .sum()
                .dropna(subset=["consumption_kwh"])
            )
            if not by_building.empty:
                fig = px.pie(
                    by_building,
                    names="building",
                    values="consumption_kwh",
                    hole=0.62,
                    title="Energy share by building",
                )
                show_chart(fig)

    st.subheader("Operational signals")
    for recommendation in build_recommendations(filtered_energy, analyzed):
        st.warning(
            f'**{recommendation["priority"]} · {recommendation["title"]}**  '
            f'\n{recommendation["detail"]}'
        )

elif section == "Energy":
    heading("Energy Intelligence", "Consumption, demand and cost across facilities.")
    if filtered_energy.empty:
        st.info("No energy readings are available for the selected filters.")
    else:
        s = energy_summary(filtered_energy)
        metric_row(
            [
                ("Consumption", f'{s["total_kwh"]:,.0f} kWh', "Selected period"),
                ("Estimated cost", currency(s["estimated_cost_inr"]), "Mock tariff"),
                ("Average demand", f'{s["avg_demand_kw"]:,.1f} kW', "Mean interval"),
                ("Peak demand", f'{s["peak_demand_kw"]:,.1f} kW', "Maximum interval"),
            ]
        )

        daily = (
            filtered_energy.assign(date=filtered_energy["timestamp"].dt.date)
            .groupby("date", as_index=False)["consumption_kwh"]
            .sum()
            .dropna(subset=["consumption_kwh"])
        )
        if not daily.empty:
            fig = px.line(daily, x="date", y="consumption_kwh", markers=True, title="Daily electricity consumption")
            show_chart(fig)

        left, right = st.columns(2)
        with left:
            hourly = (
                filtered_energy.assign(hour=filtered_energy["timestamp"].dt.hour)
                .groupby("hour", as_index=False)["demand_kw"]
                .mean()
                .dropna(subset=["demand_kw"])
            )
            if not hourly.empty:
                fig = px.bar(hourly, x="hour", y="demand_kw", title="Average demand by hour")
                show_chart(fig)
        with right:
            scatter_data = filtered_energy.dropna(subset=["temperature_c", "demand_kw"])
            if not scatter_data.empty:
                fig = px.scatter(
                    scatter_data,
                    x="temperature_c",
                    y="demand_kw",
                    color="building",
                    title="Temperature vs electricity demand",
                )
                show_chart(fig)

        st.subheader("Latest meter readings")
        st.dataframe(
            filtered_energy.sort_values("timestamp", ascending=False).head(20),
            use_container_width=True,
            hide_index=True,
        )

elif section == "Traffic":
    heading("Traffic Intelligence", "Traffic volumes and congestion by zone.")
    if filtered_traffic.empty:
        st.info("No traffic readings are available for the selected filters.")
    else:
        latest = filtered_traffic[
            filtered_traffic["timestamp"] == filtered_traffic["timestamp"].max()
        ].dropna(how="all")
        if not latest.empty:
            metric_row(
                [
                    ("Vehicles / hour", f'{safe_sum(latest, "vehicles_per_hour"):,.0f}', "Latest hour"),
                    ("Average congestion", f'{safe_mean(latest, "congestion_pct"):.1f}%', "Across zones"),
                    ("Average speed", f'{safe_mean(latest, "avg_speed_kmph"):.1f} km/h', "Across zones"),
                ]
            )

        chart_data = filtered_traffic.dropna(subset=["timestamp", "vehicles_per_hour"])
        if not chart_data.empty:
            fig = px.line(
                chart_data,
                x="timestamp",
                y="vehicles_per_hour",
                color="zone",
                title="Traffic volume by zone",
            )
            show_chart(fig)

        st.dataframe(
            latest.dropna(how="all", axis=1),
            use_container_width=True,
            hide_index=True,
        )

elif section == "Environment":
    heading("Environment Intelligence", "Air quality and environmental indicators.")
    if filtered_environment.empty:
        st.info("No environmental readings are available for the selected filters.")
    else:
        latest = filtered_environment[
            filtered_environment["timestamp"] == filtered_environment["timestamp"].max()
        ].dropna(how="all")
        if not latest.empty:
            metric_row(
                [
                    ("Average AQI", f'{safe_mean(latest, "aqi"):,.0f}', "Latest hour"),
                    ("Average PM2.5", f'{safe_mean(latest, "pm25"):.1f} µg/m³', "Across zones"),
                    ("Average temperature", f'{safe_mean(latest, "temperature_c"):.1f} °C', "Across zones"),
                    ("Average noise", f'{safe_mean(latest, "noise_db"):.1f} dB', "Across zones"),
                ]
            )

        chart_data = filtered_environment.dropna(subset=["timestamp", "aqi"])
        if not chart_data.empty:
            fig = px.line(
                chart_data,
                x="timestamp",
                y="aqi",
                color="zone",
                title="Air quality index by zone",
            )
            show_chart(fig)

        scatter_data = filtered_environment.dropna(subset=["pm25", "aqi"])
        if not scatter_data.empty:
            fig = px.scatter(
                scatter_data,
                x="pm25",
                y="aqi",
                color="zone",
                title="PM2.5 vs AQI",
            )
            show_chart(fig)

elif section == "Predictive Insights":
    heading("Predictive Insights", "Forecasting and anomaly signals for selected readings.")
    if filtered_energy.empty:
        st.info("No energy readings are available for the selected filters.")
    else:
        with st.spinner("Training demand forecast model..."):
            try:
                forecast, model, mae = forecast_demand(filtered_energy, horizon_hours=24)
                st.metric(
                    "Holdout mean absolute error",
                    f"{mae:.2f} kW",
                    help="Historical holdout evaluation; not a guarantee of future accuracy.",
                )
                historical = (
                    filtered_energy.assign(
                        timestamp=filtered_energy["timestamp"].dt.floor("h")
                    )
                    .groupby("timestamp", as_index=False)["demand_kw"]
                    .sum()
                    .tail(72)
                )
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=historical["timestamp"],
                        y=historical["demand_kw"],
                        name="Historical",
                        mode="lines",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=forecast["timestamp"],
                        y=forecast["predicted_demand_kw"],
                        name="Forecast",
                        mode="lines+markers",
                    )
                )
                fig.update_layout(
                    title="Next 24 hours · city demand forecast",
                    template="plotly_white",
                    xaxis_title="Time",
                    yaxis_title="Demand (kW)",
                )
                show_chart(fig)
            except Exception as exc:
                st.error(f"Forecast could not be generated: {exc}")

    st.subheader("Anomaly detection · Isolation Forest")
    if "is_anomaly" in analyzed.columns:
        flagged = analyzed[analyzed["is_anomaly"]].sort_values(
            "anomaly_score", ascending=False
        )
        st.metric("Flagged readings", f"{len(flagged):,}")
        available_columns = [
            column
            for column in (
                "timestamp",
                "building",
                "demand_kw",
                "temperature_c",
                "occupancy_pct",
                "anomaly_score",
            )
            if column in flagged.columns
        ]
        if not flagged.empty:
            st.dataframe(
                flagged[available_columns].head(100),
                use_container_width=True,
                hide_index=True,
            )
    st.caption("Isolation Forest flags unusual patterns; it does not diagnose equipment failures.")

elif section == "What-if Simulator":
    heading("What-if Simulator", "Explore how assumptions change estimated electricity use.")
    st.info("Transparent demonstration formula, not an engineering-grade load model.")
    baseline = st.number_input(
        "Baseline daily consumption (kWh)",
        min_value=100.0,
        value=4200.0,
        step=100.0,
    )
    occupancy = st.slider("Building occupancy (%)", 10, 100, 80, 5)
    cooling = st.slider("Cooling intensity (%)", 30, 100, 100, 5)
    hours = st.slider("Operating hours per day", 4, 24, 12)
    simulated = simulate_energy(baseline, occupancy, cooling, hours)
    difference = baseline - simulated
    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated consumption", f"{simulated:,.0f} kWh/day")
    c2.metric("Difference vs baseline", f"{difference:+,.0f} kWh/day")
    c3.metric("Estimated cost at ₹8.50/kWh", currency(simulated * 8.5))
    st.progress(min(1.0, simulated / baseline))

st.divider()
st.caption("ORBIT AI · Local prototype · Synthetic data only")
