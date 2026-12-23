import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

FEATURES = ["hour", "day_of_week", "is_weekend", "temperature_c", "occupancy_pct"]

def prepare_energy_features(df):
    # Preserve the input and derive calendar features used by both models.
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["timestamp", "demand_kw", "temperature_c", "occupancy_pct"])
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.dropna(subset=["timestamp"])
    for column in ("demand_kw", "temperature_c", "occupancy_pct"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["hour"] = data["timestamp"].dt.hour + data["timestamp"].dt.minute / 60
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    return data

def detect_anomalies(df, contamination=0.015):
    # Isolation Forest treats low-density readings as potential anomalies.
    data = prepare_energy_features(df)
    required = ["demand_kw", "temperature_c", "occupancy_pct", "hour"]
    if data.empty or not set(required).issubset(data.columns):
        data["anomaly_prediction"] = pd.Series(index=data.index, dtype="float64")
        data["anomaly_score"] = pd.Series(index=data.index, dtype="float64")
        data["is_anomaly"] = pd.Series(index=data.index, dtype="bool")
        return data, None
    features = data[["demand_kw", "temperature_c", "occupancy_pct", "hour"]].fillna(0)
    model = IsolationForest(
        n_estimators=150, contamination=contamination, random_state=42
    )
    data["anomaly_prediction"] = model.fit_predict(features)
    data["anomaly_score"] = -model.score_samples(features)
    data["is_anomaly"] = data["anomaly_prediction"] == -1
    return data, model

def forecast_demand(df, horizon_hours=24):
    data = prepare_energy_features(df)
    if data.empty:
        raise ValueError("No valid energy readings are available for forecasting.")
    data["timestamp"] = data["timestamp"].dt.floor("h")
    # Combine all building readings into one city-level hourly series.
    grouped = data.groupby("timestamp", as_index=False).agg(
        demand_kw=("demand_kw", "sum"),
        temperature_c=("temperature_c", "mean"),
        occupancy_pct=("occupancy_pct", "mean")
    )
    grouped["hour"] = grouped["timestamp"].dt.hour
    grouped["day_of_week"] = grouped["timestamp"].dt.dayofweek
    grouped["is_weekend"] = (grouped["day_of_week"] >= 5).astype(int)
    x = grouped[FEATURES]
    y = grouped["demand_kw"]
    if len(grouped) < 30:
        raise ValueError("At least 30 hourly observations are required for forecasting.")
    # Keep the newest observations out of training for a chronological holdout.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )
    model = RandomForestRegressor(
        n_estimators=120, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    model.fit(x_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(x_test))
    last = grouped.iloc[-1]["timestamp"]
    future_times = pd.date_range(last + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    # Use recent averages as transparent assumptions for future temperature and occupancy.
    recent_temp = float(grouped["temperature_c"].tail(24).mean())
    recent_occupancy = float(grouped["occupancy_pct"].tail(24).mean())
    future = pd.DataFrame({
        "hour": future_times.hour,
        "day_of_week": future_times.dayofweek,
        "is_weekend": (future_times.dayofweek >= 5).astype(int),
        "temperature_c": recent_temp,
        "occupancy_pct": recent_occupancy,
    })
    predictions = np.maximum(0, model.predict(future))
    result = pd.DataFrame({"timestamp": future_times, "predicted_demand_kw": predictions})
    return result, model, float(mae)

def energy_summary(df):
    # Calculate totals and key demand statistics for selected telemetry.
    if df is None or len(df) == 0:
        return {
            "total_kwh": 0.0,
            "estimated_cost_inr": 0.0,
            "avg_demand_kw": 0.0,
            "peak_demand_kw": 0.0,
            "buildings": 0,
        }
    consumption = pd.to_numeric(df.get("consumption_kwh"), errors="coerce").fillna(0)
    tariff = pd.to_numeric(df.get("tariff_inr_kwh"), errors="coerce").fillna(0)
    demand = pd.to_numeric(df.get("demand_kw"), errors="coerce")
    buildings = df["building"].dropna() if "building" in df.columns else pd.Series(dtype="object")
    total = float(consumption.sum())
    cost = float((consumption * tariff).sum())
    return {
        "total_kwh": total,
        "estimated_cost_inr": cost,
        "avg_demand_kw": float(demand.mean()) if demand.notna().any() else 0.0,
        "peak_demand_kw": float(demand.max()) if demand.notna().any() else 0.0,
        "buildings": int(buildings.nunique()),
    }

def build_recommendations(df, anomalies):
    # Rank the strongest operational signals into concise review actions.
    recs = []
    if df is None or len(df) == 0:
        return recs
    by_building = df.assign(
        consumption_kwh=pd.to_numeric(df.get("consumption_kwh"), errors="coerce").fillna(0)
    ).dropna(subset=["building"]).groupby("building")["consumption_kwh"].sum()
    by_building = by_building[by_building > 0].sort_values(ascending=False)
    if not by_building.empty:
        top = by_building.index[0]
        recs.append({
            "priority": "Review",
            "title": f"Review high-use building: {top}",
            "detail": f"{top} accounts for {by_building.iloc[0] / max(by_building.sum(), 1) * 100:.1f}% "
                      "of recorded electricity use. Compare its operating schedule and equipment load."
        })
    count = int(anomalies["is_anomaly"].sum()) if anomalies is not None and "is_anomaly" in anomalies else 0
    if count:
        recs.append({
            "priority": "Investigate",
            "title": f"Investigate {count} unusual readings",
            "detail": "Check meter quality, occupancy changes, cooling equipment and operating schedules. "
                      "An anomaly is a signal for investigation, not proof of a fault."
        })
    timestamps = pd.to_datetime(df.get("timestamp"), errors="coerce").dropna()
    if not timestamps.empty:
        peak_hour = int(timestamps.dt.hour.mode().iloc[0])
        recs.append({
            "priority": "Optimize",
            "title": "Review peak operating periods",
            "detail": f"Review schedules and discretionary loads around the most frequently observed hour ({peak_hour}:00)."
        })
    return recs
