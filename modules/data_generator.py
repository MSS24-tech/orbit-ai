from pathlib import Path
import numpy as np
import pandas as pd

BUILDINGS = {
    "IT Office": {"base": 34, "weight": 0.24},
    "Data Center": {"base": 96, "weight": 0.48},
    "Cafeteria": {"base": 15, "weight": 0.09},
    "Training Center": {"base": 19, "weight": 0.11},
    "Parking Facility": {"base": 12, "weight": 0.08},
}
ZONES = ["Central", "North", "East", "South", "West"]

def generate_energy_data(days=45, seed=42):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("15min"),
        periods=days * 96,
        freq="15min"
    )
    rows = []
    for building, config in BUILDINGS.items():
        for ts in timestamps:
            hour = ts.hour + ts.minute / 60
            weekday_factor = 0.82 if ts.dayofweek >= 5 else 1.0
            # Offices rise during business hours; data centres remain comparatively steady.
            if building == "Data Center":
                profile = 0.92 + 0.08 * np.sin((hour - 6) * np.pi / 12)
            elif building == "Parking Facility":
                profile = 0.45 + 0.55 * np.exp(-((hour - 17) / 4) ** 2)
            else:
                profile = 0.42 + 0.58 * np.exp(-((hour - 13) / 5) ** 2)
            occupancy = int(np.clip(
                (18 + 78 * np.exp(-((hour - 13) / 5) ** 2)) *
                (0.35 if ts.dayofweek >= 5 else 1) + rng.normal(0, 5), 0, 100
            ))
            temperature = 27 + 5 * np.sin((hour - 8) * np.pi / 12) + rng.normal(0, 1.1)
            demand_kw = config["base"] * profile * weekday_factor
            if building != "Data Center":
                demand_kw *= (0.55 + occupancy / 220)
            demand_kw *= 1 + max(temperature - 28, 0) * 0.012
            demand_kw = max(1.0, demand_kw + rng.normal(0, config["base"] * 0.045))
            # A small number of synthetic abnormal events for anomaly-model testing.
            anomaly = rng.random() < 0.0025
            if anomaly:
                demand_kw *= rng.uniform(1.8, 2.8)
            voltage = 230 + rng.normal(0, 3.2)
            current = demand_kw * 1000 / max(voltage * 0.92, 1)
            power_factor = float(np.clip(rng.normal(0.93, 0.025), 0.82, 0.99))
            rows.append({
                "timestamp": ts, "building": building,
                "zone": ZONES[list(BUILDINGS).index(building)],
                "consumption_kwh": round(demand_kw * 0.25, 4),
                "demand_kw": round(demand_kw, 3),
                "voltage_v": round(voltage, 2),
                "current_a": round(current, 2),
                "power_factor": round(power_factor, 3),
                "temperature_c": round(temperature, 2),
                "occupancy_pct": occupancy,
                "tariff_inr_kwh": 8.5 if 9 <= hour < 18 else 6.5,
                "synthetic_anomaly": int(anomaly),
            })
    return pd.DataFrame(rows)

def generate_traffic_data(days=14, seed=17):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=days*24, freq="h")
    rows = []
    for ts in timestamps:
        rush = 1.8 if ts.hour in range(8, 11) or ts.hour in range(17, 20) else 0.8
        for zone in ZONES:
            vehicles = max(0, int(rng.normal(420 * rush, 55)))
            rows.append({"timestamp": ts, "zone": zone, "vehicles_per_hour": vehicles,
                         "congestion_pct": min(100, round(vehicles / 8, 1)),
                         "avg_speed_kmph": round(max(8, 52 - vehicles / 18 + rng.normal(0, 3)), 1)})
    return pd.DataFrame(rows)

def generate_environment_data(days=14, seed=29):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=days*24, freq="h")
    rows = []
    for ts in timestamps:
        for zone in ZONES:
            traffic_effect = 1.25 if ts.hour in range(8, 11) or ts.hour in range(17, 20) else 0.8
            rows.append({"timestamp": ts, "zone": zone,
                         "aqi": int(np.clip(rng.normal(72*traffic_effect, 13), 20, 220)),
                         "pm25": round(max(2, rng.normal(28*traffic_effect, 7)), 1),
                         "temperature_c": round(rng.normal(29, 3), 1),
                         "noise_db": round(rng.normal(57*traffic_effect, 5), 1)})
    return pd.DataFrame(rows)

def ensure_datasets(data_dir="data"):
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    energy_file = path / "energy_readings.csv"
    traffic_file = path / "traffic_readings.csv"
    environment_file = path / "environment_readings.csv"
    if not energy_file.exists():
        generate_energy_data().to_csv(energy_file, index=False)
    if not traffic_file.exists():
        generate_traffic_data().to_csv(traffic_file, index=False)
    if not environment_file.exists():
        generate_environment_data().to_csv(environment_file, index=False)
    return energy_file, traffic_file, environment_file
