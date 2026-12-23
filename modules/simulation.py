def simulate_energy(baseline_kwh, occupancy_pct, cooling_intensity_pct, operating_hours):
    # Weighted factors represent base load plus occupancy, cooling, and operating time.
    factor = (
        0.55
        + (occupancy_pct / 100) * 0.25
        + (cooling_intensity_pct / 100) * 0.15
        + (operating_hours / 24) * 0.05
    )
    return max(0.0, float(baseline_kwh) * factor)
