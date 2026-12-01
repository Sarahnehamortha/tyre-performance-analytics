"""Generate reproducible, synthetic tyre performance data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "tyre_data.csv"

def generate_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vehicle = rng.choice(
        ["Car", "SUV", "Truck", "Bus"], n, p=[0.40, 0.25, 0.25, 0.10]
    )
    road = rng.choice(
        ["Highway", "Urban", "Mixed", "Rough"],
        n,
        p=[0.35, 0.25, 0.30, 0.10],
    )
    tyre_type = rng.choice(
        ["Touring", "Performance", "Commercial", "AllTerrain"], n
    )

    initial = rng.normal(8.5, 0.35, n).clip(7.0, 10.0)
    distance = rng.gamma(3.0, 18000, n).clip(1000, 150000)
    speed = rng.normal(62, 18, n).clip(10, 130)
    load = rng.beta(2.2, 2.0, n).clip(0.05, 1.25)
    temp = rng.normal(30, 10, n).clip(-5, 65)
    pressure = rng.normal(34, 3.2, n).clip(20, 50)
    maint = rng.poisson(2, n)
    driving = rng.choice(
        ["Conservative", "Moderate", "Aggressive"],
        n,
        p=[0.25, 0.55, 0.20],
    )
    age = rng.uniform(1, 60, n)

    road_stress = np.select(
        [road == "Rough", road == "Urban", road == "Mixed"],
        [1.25, 1.12, 1.05],
        default=0.92,
    )
    drive_stress = np.select(
        [driving == "Aggressive", driving == "Moderate"],
        [1.18, 1.0],
        default=0.86,
    )
    vehicle_stress = np.select(
        [vehicle == "Truck", vehicle == "Bus", vehicle == "SUV"],
        [1.18, 1.12, 1.04],
        default=0.95,
    )
    pressure_dev = np.abs(pressure - 34)

    wear = (
        (distance / 100000) * 1.65 * road_stress * drive_stress * vehicle_stress
        + 0.012 * pressure_dev
        + 0.003 * np.maximum(temp - 35, 0)
        + 0.015 * load
        + rng.normal(0, 0.18, n)
    )
    remaining = (initial - wear).clip(1.0, initial)
    wear_rate = (initial - remaining) / (distance / 1000).clip(1)
    risk_score = (
        wear
        + 0.06 * pressure_dev
        + 0.22 * (load - 0.6)
        + 0.004 * np.maximum(temp - 35, 0)
    )
    premature = (risk_score > np.quantile(risk_score, 0.70)).astype(int)

    df = pd.DataFrame({
        "tyre_id": [f"T{i:05d}" for i in range(n)],
        "vehicle_type": vehicle,
        "tyre_type": tyre_type,
        "initial_tread_depth_mm": initial,
        "current_tread_depth_mm": remaining,
        "distance_travelled_km": distance,
        "average_speed_kmh": speed,
        "load_factor": load,
        "road_type": road,
        "temperature_c": temp,
        "pressure_psi": pressure,
        "maintenance_count": maint,
        "driving_style": driving,
        "age_months": age,
        "wear_rate": wear_rate,
        "remaining_tread_mm": remaining,
        "premature_wear": premature,
    })

    # Leave missing values in a few fields to test the imputation step.
    for col in ["average_speed_kmh", "temperature_c", "pressure_psi", "load_factor"]:
        idx = rng.choice(n, size=int(0.025 * n), replace=False)
        df.loc[idx, col] = np.nan

    return df

if __name__=="__main__":
    DATA.parent.mkdir(parents=True,exist_ok=True)
    generate_data().to_csv(DATA,index=False)
    print(f"Saved {DATA}")
