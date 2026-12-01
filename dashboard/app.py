import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Tyre Performance", layout="wide")
st.title("Tyre Performance Intelligence")
st.caption("Synthetic tyre data")

data_path = ROOT / "data/raw/tyre_data.csv"
if not data_path.exists():
    st.warning(
        "No data found. Run `python -m src.data_generation` and "
        "`python -m src.train` first."
    )
    st.stop()

df = pd.read_csv(data_path)
metrics_path = ROOT / "reports/metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

a, b, c, d = st.columns(4)
a.metric("Observations", f"{len(df):,}")
b.metric("Average tread depth", f"{df.remaining_tread_mm.mean():.2f} mm")
c.metric("High-risk label rate", f"{df.premature_wear.mean()*100:.1f}%")
d.metric("Average distance", f"{df.distance_travelled_km.mean():,.0f} km")

st.subheader("Fleet overview")
left, right = st.columns(2)
left.bar_chart(df.groupby("road_type")["remaining_tread_mm"].mean())
right.bar_chart(df.groupby("vehicle_type")["remaining_tread_mm"].mean())

st.subheader("Data")
st.dataframe(df.head(100), use_container_width=True)

if metrics:
    st.subheader("Model benchmarks")
    st.json(metrics)

st.subheader("Individual tyre prediction")
reg_path = ROOT / "models/regression_pipeline.joblib"
clf_path = ROOT / "models/classification_pipeline.joblib"

if reg_path.exists() and clf_path.exists():
    reg = joblib.load(reg_path)
    clf = joblib.load(clf_path)

    with st.form("predict"):
        vehicle = st.selectbox("Vehicle type", ["Car", "SUV", "Truck", "Bus"])
        tyre = st.selectbox(
            "Tyre type", ["Touring", "Performance", "Commercial", "AllTerrain"]
        )
        initial = st.number_input("Initial tread depth (mm)", 7.0, 10.0, 8.5)
        distance = st.number_input(
            "Distance travelled (km)", 1000.0, 150000.0, 30000.0
        )
        speed = st.number_input("Average speed (km/h)", 10.0, 130.0, 60.0)
        load = st.number_input("Load factor", 0.05, 1.25, 0.6)
        road = st.selectbox("Road type", ["Highway", "Urban", "Mixed", "Rough"])
        temp = st.number_input("Temperature (°C)", -5.0, 65.0, 30.0)
        pressure = st.number_input("Pressure (PSI)", 20.0, 50.0, 34.0)
        maint = st.number_input("Maintenance count", 0, 20, 2)
        driving = st.selectbox(
            "Driving style", ["Conservative", "Moderate", "Aggressive"]
        )
        age = st.number_input("Age (months)", 1.0, 60.0, 24.0)
        submitted = st.form_submit_button("Predict")

    if submitted:
        row = pd.DataFrame([{
            "vehicle_type": vehicle,
            "tyre_type": tyre,
            "initial_tread_depth_mm": initial,
            "distance_travelled_km": distance,
            "average_speed_kmh": speed,
            "load_factor": load,
            "road_type": road,
            "temperature_c": temp,
            "pressure_psi": pressure,
            "maintenance_count": maint,
            "driving_style": driving,
            "age_months": age,
        }])

        st.metric(
            "Predicted remaining tread depth",
            f"{reg.predict(row)[0]:.2f} mm",
        )
        st.metric(
            "Premature-wear risk class",
            "Elevated" if clf.predict(row)[0] else "Lower",
        )
else:
    st.info("Train the models before using the prediction form.")
