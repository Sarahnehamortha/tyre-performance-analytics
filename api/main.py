"""Local prediction API. Start with: uvicorn api.main:app --reload"""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="Tyre Performance API",
    description="Local tyre wear prediction service",
)


class TyreInput(BaseModel):
    vehicle_type: str
    tyre_type: str
    initial_tread_depth_mm: float = Field(ge=7, le=10)
    distance_travelled_km: float = Field(ge=0)
    average_speed_kmh: float = Field(ge=0, le=150)
    load_factor: float = Field(ge=0, le=1.5)
    road_type: str
    temperature_c: float
    pressure_psi: float = Field(ge=10, le=60)
    maintenance_count: int = Field(ge=0)
    driving_style: str
    age_months: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "synthetic": True}


@app.post("/predict")
def predict(payload: TyreInput):
    reg_path = ROOT / "models/regression_pipeline.joblib"
    clf_path = ROOT / "models/classification_pipeline.joblib"

    if not reg_path.exists() or not clf_path.exists():
        raise HTTPException(
            503,
            "Models not trained. Run `python -m src.train` first.",
        )

    row = pd.DataFrame([payload.model_dump()])
    reg = joblib.load(reg_path)
    clf = joblib.load(clf_path)

    return {
        "remaining_tread_mm": float(reg.predict(row)[0]),
        "premature_wear_risk": int(clf.predict(row)[0]),
        "disclaimer": "Synthetic project output.",
    }
