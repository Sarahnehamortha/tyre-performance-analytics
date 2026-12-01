"""Load the saved regression model and make a couple of diagnostic plots."""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import joblib

ROOT = Path(__file__).resolve().parents[1]
DROP_FEATURES = [
    "tyre_id",
    "current_tread_depth_mm",
    "wear_rate",
    "remaining_tread_mm",
    "premature_wear",
]


def run():
    metrics_path = ROOT / "reports/metrics.json"
    if not metrics_path.exists():
        from src.train import run_training
        run_training()

    metrics = json.loads(metrics_path.read_text())
    print(json.dumps(metrics, indent=2))

    df = pd.read_csv(ROOT / "data/raw/tyre_data.csv")
    features = [c for c in df.columns if c not in DROP_FEATURES]
    X = df[features]
    y = df["remaining_tread_mm"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipe = joblib.load(ROOT / "models/regression_pipeline.joblib")
    pred = pipe.predict(X_test)

    out = ROOT / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.scatter(y_test, pred, alpha=0.35)
    plt.xlabel("Actual tread depth (mm)")
    plt.ylabel("Predicted tread depth (mm)")
    plt.title("Actual vs predicted")
    plt.tight_layout()
    plt.savefig(out / "actual_vs_predicted.png")
    plt.close()

    residuals = y_test - pred
    plt.figure()
    plt.hist(residuals, bins=30)
    plt.xlabel("Residual (mm)")
    plt.ylabel("Count")
    plt.title("Residuals")
    plt.tight_layout()
    plt.savefig(out / "residuals.png")
    plt.close()


if __name__ == "__main__":
    run()
