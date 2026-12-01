"""Check permutation importance for the saved regression pipeline."""
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
ROOT = Path(__file__).resolve().parents[1]
DROP_FEATURES = [
    "tyre_id",
    "current_tread_depth_mm",
    "wear_rate",
    "remaining_tread_mm",
    "premature_wear",
]


def run():
    df = pd.read_csv(ROOT / "data/raw/tyre_data.csv")
    features = [c for c in df.columns if c not in DROP_FEATURES]
    X = df[features]
    y = df["remaining_tread_mm"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = joblib.load(ROOT / "models/regression_pipeline.joblib")
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )

    imp = pd.Series(result.importances_mean, index=features).sort_values()
    out = ROOT / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)

    imp.plot(kind="barh", title="Permutation importance (MAE)")
    plt.tight_layout()
    plt.savefig(out / "permutation_importance.png")
    plt.close()

    print(imp.sort_values(ascending=False))


if __name__ == "__main__":
    run()
