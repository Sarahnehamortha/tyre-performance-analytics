"""Fit the regression and classification models used in the project."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.preprocessing import build_preprocessor, validate_data

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/"data/raw/tyre_data.csv"
MODEL_DIR=ROOT/"models"
REPORT=ROOT/"reports/metrics.json"

DROP_FEATURES = [
    "tyre_id",
    "current_tread_depth_mm",
    "wear_rate",
    "remaining_tread_mm",
    "premature_wear",
]

def run_training():
    if not RAW.exists():
        from src.data_generation import generate_data
        RAW.parent.mkdir(parents=True, exist_ok=True)
        generate_data().to_csv(RAW, index=False)

    df = pd.read_csv(RAW)
    validate_data(df)

    features = [c for c in df.columns if c not in DROP_FEATURES]
    X = df[features]
    reg_y = df["remaining_tread_mm"]
    clf_y = df["premature_wear"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, reg_y, test_size=0.2, random_state=42
    )
    pre = build_preprocessor(X_train)
    regressors = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    }

    metrics = {"regression": {}, "classification": {}}
    best_reg = None
    best_reg_mae = float("inf")

    for name, model in regressors.items():
        pipe = Pipeline([("preprocess", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        model_metrics = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(mean_squared_error(y_test, pred) ** 0.5),
            "R2": float(r2_score(y_test, pred)),
        }
        metrics["regression"][name] = model_metrics
        if model_metrics["MAE"] < best_reg_mae:
            best_reg_mae = model_metrics["MAE"]
            best_reg = pipe

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, clf_y, test_size=0.2, random_state=42, stratify=clf_y
    )
    pre_c = build_preprocessor(X_train_c)
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1500),
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
    }

    best_clf = None
    best_clf_f1 = -1

    for name, model in classifiers.items():
        pipe = Pipeline([("preprocess", pre_c), ("model", model)])
        pipe.fit(X_train_c, y_train_c)
        pred = pipe.predict(X_test_c)

        model_metrics = {
            "Accuracy": float(accuracy_score(y_test_c, pred)),
            "Precision": float(
                precision_score(y_test_c, pred, zero_division=0)
            ),
            "Recall": float(recall_score(y_test_c, pred, zero_division=0)),
            "F1": float(f1_score(y_test_c, pred, zero_division=0)),
        }

        try:
            prob = pipe.predict_proba(X_test_c)[:, 1]
            model_metrics["ROC_AUC"] = float(roc_auc_score(y_test_c, prob))
        except AttributeError:
            pass

        metrics["classification"][name] = model_metrics
        if model_metrics["F1"] > best_clf_f1:
            best_clf_f1 = model_metrics["F1"]
            best_clf = pipe

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_reg, MODEL_DIR / "regression_pipeline.joblib")
    joblib.dump(best_clf, MODEL_DIR / "classification_pipeline.joblib")

    with open(REPORT, "w") as report_file:
        json.dump(metrics, report_file, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == "__main__":
    run_training()
