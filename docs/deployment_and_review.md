# Deployment notes

This repository is set up to run locally. The preprocessing and fitted estimator
are kept in each saved pipeline, so the dashboard and API do not need to repeat
feature transformations by hand.

The usual run is:

1. Generate or replace `data/raw/tyre_data.csv`.
2. Run `python -m src.train`.
3. Start Streamlit or the API.

## Things to check before deployment

- That incoming columns match the training data.
- Missing values and out-of-range measurements.
- Model version and the data used for training.
- Calibration and whether the default threshold makes sense.
- MAE/RMSE and classification metrics on labelled follow-up data.
- Results for vehicle and road segments, rather than only the overall result.
- A previous model copy and a simple rollback path.

The current setup has no external database, authentication or scheduled
monitoring. Those should be added if this is moved beyond a local demonstration.
