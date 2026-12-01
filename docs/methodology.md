# Model notes

I started with mean/median and dummy baselines, then compared:

- LinearRegression and LogisticRegression
- RandomForestRegressor and RandomForestClassifier
- HistGradientBoostingRegressor and HistGradientBoostingClassifier

The linear models are useful as a sanity check. The tree models may pick up
nonlinear patterns, but they are not automatically better. The current selection
is based on test error and classification F1.

Data is split 80/20 with seed 42. Classification uses a stratified split. Numeric
fields are median-imputed and scaled; categorical fields are filled with the
common value and one-hot encoded.

This is cross-sectional synthetic data, so a random split is reasonable for the
exercise but is not a proof of future performance. Time-based or grouped splits
would make more sense for a real dataset.
