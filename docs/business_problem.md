# Problem notes

The starting idea was to estimate how much tread is left and to flag records that
look like they have premature wear. The inputs include travel, tyre type,
vehicle, road conditions and a few maintenance fields.

There are two outputs:

- `remaining_tread_mm` is the regression target.
- `premature_wear` is a 0/1 label made from the synthetic wear rule.

The first pass is mostly exploratory. I wanted to compare a simple linear model
with random forest and histogram gradient boosting, then keep whichever result
looked reasonable in the test split.

For this data, MAE and RMSE are the main regression checks. Accuracy and F1 are
not the only useful classification measures; recall may also matter because a
missed high-risk tyre could be more costly than an extra inspection.

The target label is a proxy. It should not be treated as a real service decision.
The model was built without direct target fields such as `wear_rate`,
`current_tread_depth_mm` and `premature_wear`.

## Known limitations

- The observations are synthetic.
- Wear physics and label rules are simplified.
- Missing values are injected at random.
- The split is not temporal.
- There is no external or real-world test set.
- Good test scores would not prove that the model works on a fleet.

Before using anything similar with real records, definitions should be checked,
feature leakage should be audited again, and segment performance should be
reviewed against the existing maintenance process.
