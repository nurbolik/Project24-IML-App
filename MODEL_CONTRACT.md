# MODEL CONTRACT — what Nurzhan delivers

The app already exists (`app.py`). It builds a DataFrame with the 30 raw columns
below and calls `model.predict(...)`. So `model.joblib` must be a **scikit-learn
Pipeline** that accepts exactly this raw DataFrame and returns one predicted G3.

## Requirements

1. Train on the same data as the report: `student-por.csv`, target `G3`,
   exclude `G1`, `G2`. Same split: `train_test_split(X, y, test_size=0.2, random_state=42)`
   where `X` is the 30 raw columns below.
2. The Pipeline must include the full preprocessing chain:
   - map 13 binary columns to 0/1 (`school`, `sex`, `address`, `famsize`, `Pstatus`,
     `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`);
   - one-hot `Mjob`, `Fjob`, `reason`, `guardian` with `drop_first=True`;
   - add `parent_edu = (Medu + Fedu) / 2`, `total_alcohol = Dalc + Walc`,
     `is_repeater = (failures > 0)` as int;
   - `StandardScaler` on **all 42 encoded columns**, fitted on train only;
   - `SVR(kernel="rbf", C=1.0, epsilon=0.1)`.

   Important: in Week 3 the model was `make_pipeline(StandardScaler(), SVR(...))`,
   so the scaler was applied to all 42 columns of the Week-2 export (the 15 numeric
   ones were already scaled, the dummies were 0/1). Scaling all 42 features in the
   deployment pipeline reproduces the reported numbers exactly. Scaling only the 15
   numeric ones gives RMSE 2.8597 instead of 2.8088 — checked, do not do that.
   `check_model.py` verifies this automatically.
3. **No retraining in the app** — `app.py` only loads `model.joblib` and predicts.
4. Saved with the same library versions as `requirements.txt`:
   scikit-learn 1.9.1, pandas 2.3.3, numpy 2.5.3, joblib 1.6.0.
5. File name: `model.joblib`, placed in the root next to `app.py`.
6. **Pickling warning:** if the Pipeline uses a custom function or a custom
   transformer, it must be defined in a `.py` file that is committed to the repo
   (for example `preprocessing.py`) and imported by its module name. A function
   defined inside the notebook (`__main__`) cannot be loaded by the app and
   `joblib.load` will fail. Easiest safe option: use only built-in sklearn steps
   (ColumnTransformer / OneHotEncoder / StandardScaler / SimpleImputer /
   FunctionTransformer) or a small module in the repo.

## Columns and allowed values (order = order in `student-por.csv`)

| Column | Values |
|---|---|
| school | GP, MS |
| sex | F, M |
| age | 15–22 |
| address | U, R |
| famsize | GT3, LE3 |
| Pstatus | T, A |
| Medu | 0–4 |
| Fedu | 0–4 |
| Mjob | at_home, health, other, services, teacher |
| Fjob | at_home, health, other, services, teacher |
| reason | course, home, other, reputation |
| guardian | father, mother, other |
| traveltime | 1–4 |
| studytime | 1–4 |
| failures | 0–3 |
| schoolsup | no, yes |
| famsup | no, yes |
| paid | no, yes |
| activities | no, yes |
| nursery | no, yes |
| higher | no, yes |
| internet | no, yes |
| romantic | no, yes |
| famrel | 1–5 |
| freetime | 1–5 |
| goout | 1–5 |
| Dalc | 1–5 |
| Walc | 1–5 |
| health | 1–5 |
| absences | 0–32 |

All 30 are present in the app form: 10 main fields on the page and the other 20 in the
"More details (optional)" expander, each pre-filled with the most frequent value.

## Check before sending

```bash
python check_model.py
```

It should print `OK` and the metrics: RMSE 2.8088, MAE 2.0483, R² 0.1910 (tolerance ±0.02).
If the numbers differ, the preprocessing order or the split is different — do not send
the model until it matches.

## What to send back

- `model.joblib`
- one line: "check_model.py passed" + the three metrics
