# Student Final Grade Predictor — Project 24

**Live app:** https://project24-grade-predictor.streamlit.app/

Streamlit web app that predicts a student's final grade (G3, 0–20) in the
Portuguese language course from study habits, family background and school history.
The saved model is a **Support Vector Regression (RBF kernel)** with the same
preprocessing used in our Week 2 notebook; it does not retrain, it only loads
`model.joblib`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the shown address in a browser. The app needs `model.joblib` in the same folder.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: 30 inputs, two demo presets, Predict button, result |
| `preprocessing.py` | Encoder/feature-engineering transformer used inside the Pipeline |
| `train_model.py` | Rebuilds `model.joblib` from `student-por.csv` (same split, same SVR) |
| `model.joblib` | Trained scikit-learn Pipeline (raw inputs → 42 features → SVR) |
| `requirements.txt` | Pinned library versions |
| `check_model.py` | Verifies the saved model reproduces our reported metrics |
| `tests/test_model.py` | pytest checks: output range, shape, edge values, single-row = batch, metrics |
| `MODEL_CONTRACT.md` | Input contract: 30 raw columns, defaults, preprocessing chain |
| `student-por.csv` | Dataset (also used by `train_model.py` and `check_model.py`) |

## Model

| | |
|---|---|
| Algorithm | SVR (RBF kernel, C = 1.0, epsilon = 0.1) |
| Dataset | UCI Student Performance (id 320), `student-por.csv` |
| Size | 649 students, 30 non-grade columns |
| Target | G3, final grade 0–20 |
| Features | 42 after encoding and feature engineering |
| Test RMSE | 2.8088 |
| Test MAE | 2.0483 |
| Test R² | 0.1910 |
| 5-fold CV RMSE | 2.7023 ± 0.3620 |

The model is trained on 519 students and evaluated on 130 held-out students.
Preprocessing: 13 binary mappings, one-hot for Mjob/Fjob/reason/guardian
(`drop_first=True`), three engineered features (`parent_edu`, `total_alcohol`,
`is_repeater`), `StandardScaler` fitted on the training rows only.
G1 and G2 are excluded on purpose.

Two demo presets are built into the app (buttons above the form):
- **Example 1** — a student with no failed classes → prediction 14.5
- **Example 2** — a student with two past failures, low study time → prediction 8.9

## After a prediction

- **Pass-mark verdict** — below 10 the app shows "Below the usual pass mark of 10.
  This student may need support.", otherwise "At or above the usual pass mark of 10."
  (The prediction is a screening signal, not a decision.)
- **What-if view** — choose one field (`failures`, `studytime`, `absences`, `goout`)
  and the app shows the prediction for each value of that field while every other
  input stays the same. The model is not refitted; the same `model.predict` is
  called on a few modified rows. The value you entered is highlighted.

## Checks

```bash
python check_model.py     # prints 2.8088 / 2.0483 / 0.1910 and OK
python -m pytest -q       # 5 passed
```

`tests/test_model.py` also checks that a single-row prediction equals the same row
predicted inside a batch. This caught a real bug: `pd.get_dummies(drop_first=True)`
drops the first category seen in the batch, so a one-row input was encoded
differently; the app always predicts one row at a time. The fix is fixed category
orders in `preprocessing.NOMINAL_CATEGORIES`.

## Team 24

| Member | Contribution |
|---|---|
| Abu Nurbol | Lead, EDA, app, deployment, final submission |
| Abdimanap Nurzhan | Modelling, cross-validation, error analysis |
| Abdikarim Dosbol | Report, demo examples, inputs |
| Tursyn Akhad | Presentation, demo script, Q&A |

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Streamlit Community Cloud → New app → choose the repo, branch `main`, file `app.py`.
3. Open the link on a phone, without logging in.
4. Free apps sleep after inactivity: open the app 15–30 minutes before the demo.
