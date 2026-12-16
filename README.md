# Student Final Grade Predictor — Project 24

Streamlit web app that predicts a student's final grade (G3, 0–20) in the
Portuguese language course from study habits, family background and school history.
The saved model is a **Support Vector Regression (RBF kernel)** with the same
preprocessing used in our Week 2 notebook.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the shown address in a browser. The app needs `model.joblib` in the same folder.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: inputs, Predict button, result |
| `model.joblib` | Trained scikit-learn Pipeline (raw inputs → 42 features → SVR) |
| `requirements.txt` | Pinned library versions |
| `MODEL_CONTRACT.md` | Exact input contract for the modelling notebook |
| `check_model.py` | Verifies the saved model reproduces our reported metrics |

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

## Team 24

| Member | Role |
|---|---|
| Abu Nurbol | Lead, EDA, app, deployment |
| Abdimanap Nurzhan | Modelling, saved model |
| Abdikarim Dosbol | Inputs, demo examples |
| Tursyn Akhad | Demo script, Q&A |

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Streamlit Community Cloud → New app → choose the repo, branch `main`, file `app.py`.
3. Open the link on a phone, without logging in.
4. Free apps sleep after inactivity: open the app 15–30 minutes before the demo.
