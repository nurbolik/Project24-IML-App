"""Contract tests for the saved model.

Run from the repository root:  pytest -q
If model.joblib is not there yet, the model tests are skipped with a clear message.
"""
import os
import numpy as np
import pandas as pd
import pytest

RAW_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

TYPICAL = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3",
    "Pstatus": "T", "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other",
    "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes",
    "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 1, "health": 5, "absences": 0,
}

MODEL_PATH = "model.joblib"
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="model.joblib not provided yet")


@pytest.fixture(scope="module")
def model():
    import joblib
    return joblib.load(MODEL_PATH)


def test_single_row_returns_a_grade(model):
    pred = model.predict(pd.DataFrame([TYPICAL], columns=RAW_COLUMNS))
    assert len(pred) == 1
    assert 0 <= float(pred[0]) <= 20


def test_130_rows_return_finite_predictions(model):
    df = pd.read_csv("student-por.csv", sep=";")
    x = df[RAW_COLUMNS].head(130)
    pred = np.asarray(model.predict(x), dtype=float)
    assert pred.shape == (130,)
    assert np.isfinite(pred).all()


def test_edge_values_do_not_crash(model):
    low = dict(TYPICAL, age=15, absences=0, failures=0, Medu=0, Fedu=0)
    high = dict(TYPICAL, age=22, absences=32, failures=3, Medu=4, Fedu=4)
    x = pd.DataFrame([low, high], columns=RAW_COLUMNS)
    pred = np.asarray(model.predict(x), dtype=float)
    assert pred.shape == (2,)
    assert np.isfinite(pred).all()


def test_one_row_prediction_matches_batch(model):
    # The app predicts one row at a time: one-hot with drop_first must be the same
    # as for a batch, otherwise a single input gets a different prediction.
    df = pd.read_csv("student-por.csv", sep=";")
    x = df[RAW_COLUMNS].tail(20)
    batch = np.asarray(model.predict(x), dtype=float)
    single = np.array([float(model.predict(x.iloc[[i]])[0]) for i in range(len(x))])
    assert np.allclose(batch, single, atol=1e-6)


def test_metrics_match_the_report(model):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    df = pd.read_csv("student-por.csv", sep=";")
    x, y = df[RAW_COLUMNS], df["G3"]
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    pred = model.predict(x_test)
    assert abs(float(np.sqrt(mean_squared_error(y_test, pred))) - 2.8088) < 0.02
    assert abs(float(mean_absolute_error(y_test, pred)) - 2.0483) < 0.02
    assert abs(float(r2_score(y_test, pred)) - 0.1910) < 0.02
