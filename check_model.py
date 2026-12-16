"""Check the saved model against the numbers reported in the Week 4 report.

Run from this folder:  python check_model.py
Requires student-por.csv in the same folder (already in the repo).
"""
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RAW_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

EXPECTED = {"rmse": 2.8088, "mae": 2.0483, "r2": 0.1910}
TOL = 0.02


def main():
    df = pd.read_csv("student-por.csv", sep=";")
    X = df[RAW_COLUMNS]
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("Test rows:", len(X_test))

    model = joblib.load("model.joblib")
    pred = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))
    print(f"RMSE {rmse:.4f}  MAE {mae:.4f}  R2 {r2:.4f}")

    ok = (
        abs(rmse - EXPECTED["rmse"]) <= TOL
        and abs(mae - EXPECTED["mae"]) <= TOL
        and abs(r2 - EXPECTED["r2"]) <= TOL
    )
    if ok:
        print("OK: the saved model matches the reported metrics.")
    else:
        print("MISMATCH: expected", EXPECTED)
        print("Check the preprocessing order, the encoding and the random_state.")
        sys.exit(1)


if __name__ == "__main__":
    main()
