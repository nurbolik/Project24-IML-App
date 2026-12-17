"""Rebuild model.joblib from the raw dataset.

Run from the repository root:
    python train_model.py

The Pipeline accepts the raw 30 columns of student-por.csv, performs the same
encoding and feature engineering as the Week 2 notebook, scales all 42 encoded
columns and fits SVR(C=1.0, kernel="rbf", epsilon=0.1), i.e. exactly the best
model from Week 3.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from preprocessing import RAW_COLUMNS, StudentPreprocessing

TARGET = "G3"
SEED = 42


def main():
    df = pd.read_csv("student-por.csv", sep=";")
    X = df[RAW_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    model = Pipeline([
        ("preprocessing", StudentPreprocessing()),
        ("svr", SVR(kernel="rbf", C=1.0, epsilon=0.1)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))
    print(f"Test RMSE {rmse:.4f} | MAE {mae:.4f} | R2 {r2:.4f}")

    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
