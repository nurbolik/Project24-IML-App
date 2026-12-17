"""Preprocessing for the Student Performance model (Project 24).

The saved Pipeline contains this transformer, so the app can accept raw
student-por.csv columns instead of the 42 encoded features.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

RAW_COLUMNS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures",
    "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

BINARY_MAPS = {
    "school": {"GP": 1, "MS": 0},
    "sex": {"F": 1, "M": 0},
    "address": {"U": 1, "R": 0},
    "famsize": {"GT3": 1, "LE3": 0},
    "Pstatus": {"T": 1, "A": 0},
}
for _col in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]:
    BINARY_MAPS[_col] = {"yes": 1, "no": 0}

NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]

# Fixed category order: otherwise pd.get_dummies(drop_first=True) drops the first
# category *seen in the current batch*, so a single-row input would be encoded
# differently from a 130-row batch (the app predicts one row at a time).
NOMINAL_CATEGORIES = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}

ENGINEERED = ["parent_edu", "total_alcohol", "is_repeater"]


class StudentPreprocessing(BaseEstimator, TransformerMixin):
    def _engineer(self, X):
        df = pd.DataFrame(X).copy()
        df["parent_edu"] = (df["Medu"].astype(float) + df["Fedu"].astype(float)) / 2
        df["total_alcohol"] = df["Dalc"].astype(int) + df["Walc"].astype(int)
        df["is_repeater"] = (df["failures"].astype(int) > 0).astype(int)
        return df

    def _encode(self, X):
        df = self._engineer(X)
        for col, mapping in BINARY_MAPS.items():
            df[col] = df[col].map(mapping)
        for col, categories in NOMINAL_CATEGORIES.items():
            df[col] = pd.Categorical(df[col], categories=categories)
        df = pd.get_dummies(df, columns=NOMINAL, drop_first=True, dtype=int)
        return df

    def fit(self, X, y=None):
        df = self._encode(X)
        self.encoded_columns_ = list(df.columns)
        self.scaler_ = StandardScaler().fit(df.to_numpy(dtype=float))
        return self

    def transform(self, X):
        df = self._encode(X).reindex(columns=self.encoded_columns_, fill_value=0)
        values = self.scaler_.transform(df.to_numpy(dtype=float))
        out = pd.DataFrame(values, columns=self.encoded_columns_, index=df.index)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.encoded_columns_, dtype=object)
