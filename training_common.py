"""Shared setup for every model notebook of Part B, so all models are trained and compared the same way.

- load_split()      -> the training and validation sets (split by time, the same for every model)
- time_folds()      -> the cross-validation folds used for hyper-parameter tuning, inside the training set only
- SCORING           -> the metric that tuning maximises
- evaluate()        -> the metrics reported for every model on train and validation
- baselines()       -> the two simple rules from Part A that every model must beat

The validation set is NOT used for tuning or for any decision; it is opened once per model, at the end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from features import MODEL_INPUTS, model_matrix

BASE_DIR = Path(__file__).resolve().parent
FINAL_DATASET = BASE_DIR / "data" / "processed" / "final_dataset.csv"
SENSED_DATA = BASE_DIR / "data" / "raw" / "sensed_data.csv"
MODEL_DIR = BASE_DIR / "models"
TARGET = "RainTomorrow"

# Validation = the last 12 months of labelled days (every season of every city once),
# the period closest to the test days (from 2026-11-25). Training = every earlier day.
VALIDATION_START = "2025-11-24"
# First day of the training period, chosen in model_training.ipynb section 1 (by time_folds, not by validation)
TRAIN_START = "2010-01-01"

# Tuning metric. The final predictions are graded by accuracy, and the classes are only mildly
# unbalanced (about 64:36), so accuracy is maximised; AUC, F1, recall and precision are reported next to it.
SCORING = "accuracy"
RANDOM_STATE = 0


def load_final(path: Path = FINAL_DATASET) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def load_split(train_start: str = TRAIN_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, validation) tables: location, date, features, RainTomorrow. Sorted by date, index reset."""
    df = load_final().sort_values(["date", "location"]).reset_index(drop=True)
    is_valid = df["date"] >= VALIDATION_START
    train = df[~is_valid & (df["date"] >= train_start)].reset_index(drop=True)
    valid = df[is_valid].reset_index(drop=True)
    return train, valid


def xy(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs (features + city 0/1 columns) and the target."""
    return model_matrix(table), table[TARGET]


def time_folds(train: pd.DataFrame, n_years: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining folds for tuning: the last n_years years of the TRAINING set, one at a time.

    Each fold tests on one year (24.11 to 23.11, like the validation year) and trains on everything
    before it, so a model is never tested on a day that is earlier than a day it was trained on.
    Pass the result as cv= to GridSearchCV / RandomizedSearchCV / cross_validate.
    """
    end = pd.Timestamp(VALIDATION_START)
    folds = []
    for k in range(n_years, 0, -1):
        test_start, test_end = end - pd.DateOffset(years=k), end - pd.DateOffset(years=k - 1)
        tr = np.flatnonzero(train["date"] < test_start)
        te = np.flatnonzero((train["date"] >= test_start) & (train["date"] < test_end))
        folds.append((tr, te))
    return folds


def evaluate(model, table: pd.DataFrame, name: str = "") -> dict:
    """Accuracy (the tuned metric) and the other metrics of a fitted model on one table."""
    X, y = xy(table)
    pred = model.predict(X)
    row = {"set": name, "accuracy": accuracy_score(y, pred), "F1 (rain)": f1_score(y, pred),
           "recall (rain)": recall_score(y, pred), "precision (rain)": precision_score(y, pred, zero_division=0)}
    if hasattr(model, "predict_proba"):
        row["AUC"] = roc_auc_score(y, model.predict_proba(X)[:, 1])
    return row


def train_valid_report(model, train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([evaluate(model, train, "train"), evaluate(model, valid, "validation")]).set_index("set").round(3)


def baselines(table: pd.DataFrame) -> pd.Series:
    """Accuracy of the two rules from Part A: 'never rain' and 'tomorrow like today' (rain today >= 1 mm)."""
    y = table[TARGET]
    return pd.Series({"always 'no rain'": (y == 0).mean(),
                      "tomorrow like today": ((table["precipitation_sum"] >= 1.0).astype(int) == y).mean()}).round(3)


__all__ = ["MODEL_INPUTS", "SCORING", "RANDOM_STATE", "TARGET", "VALIDATION_START", "TRAIN_START", "MODEL_DIR",
           "load_final", "load_split", "xy", "time_folds", "evaluate", "train_valid_report", "baselines"]
