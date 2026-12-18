"""Soft-voting ensemble used for the final model (kept in its own module so that the saved
model can be loaded by predict.py: joblib stores a reference to this class, not its code)."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone


class SoftVote:
    """Average of the predicted probability of rain of several models; predicts 1 if the average >= 0.5."""

    def __init__(self, models):
        self.models = list(models)

    def fit(self, X, y):
        self.models = [clone(m).fit(X, y) for m in self.models]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
