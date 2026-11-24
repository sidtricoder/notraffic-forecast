"""Model wrappers shared by the model notebooks and the UI.

Decisions: docs/Decisions/ADR-011 Decision Tree.md (target form).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


class ChangeFromLastHour(RegressorMixin, BaseEstimator):
    """Learn the *change* from the previous hour instead of the traffic level.

    fit:     estimator learns  y(T) - lag_1   (how much traffic moves in one hour)
    predict: lag_1 + estimator's predicted change, clipped at 0

    The model still predicts ``traffic_volume`` at T, so it is scored on the same
    target as every other model (ADR-002). ``lag_1`` is a feature available at
    prediction time, so this adds no leakage. Works with any sklearn regressor.
    """

    def __init__(self, estimator, anchor: str = "lag_1"):
        self.estimator = estimator
        self.anchor = anchor

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y, dtype=float) - X[self.anchor].to_numpy(dtype=float))
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def predict(self, X):
        change = self.estimator_.predict(X)
        return np.clip(X[self.anchor].to_numpy(dtype=float) + change, 0, None)
