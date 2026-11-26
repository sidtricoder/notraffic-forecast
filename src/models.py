"""Model wrappers and the benchmark model registry.

Decisions: docs/Decisions/ADR-010 Evaluation Protocol.md, ADR-011 Decision Tree.md (target form).

``ChangeFromLastHour`` is shared by the model notebooks and the UI.

``MODELS`` is the registry used by ``src/train.py``. Every entry has
- ``build(params, seed)``: returns an unfitted sklearn-compatible estimator
- ``space``: lists of values for random search (``ParameterSampler``); empty = nothing to tune
- ``stochastic``: whether the seed changes the fit (then the final model is run with 3 seeds)
- ``family``: grouping in the results table

Scaling and PCA live *inside* each pipeline, so they are fitted on the training
data of each fit only (no leakage into validation or test).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


# ---------------------------------------------------------------- benchmark registry
PCA_COMPONENTS = [0.80, 0.90, 0.95, 0.99, 5, 10, 15, 20, 25]  # float = share of variance kept


def _linear(p, seed):
    return Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])


def _pca_linear(p, seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=p["n_components"], random_state=seed)),
        ("model", LinearRegression()),
    ])


MODELS = {
    "linear": dict(family="Linear (PCA reference)", build=_linear, space={}, stochastic=False),
    "pca_linear": dict(
        family="PCA", build=_pca_linear, space={"n_components": PCA_COMPONENTS}, stochastic=False
    ),
}
