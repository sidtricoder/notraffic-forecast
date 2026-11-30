"""Model wrappers and the benchmark model registry.

Decisions: docs/Decisions/ADR-010 Evaluation Protocol.md, ADR-011 Decision Tree.md (target form).

``ChangeFromLastHour`` is shared by the model notebooks and the UI.

``MODELS`` is the registry used by ``src/train.py``. Every entry has
- ``build(params, seed)``: returns an unfitted sklearn-compatible estimator
- ``space``: lists of values for random search (``ParameterSampler``); empty = nothing to tune
- ``stochastic``: whether the seed changes the fit (then the final model is run with 3 seeds)
- ``family``: grouping in the results table

Scaling lives *inside* each pipeline, so it is fitted on the training data of each fit only.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

from src import poly_enet, pca_poly_enet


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
MODELS = {
    # Tuned on the 2017 validation year; degree is capped at 2 (ADR-016).
    "poly_enet": dict(
        family="Polynomial + Elastic Net", build=poly_enet.build, stochastic=False,
        space={"degree": poly_enet.POLY_DEGREES, "l1": poly_enet.L1_GRID, "l2": poly_enet.L2_GRID},
    ),
    "pca_poly_enet": dict(
        family="PCA + Polynomial + Elastic Net", build=pca_poly_enet.build, stochastic=False,
        space={"degree": pca_poly_enet.DEGREES, "l1": pca_poly_enet.L1_GRID, "l2": pca_poly_enet.L2_GRID},
    ),
}
