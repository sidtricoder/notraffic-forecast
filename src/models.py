"""Model registry: how each benchmarked model is built and which settings are tuned (ADR-010).

Every entry has
- ``build(params, seed)``: returns an unfitted sklearn-compatible estimator
- ``space``: lists of values for random search (``ParameterSampler``); empty = nothing to tune
- ``stochastic``: whether the seed changes the fit (then the final model is run with 3 seeds)
- ``family``: grouping in the results table

Scaling and PCA live *inside* each pipeline, so they are fitted on the training
data of each fit only (no leakage into validation or test).
"""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
