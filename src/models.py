"""Model registry: how each benchmarked model is built and which settings are tuned (ADR-010).

Every entry has
- ``build(params, seed)``: returns an unfitted sklearn-compatible estimator
- ``space``: lists of values for random search (``ParameterSampler``); empty = nothing to tune
- ``stochastic``: whether the seed changes the fit (then the final model is run with 3 seeds)
- ``family``: grouping in the results table (brief: PCA, Decision Tree, Random Forest, Boosting)

Scaling and PCA live *inside* each pipeline, so they are fitted on the training
data of each fit only (no leakage into validation or test). Trees get raw features.
"""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

N_JOBS = 2
PCA_COMPONENTS = [0.80, 0.90, 0.95, 0.99, 5, 10, 15, 20, 25]  # float = share of variance kept


def _linear(p, seed):
    return Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])


def _pca_linear(p, seed):
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=p["n_components"], random_state=seed)),
        ("model", LinearRegression()),
    ])


def _rf(p, seed):
    return RandomForestRegressor(random_state=seed, n_jobs=N_JOBS, **p)


def _pca_rf(p, seed):
    p = dict(p)
    n = p.pop("n_components")
    return Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=n, random_state=seed)),
        ("model", RandomForestRegressor(random_state=seed, n_jobs=N_JOBS, **p)),
    ])


MODELS = {
    "linear": dict(family="Linear (PCA reference)", build=_linear, space={}, stochastic=False),
    "pca_linear": dict(
        family="PCA", build=_pca_linear, space={"n_components": PCA_COMPONENTS}, stochastic=False
    ),
    "random_forest": dict(
        family="Random Forest", build=_rf, stochastic=True,
        space={
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 15, 20, 25],
            "min_samples_leaf": [2, 5, 10],
            "max_features": [0.33, 0.5, 0.7, 1.0],
        },
    ),
    # Same forest settings as the tuned random_forest (copied from its search), so the only
    # thing that changes is PCA in front of it: a clean test of whether PCA helps trees.
    "pca_random_forest": dict(
        family="PCA", build=_pca_rf, stochastic=True,
        space={
            "n_components": PCA_COMPONENTS,
            "n_estimators": [300],
            "max_depth": [25],
            "min_samples_leaf": [2],
            "max_features": [0.33],
        },
    ),
}
