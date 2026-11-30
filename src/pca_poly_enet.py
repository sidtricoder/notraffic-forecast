"""PCA -> polynomial features -> Elastic Net, selected on 2017 validation.

Pipeline: StandardScaler -> PCA(99.9% variance) -> PolynomialFeatures ->
StandardScaler -> ElasticNet. PCA is fitted inside the pipeline on each fit's
training rows to avoid leakage.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DEGREES = [1, 2]
PCA_VARIANCE = 0.999
L1_GRID = [100.0, 30.0, 10.0, 3.0, 1.0, 0.3]
L2_GRID = [0.0, 0.001, 0.01, 0.1]
FINAL_MAX_ITER = 100_000
TOL = 1e-4


def _enet_args(l1: float, l2: float) -> dict:
    if l1 <= 0 or l2 < 0:
        raise ValueError(f"need l1 > 0 and l2 >= 0, got l1={l1}, l2={l2}")
    alpha = l1 + l2
    return {"alpha": alpha, "l1_ratio": l1 / alpha, "max_iter": FINAL_MAX_ITER, "tol": TOL}


def build(params: dict, seed: int | None = None) -> Pipeline:
    degree, l1, l2 = int(params["degree"]), float(params["l1"]), float(params["l2"])
    if degree not in DEGREES:
        raise ValueError(f"degree must be one of {DEGREES}, got {degree}")
    return Pipeline([
        ("scale_in", StandardScaler()),
        ("pca", PCA(n_components=PCA_VARIANCE, svd_solver="full")),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scale", StandardScaler()),
        ("model", ElasticNet(**_enet_args(l1, l2), precompute=True, copy_X=False)),
    ])
