"""Polynomial features + Elastic Net selected on the 2017 validation year.

Pipeline: StandardScaler -> [PolynomialFeatures] -> StandardScaler -> ElasticNet.
The independent L1/L2 penalty strengths are mapped to sklearn's alpha/l1_ratio.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DEGREES = [1, 2]
POLY_DEGREES = DEGREES
L1_GRID = [100.0, 30.0, 10.0, 3.0, 1.0, 0.3]
L2_GRID = [0.0, 0.001, 0.01, 0.1]
FINAL_MAX_ITER = 100_000
TOL = 1e-4


def _enet_args(l1: float, l2: float, max_iter: int = FINAL_MAX_ITER) -> dict:
    if l1 <= 0 or l2 < 0:
        raise ValueError(f"need l1 > 0 and l2 >= 0, got l1={l1}, l2={l2}")
    alpha = l1 + l2
    return {"alpha": alpha, "l1_ratio": l1 / alpha, "max_iter": max_iter, "tol": TOL}


def n_terms(n_inputs: int, degree: int) -> int:
    """Columns after PolynomialFeatures(degree, include_bias=False)."""
    from math import comb
    return comb(n_inputs + degree, degree) - 1


def build(params: dict, seed: int | None = None) -> Pipeline:
    """Unfitted pipeline for degree, l1 and l2; deterministic."""
    degree, l1, l2 = int(params["degree"]), float(params["l1"]), float(params["l2"])
    if degree not in DEGREES:
        raise ValueError(f"degree must be one of {DEGREES}, got {degree}")
    steps = [("scale_in", StandardScaler())]
    if degree > 1:
        steps += [("poly", PolynomialFeatures(degree, include_bias=False)),
                  ("scale", StandardScaler(copy=False))]
    steps += [("model", ElasticNet(**_enet_args(l1, l2),
                                   **({"precompute": True, "copy_X": False} if degree > 1 else {})))]
    return Pipeline(steps)
