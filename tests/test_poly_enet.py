"""Checks for the retained Polynomial Regression + Elastic Net pipeline."""
import numpy as np
import pandas as pd
import pytest
from src import poly_enet
from src.ui_helpers import linear_effective_weights


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series(50 + 10 * X["a"] ** 2 - 5 * X["a"] * X["b"] + 3 * X["c"] + rng.normal(0, 0.5, n))
    return X, y


def test_separate_l1_and_l2_map_to_sklearn_alpha_and_l1_ratio():
    m = poly_enet.build({"degree": 2, "l1": 3.0, "l2": 1.0}).named_steps["model"]
    assert m.alpha == pytest.approx(4.0)
    assert m.l1_ratio == pytest.approx(0.75)
    assert m.alpha * m.l1_ratio == pytest.approx(3.0)
    assert m.alpha * (1 - m.l1_ratio) == pytest.approx(1.0)


def test_l2_zero_is_lasso_and_l1_zero_is_rejected():
    assert poly_enet.build({"degree": 1, "l1": 1.0, "l2": 0.0}).named_steps["model"].l1_ratio == 1.0
    with pytest.raises(ValueError):
        poly_enet.build({"degree": 1, "l1": 0.0, "l2": 1.0})


def test_degree_1_stays_an_explainable_linear_model():
    X, y = _data()
    m = poly_enet.build({"degree": 1, "l1": 0.1, "l2": 0.0}).fit(X, y)
    assert "poly" not in m.named_steps
    lin = linear_effective_weights(m)
    x = X.iloc[[0]]
    contrib = lin["weights"] * (x.iloc[0].to_numpy() - lin["center"])
    base = m.predict(pd.DataFrame([lin["center"]], columns=X.columns))[0]
    np.testing.assert_allclose(base + contrib.sum(), m.predict(x)[0])


def test_build_supports_only_degrees_one_and_two():
    assert poly_enet.DEGREES == [1, 2]
    with pytest.raises((KeyError, ValueError)):
        poly_enet.build({"degree": 3, "l1": 1.0, "l2": 0.0})


def test_n_terms_counts_polynomial_columns():
    assert poly_enet.n_terms(36, 1) == 36
    assert poly_enet.n_terms(36, 2) == 702
