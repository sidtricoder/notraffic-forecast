"""Checks for src/poly_enet.py.

Run:  python -m pytest tests -q
"""
import json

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
    # sklearn's penalty alpha*l1_ratio*|w|_1 + alpha*(1-l1_ratio)/2*|w|^2 = 3*|w|_1 + 1/2*|w|^2
    assert m.alpha * m.l1_ratio == pytest.approx(3.0)
    assert m.alpha * (1 - m.l1_ratio) == pytest.approx(1.0)


def test_final_refits_get_a_higher_iteration_limit_than_cv(monkeypatch):
    for degree in (1, 2):
        assert poly_enet.build({"degree": degree, "l1": 1.0, "l2": 0.0}).named_steps["model"].max_iter \
            == poly_enet.FINAL_MAX_ITER
    seen = []
    real_fit = poly_enet.ElasticNet.fit

    def spy(self, X, y, **kw):
        seen.append(self.max_iter)
        return real_fit(self, X, y, **kw)

    monkeypatch.setattr(poly_enet.ElasticNet, "fit", spy)
    X, y = _data(n=60)
    poly_enet.fold_predictions(X.iloc[:40], y.iloc[:40], X.iloc[40:], 2, [1.0], [0.0])
    assert seen == [poly_enet.MAX_ITER]
    assert poly_enet.FINAL_MAX_ITER > poly_enet.MAX_ITER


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
    base = m.predict(pd.DataFrame([lin["center"]], columns=X.columns))[0]  # prediction at the mean
    np.testing.assert_allclose(base + contrib.sum(), m.predict(x)[0])


@pytest.mark.parametrize("n_components", [None, 2, 0.9])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_shared_gram_path_matches_a_plain_pipeline_fit(degree, n_components, monkeypatch):
    monkeypatch.setattr(poly_enet, "TOL", 1e-12)
    monkeypatch.setattr(poly_enet, "MAX_ITER", 100_000)
    monkeypatch.setattr(poly_enet, "FINAL_MAX_ITER", 100_000)
    X, y = _data()
    a, b = slice(0, 300), slice(300, 400)
    l1s, l2s = [1.0, 0.1], [0.0, 0.01]
    got = poly_enet.fold_predictions(X.iloc[a], y.iloc[a], X.iloc[b], degree, l1s, l2s, n_components)
    pipe_k = None
    for l1 in l1s:
        for l2 in l2s:
            params = {"degree": degree, "l1": l1, "l2": l2}
            if n_components is not None:
                params["n_components"] = n_components
            pipe = poly_enet.build(params).fit(X.iloc[a], y.iloc[a])
            np.testing.assert_allclose(got[(l1, l2)][0], pipe.predict(X.iloc[b]), rtol=1e-6, atol=1e-6)
            pipe_k = pipe.named_steps["pca"].n_components_ if n_components is not None else X.shape[1]
    assert got["k"] == pipe_k


def test_pca_degree_1_stays_an_explainable_linear_model():
    X, y = _data()
    m = poly_enet.build({"n_components": 2, "degree": 1, "l1": 0.1, "l2": 0.0}).fit(X, y)
    lin = linear_effective_weights(m)
    x = X.iloc[[0]]
    contrib = lin["weights"] * (x.iloc[0].to_numpy() - lin["center"])
    base = m.predict(pd.DataFrame([lin["center"]], columns=X.columns))[0]
    np.testing.assert_allclose(base + contrib.sum(), m.predict(x)[0])


def test_n_terms_counts_polynomial_columns():
    assert poly_enet.n_terms(36, 1) == 36
    assert poly_enet.n_terms(36, 2) == 702
    assert poly_enet.n_terms(36, 3) == 9138
    assert poly_enet.n_terms(27, 3) == 4059


def test_cv_with_pca_counts_terms_and_keeps_the_components_it_needs(tmp_path):
    X, y = _data()
    trials, params = poly_enet.cv_tune(X, y, tmp_path / "cv.jsonl", degrees=[2], l1_grid=[0.1], l2_grid=[0.0],
                                       components=[1, 3])
    by_k = {t["params"]["n_components"]: t for t in trials}
    assert by_k[1]["n_terms"] == 2 and by_k[3]["n_terms"] == 9
    # 1 component cannot represent a**2 - a*b + c, so 3 components must win
    assert params == {"n_components": 3, "degree": 2, "l1": 0.1, "l2": 0.0}


def test_cv_picks_degree_2_for_a_quadratic_target_and_resumes_from_cache(tmp_path):
    X, y = _data()
    cache = tmp_path / "cv.jsonl"
    kw = dict(degrees=[1, 2, 3], l1_grid=[1.0, 0.1], l2_grid=[0.0, 0.01])
    trials, params = poly_enet.cv_tune(X, y, cache, **kw)
    assert params["degree"] == 2  # degree 3 is no better, so the simpler degree wins
    assert len(trials) == 3 * 2 * 2
    assert all(len(t["fold_MAE"]) == poly_enet.N_FOLDS for t in trials)
    lines = cache.read_text().splitlines()
    assert len(lines) == 3 * 2 * 2 * poly_enet.N_FOLDS
    assert {json.loads(l)["fold"] for l in lines} == set(range(poly_enet.N_FOLDS))

    again, params2 = poly_enet.cv_tune(X, y, cache, **kw)  # everything cached: nothing is refitted
    assert cache.read_text().splitlines() == lines
    assert params2 == params and again == trials


def test_folds_are_contiguous_blocks_in_time_order(tmp_path, monkeypatch):
    X, y = _data(n=100)
    held_out = []
    real = poly_enet.fold_predictions

    def spy(Xa, ya, Xb, *args):
        held_out.append(Xb.index.to_numpy())
        return real(Xa, ya, Xb, *args)

    monkeypatch.setattr(poly_enet, "fold_predictions", spy)
    poly_enet.cv_tune(X, y, tmp_path / "cv.jsonl", degrees=[1], l1_grid=[1.0], l2_grid=[0.0])
    assert np.array_equal(np.concatenate(held_out), np.arange(100))  # in order, each row once
    assert all(np.array_equal(h, np.arange(h[0], h[-1] + 1)) for h in held_out)


def test_val_tune_picks_degree_2_for_a_quadratic_target_and_resumes_from_cache(tmp_path):
    X, y = _data()
    Xtr, ytr, Xva, yva = X.iloc[:300], y.iloc[:300], X.iloc[300:], y.iloc[300:]
    cache = tmp_path / "val.jsonl"
    kw = dict(degrees=[1, 2, 3], l1_grid=[1.0, 0.1], l2_grid=[0.0, 0.01])
    trials, params = poly_enet.val_tune(Xtr, ytr, Xva, yva, cache, **kw)
    assert params["degree"] == 2  # degree 3 is no better on validation, so the simpler degree wins
    assert len(trials) == 3 * 2 * 2 and len(cache.read_text().splitlines()) == 3 * 2 * 2
    assert all({"val_MAE", "n_terms", "converged"} <= set(t) for t in trials)
    again, params2 = poly_enet.val_tune(Xtr, ytr, Xva, yva, cache, **kw)  # cached: nothing is refitted
    assert len(cache.read_text().splitlines()) == 3 * 2 * 2
    assert params2 == params and again == trials


def test_val_tune_fits_on_train_only_and_scores_on_validation(tmp_path, monkeypatch):
    X, y = _data(n=100)
    calls = []
    real = poly_enet.fold_predictions

    def spy(Xa, ya, Xb, *args):
        calls.append((Xa.index.to_numpy(), Xb.index.to_numpy()))
        return real(Xa, ya, Xb, *args)

    monkeypatch.setattr(poly_enet, "fold_predictions", spy)
    poly_enet.val_tune(X.iloc[:70], y.iloc[:70], X.iloc[70:], y.iloc[70:], tmp_path / "val.jsonl",
                       degrees=[1], l1_grid=[1.0], l2_grid=[0.0])
    assert len(calls) == 1
    assert np.array_equal(calls[0][0], np.arange(70)) and np.array_equal(calls[0][1], np.arange(70, 100))


def test_registry_tunes_the_polynomial_models_on_validation():
    from src.models import MODELS
    assert MODELS["poly_enet"]["tune"] is poly_enet.val_tune
    assert MODELS["pca_poly_enet"]["tune"].func is poly_enet.val_tune
