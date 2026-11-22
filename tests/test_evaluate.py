"""Checks for src/evaluate.py (metrics, baselines, bootstrap) and the model registry.

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import BASELINES, HourDowMean, LagBaseline, bootstrap_improvement, metrics, segment_labels


def test_metrics_known_values():
    m = metrics([100, 200, 50], [110, 180, 0])
    assert m["MAE"] == pytest.approx(80 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 400 + 2500) / 3))
    # MAPE ignores the 50 veh/h hour (below MAPE_MIN_VOLUME)
    assert m["MAPE"] == pytest.approx((10 / 100 + 20 / 200) / 2 * 100)
    assert m["WAPE"] == pytest.approx(80 / 350 * 100)


def _frame(n=24 * 21):
    idx = pd.date_range("2017-01-02", periods=n, freq="h")
    y = pd.Series(np.arange(n, dtype=float), index=idx)
    X = pd.DataFrame({"lag_1": y.shift(1).bfill(), "lag_168": y.shift(168).bfill(),
                      "hour": idx.hour, "dow": idx.dayofweek}, index=idx)
    return X, y


def test_lag_baselines_return_lag_columns():
    X, y = _frame()
    np.testing.assert_array_equal(BASELINES["last_hour"]().fit(X, y).predict(X), X["lag_1"])
    np.testing.assert_array_equal(BASELINES["same_hour_last_week"]().fit(X, y).predict(X), X["lag_168"])
    assert isinstance(BASELINES["last_hour"](), LagBaseline)


def test_hour_dow_mean_is_cell_average():
    X, y = _frame()
    m = HourDowMean().fit(X, y)
    t = X.index[30]
    cell = (X["hour"] == t.hour) & (X["dow"] == t.dayofweek)
    assert m.predict(X.loc[[t]])[0] == pytest.approx(y[cell].mean())
    # unseen cell falls back to the overall mean
    Xn = X.iloc[[0]].assign(hour=99)
    assert m.predict(Xn)[0] == pytest.approx(y.mean())


def test_bootstrap_sign_and_interval():
    X, y = _frame()
    good, bad = y + 10, y + 50
    r = bootstrap_improvement(y, good, bad, n_boot=200)
    assert r["mae_gain"] == pytest.approx(40)
    assert r["ci_low"] <= 40 <= r["ci_high"]
    assert r["n_days"] == 21


def test_segments():
    idx = pd.DatetimeIndex(["2017-01-02 07:00", "2017-01-02 12:00", "2017-01-07 07:00"])  # Mon, Mon, Sat
    s = segment_labels(idx)
    assert list(s["period"]) == ["peak", "off-peak", "off-peak"]
    assert list(s["daytype"]) == ["weekday", "weekday", "weekend"]


def test_every_registered_model_fits():
    from src.models import MODELS
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 30)), columns=[f"f{i}" for i in range(30)])
    y = X["f0"] * 3 + rng.normal(size=200)
    for name, spec in MODELS.items():
        params = {k: v[0] for k, v in spec["space"].items()}
        if name.startswith("pca"):
            params["n_components"] = 5
        for k in ("n_estimators", "iterations"):
            if k in params:
                params[k] = 10
        pred = spec["build"](params, 0).fit(X, y).predict(X)
        assert pred.shape == (200,), name
