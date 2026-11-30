"""Checks for src/evaluate.py (metrics, baselines, results table, bootstrap) and the model registry.

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    BASELINES, MAPE_MIN_ACTUAL, HourDowMean, LagBaseline, baseline_predictions, bootstrap_improvement,
    error_by_segment, metrics, save_results, segment_labels, select_config,
)


# ---------------------------------------------------------------- metrics
def test_metrics_known_values():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 190.0, 330.0, 400.0])
    m = metrics(y, p)
    assert m["MAE"] == pytest.approx(12.5)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 100 + 900 + 0) / 4))
    assert m["MAPE_%"] == pytest.approx((10 / 100 + 10 / 200 + 30 / 300 + 0) / 4 * 100)
    assert m["R2"] == pytest.approx(1 - 1100 / 50000)
    assert m["WAPE"] == pytest.approx(50 / 1000 * 100)
    assert m["n"] == 4


def test_mape_and_wape_with_small_actuals():
    m = metrics([100, 200, 50], [110, 180, 0])
    # MAPE ignores the 50 veh/h hour (below MAPE_MIN_ACTUAL); WAPE keeps it
    assert m["MAPE_%"] == pytest.approx((10 / 100 + 20 / 200) / 2 * 100)
    assert m["WAPE"] == pytest.approx(80 / 350 * 100)


def test_mape_skips_small_actuals():
    y = np.array([5.0, MAPE_MIN_ACTUAL, 1000.0])
    p = np.array([50.0, MAPE_MIN_ACTUAL, 1100.0])  # 900% error on the 5-vehicle hour is ignored
    assert metrics(y, p)["MAPE_%"] == pytest.approx(5.0)


def test_metrics_shape_mismatch():
    with pytest.raises(ValueError):
        metrics([1, 2, 3], [1, 2])


# ---------------------------------------------------------------- baselines
def _frame(hours, dows, lag1, lag168, weekend=None, holiday=None):
    n = len(hours)
    return pd.DataFrame({
        "hour": hours, "dow": dows, "lag_1": lag1, "lag_168": lag168,
        "is_weekend": weekend if weekend is not None else [0] * n,
        "is_holiday": holiday if holiday is not None else [0] * n,
    })


def _hourly_frame(n=24 * 21):
    idx = pd.date_range("2017-01-02", periods=n, freq="h")
    y = pd.Series(np.arange(n, dtype=float), index=idx)
    X = pd.DataFrame({"lag_1": y.shift(1).bfill(), "lag_168": y.shift(168).bfill(),
                      "hour": idx.hour, "dow": idx.dayofweek}, index=idx)
    return X, y


def test_baselines():
    Xtr = _frame([8, 8, 9], [0, 0, 0], [1, 1, 1], [1, 1, 1])
    ytr = pd.Series([100.0, 300.0, 50.0])
    X = _frame([8, 9, 3], [0, 0, 5], [10.0, 20.0, 30.0], [7.0, 8.0, 9.0])
    b = baseline_predictions(Xtr, ytr, X)
    np.testing.assert_array_equal(b["persistence"], [10, 20, 30])
    np.testing.assert_array_equal(b["seasonal_naive"], [7, 8, 9])
    # (8,0) -> 200, (9,0) -> 50, unseen (3,5) -> overall train mean 150
    np.testing.assert_allclose(b["hour_dow_mean"], [200, 50, 150])


def test_lag_baselines_return_lag_columns():
    X, y = _hourly_frame()
    np.testing.assert_array_equal(BASELINES["persistence"]().fit(X, y).predict(X), X["lag_1"])
    np.testing.assert_array_equal(BASELINES["seasonal_naive"]().fit(X, y).predict(X), X["lag_168"])
    assert isinstance(BASELINES["persistence"](), LagBaseline)


def test_hour_dow_mean_is_cell_average():
    X, y = _hourly_frame()
    m = HourDowMean().fit(X, y)
    t = X.index[30]
    cell = (X["hour"] == t.hour) & (X["dow"] == t.dayofweek)
    assert m.predict(X.loc[[t]])[0] == pytest.approx(y[cell].mean())
    # unseen cell falls back to the overall mean
    Xn = X.iloc[[0]].assign(hour=99)
    assert m.predict(Xn)[0] == pytest.approx(y.mean())


# ---------------------------------------------------------------- tuning and results table
def test_select_config_prefers_simpler_within_tolerance():
    grid = pd.DataFrame({
        "max_depth": [20, 8, 6], "min_samples_leaf": [1, 20, 50],
        "val_MAE": [300.0, 302.0, 340.0],
    })
    pick = select_config(grid, tolerance=0.01, simplicity=[("max_depth", True), ("min_samples_leaf", False)])
    assert pick["max_depth"] == 8  # within 1% of the best, and shallower
    pick = select_config(grid, tolerance=0.0, simplicity=[("max_depth", True)])
    assert pick["max_depth"] == 20


def test_save_results_upserts(tmp_path):
    path = tmp_path / "results.csv"
    save_results([{"model": "a", "split": "test", "MAE": 2.0}, {"model": "b", "split": "test", "MAE": 1.0}], path)
    out = save_results([{"model": "a", "split": "test", "MAE": 0.5}], path)
    assert len(out) == 2
    assert out.loc[out["model"] == "a", "MAE"].item() == 0.5


# ---------------------------------------------------------------- error analysis
def test_error_by_segment_peak_only_on_working_days():
    X = _frame([7, 7, 7, 3], [0, 5, 2, 0], [0] * 4, [0] * 4, weekend=[0, 1, 0, 0], holiday=[0, 0, 1, 0])
    y = np.array([100.0, 100.0, 100.0, 100.0])
    p = np.array([110.0, 130.0, 150.0, 120.0])
    out = error_by_segment(X, y, p, by="period")
    assert out.loc["peak", "n"] == 1 and out.loc["peak", "MAE"] == pytest.approx(10)
    assert out.loc["off-peak", "n"] == 3


def test_segment_labels():
    idx = pd.DatetimeIndex(["2017-01-02 07:00", "2017-01-02 12:00", "2017-01-07 07:00"])  # Mon, Mon, Sat
    s = segment_labels(idx)
    assert list(s["period"]) == ["peak", "off-peak", "off-peak"]
    assert list(s["daytype"]) == ["weekday", "weekday", "weekend"]


def test_bootstrap_sign_and_interval():
    X, y = _hourly_frame()
    good, bad = y + 10, y + 50
    r = bootstrap_improvement(y, good, bad, n_boot=200)
    assert r["mae_gain"] == pytest.approx(40)
    assert r["ci_low"] <= 40 <= r["ci_high"]
    assert r["n_days"] == 21


# ---------------------------------------------------------------- model registry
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


def test_export_dashboard_writes_dashboard_formats(tmp_path):
    import json

    import joblib

    from src.models import MODELS
    from src.train import export_dashboard

    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=48, freq="h")
    X = pd.DataFrame(rng.normal(size=(48, 6)), columns=[f"f{i}" for i in range(6)], index=idx)
    y = pd.Series(X["f0"] * 100 + 1000, index=idx)
    params = {"n_components": 3, "degree": 1, "l1": 0.1, "l2": 0.0}
    model = MODELS["pca_poly_enet"]["build"](params, 0).fit(X, y)
    pred = model.predict(X)

    results, preds, models, dash = (tmp_path / d for d in ("results", "preds", "models", "dash"))
    for d in (results, preds, models):
        d.mkdir()
    joblib.dump(model, models / "pca_poly_enet.joblib")
    split = np.where(np.arange(48) < 24, "val", "test")
    pd.DataFrame({"split": split, "y": y, "pred": pred}, index=idx.rename("date_time")).to_csv(preds / "pca_poly_enet.csv")
    (results / "pca_poly_enet.json").write_text(json.dumps({
        "family": "PCA", "best_params": params, "pca_components": 3,
        "test_mean": {"fit_s": 0.1}, "batch_ms_per_row": 0.01,
    }))

    meta = export_dashboard("pca_poly_enet", results, preds, models, dash)

    table = pd.read_csv(dash / "results.csv")
    assert set(zip(table["model"], table["split"])) == {("pca_poly_enet", "val"), ("pca_poly_enet", "test")}
    test_row = table[table["split"] == "test"].iloc[0]
    assert test_row["n"] == 24 and test_row["trained_on"] == "train+val" and test_row["target_form"] == "level"
    out = pd.read_csv(dash / "predictions" / "pca_poly_enet_test.csv", index_col=0)
    assert list(out.columns) == ["actual", "pred"] and out.index.name == "date_time" and len(out) == 24
    saved = json.loads((models / "pca_poly_enet.json").read_text())
    assert saved == meta and saved["features"] == list(X.columns)
    assert set(saved["metrics"]) == {"val", "test"} and saved["efficiency"]["size_bytes"] > 0
