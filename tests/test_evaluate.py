"""Checks for src/evaluate.py (shared metrics, baselines, results table).

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    MAPE_MIN_ACTUAL, baseline_predictions, error_by_segment, metrics, save_results, select_config,
)


def test_metrics_known_values():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 190.0, 330.0, 400.0])
    m = metrics(y, p)
    assert m["MAE"] == pytest.approx(12.5)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 100 + 900 + 0) / 4))
    assert m["MAPE_%"] == pytest.approx((10 / 100 + 10 / 200 + 30 / 300 + 0) / 4 * 100)
    assert m["R2"] == pytest.approx(1 - 1100 / 50000)
    assert m["n"] == 4


def test_mape_skips_small_actuals():
    y = np.array([5.0, MAPE_MIN_ACTUAL, 1000.0])
    p = np.array([50.0, MAPE_MIN_ACTUAL, 1100.0])  # 900% error on the 5-vehicle hour is ignored
    assert metrics(y, p)["MAPE_%"] == pytest.approx(5.0)


def test_metrics_shape_mismatch():
    with pytest.raises(ValueError):
        metrics([1, 2, 3], [1, 2])


def _frame(hours, dows, lag1, lag168, weekend=None, holiday=None):
    n = len(hours)
    return pd.DataFrame({
        "hour": hours, "dow": dows, "lag_1": lag1, "lag_168": lag168,
        "is_weekend": weekend if weekend is not None else [0] * n,
        "is_holiday": holiday if holiday is not None else [0] * n,
    })


def test_baselines():
    Xtr = _frame([8, 8, 9], [0, 0, 0], [1, 1, 1], [1, 1, 1])
    ytr = pd.Series([100.0, 300.0, 50.0])
    X = _frame([8, 9, 3], [0, 0, 5], [10.0, 20.0, 30.0], [7.0, 8.0, 9.0])
    b = baseline_predictions(Xtr, ytr, X)
    np.testing.assert_array_equal(b["persistence"], [10, 20, 30])
    np.testing.assert_array_equal(b["seasonal_naive"], [7, 8, 9])
    # (8,0) -> 200, (9,0) -> 50, unseen (3,5) -> overall train mean 150
    np.testing.assert_allclose(b["hour_dow_mean"], [200, 50, 150])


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


def test_error_by_segment_peak_only_on_working_days():
    X = _frame([7, 7, 7, 3], [0, 5, 2, 0], [0] * 4, [0] * 4, weekend=[0, 1, 0, 0], holiday=[0, 0, 1, 0])
    y = np.array([100.0, 100.0, 100.0, 100.0])
    p = np.array([110.0, 130.0, 150.0, 120.0])
    out = error_by_segment(X, y, p, by="period")
    assert out.loc["peak", "n"] == 1 and out.loc["peak", "MAE"] == pytest.approx(10)
    assert out.loc["off-peak", "n"] == 3
