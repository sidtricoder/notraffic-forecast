"""Unit tests for src/ui_helpers.py."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from src.models import ChangeFromLastHour
from src.split import load_split
from src.ui_helpers import (
    apply_what_if,
    build_segment_comparison,
    compute_single_shap,
    discover_models,
    infer_weather_main,
    load_weather_categories,
)


def test_apply_what_if_updates_weather_and_snow_flag():
    X_test, _, _ = load_split("test")
    cats = load_weather_categories()
    row = X_test.iloc[0]

    mod = apply_what_if(row, cats, temp_c=-12.0, snow_1h=3.5, weather_main="Snow", is_holiday=1, lag_1=1234.0)
    assert mod.shape == (1, X_test.shape[1])
    assert list(mod.columns) == list(X_test.columns)
    assert mod["temp_c_prev"].iloc[0] == -12.0
    assert mod["snow_1h_prev"].iloc[0] == 3.5
    assert mod["wx_prev_snow"].iloc[0] == 1.0
    assert mod["wx_prev_clear"].iloc[0] == 0.0
    assert mod["is_snow_prev"].iloc[0] == 1.0
    assert mod["is_holiday"].iloc[0] == 1.0
    assert mod["lag_1"].iloc[0] == 1234.0
    assert infer_weather_main(mod.iloc[0], cats) == "Snow"


def test_discover_models_and_single_shap(tmp_path):
    X_tr = pd.DataFrame({"lag_1": [100.0, 200.0, 300.0, 400.0], "hour": [6, 7, 8, 9]})
    y_tr = pd.Series([150.0, 260.0, 350.0, 410.0])
    m = ChangeFromLastHour(DecisionTreeRegressor(max_depth=2, random_state=0)).fit(X_tr, y_tr)
    joblib.dump(m, tmp_path / "toy_tree.joblib")
    (tmp_path / "toy_tree.json").write_text('{"target_form": "change"}', encoding="utf-8")

    found = discover_models(tmp_path)
    assert "toy_tree" in found
    assert found["toy_tree"]["meta"]["target_form"] == "change"

    df, base, is_change = compute_single_shap(found["toy_tree"]["model"], X_tr.iloc[[0]])
    assert is_change is True
    assert set(df["feature"]) == {"lag_1", "hour"}
    assert np.isfinite(base)


def test_build_segment_comparison():
    X_test, y_test, _ = load_split("test")
    preds = {"toy_model": pd.DataFrame({"actual": y_test, "pred": y_test + 10.0}, index=X_test.index)}
    seg = build_segment_comparison(X_test, preds, by="period")
    assert "Toy Model" in seg.columns
    assert "Baseline: Persistence" in seg.columns
    assert set(seg.index) == {"peak", "off-peak"}
