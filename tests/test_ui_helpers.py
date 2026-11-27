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
    linear_effective_weights,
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


def _pca_linear_fit(seed=0):
    from src.models import MODELS

    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(loc=50, scale=20, size=(300, 8)), columns=[f"f{i}" for i in range(8)])
    X["lag_1"] = rng.uniform(500, 5000, 300)
    y = 0.8 * X["lag_1"] + 5 * X["f0"] - 3 * X["f1"] + rng.normal(0, 10, 300)
    return MODELS["pca_linear"]["build"]({"n_components": 5}, 0), X, y


def test_linear_shap_is_exact_for_pca_pipeline():
    model, X, y = _pca_linear_fit()
    model.fit(X, y)
    for i in (0, 17, 250):
        row = X.iloc[[i]]
        df, base, is_change = compute_single_shap(model, row)
        assert not is_change
        assert np.isclose(base + df["shap_value"].sum(), model.predict(row)[0])
    # base value = prediction at the training mean
    assert np.isclose(base, model.predict(X.mean().to_frame().T)[0])
    assert set(df["feature"]) == set(X.columns)


def test_linear_shap_with_change_target():
    pipe, X, y = _pca_linear_fit(1)
    model = ChangeFromLastHour(pipe).fit(X, y)
    row = X.iloc[[3]]
    df, base, is_change = compute_single_shap(model, row)
    assert is_change
    assert np.isclose(row["lag_1"].iloc[0] + base + df["shap_value"].sum(), model.predict(row)[0])


def test_linear_effective_weights_match_pipeline():
    model, X, y = _pca_linear_fit(2)
    model.fit(X, y)
    lin = linear_effective_weights(model)
    intercept = model.predict(X.iloc[[0]])[0] - lin["weights"] @ X.iloc[0].to_numpy()
    np.testing.assert_allclose(X.to_numpy() @ lin["weights"] + intercept, model.predict(X))
    assert linear_effective_weights(DecisionTreeRegressor().fit(X, y)) is None
