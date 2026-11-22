"""Leakage and correctness checks for src/features.py and src/split.py.

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import TARGET
from src.features import LAGS, build_features, feature_columns, filter_rows
from src.preprocess import clean
from src.split import (
    BOUNDARIES, SPLITS, guard_boundaries, make_datasets, runs_crossing_boundaries,
)
from tests.synthetic import WEATHER, synthetic_raw


@pytest.fixture(scope="module")
def cleaned():
    return clean(synthetic_raw(), verbose=False)


@pytest.fixture(scope="module")
def built(cleaned):
    frame, groups = build_features(cleaned, WEATHER)
    return frame, groups


def test_lags_are_time_shifts(cleaned, built):
    frame, _ = built
    t = pd.Timestamp("2017-03-15 08:00")
    for k in LAGS:
        assert frame.at[t, f"lag_{k}"] == cleaned.at[t - pd.Timedelta(hours=k), TARGET]


def test_rolling_excludes_target_hour(cleaned, built):
    frame, _ = built
    t = pd.Timestamp("2017-03-15 08:00")
    past = cleaned.loc[t - pd.Timedelta(hours=24): t - pd.Timedelta(hours=1), TARGET]
    assert len(past) == 24
    assert np.isclose(frame.at[t, "roll_mean_24"], past.mean())
    assert np.isclose(frame.at[t, "roll_std_24"], past.std())


def test_no_feature_uses_target_hour_or_later(cleaned, built):
    """Scramble every value from hour T onward: features at T must not change."""
    frame, groups = built
    t = pd.Timestamp("2017-06-14 17:00")
    future = cleaned.index >= t
    noisy = cleaned.copy()
    for c in [TARGET, "temp", "rain_1h", "snow_1h", "clouds_all"]:
        noisy.loc[future, c] = noisy.loc[future, c] * 3 + 999
    noisy.loc[future, "weather_main"] = "Snow"
    frame2, _ = build_features(noisy, WEATHER)
    feats = feature_columns(groups)
    pd.testing.assert_series_equal(frame.loc[t, feats], frame2.loc[t, feats])


def test_weather_is_previous_hour(cleaned, built):
    frame, _ = built
    t = pd.Timestamp("2017-02-01 12:00")
    prev = cleaned.loc[t - pd.Timedelta(hours=1)]
    assert np.isclose(frame.at[t, "temp_c_prev"], prev["temp"] - 273.15)
    assert frame.at[t, f"wx_prev_{prev['weather_main'].lower()}"] == 1


def test_rows_touching_long_gap_are_dropped(built):
    frame, groups = built
    kept, rep = filter_rows(frame, groups, drop_imputed_target=False)
    gap_end = pd.Timestamp("2015-06-11 19:00")
    # lag_168 reaches into the gap for a week after it ends
    assert kept.index[kept.index > gap_end].min() >= gap_end + pd.Timedelta(hours=169)
    assert not kept[feature_columns(groups)].isna().any().any()
    assert rep["rows_out"] == len(kept)


def test_boundary_guard(cleaned):
    assert runs_crossing_boundaries(cleaned), "fixture should contain a crossing gap"
    guarded, crossing = guard_boundaries(cleaned)
    assert crossing and not runs_crossing_boundaries(guarded)
    assert np.isnan(guarded.loc["2017-12-31 23:00", TARGET])


def test_datasets_split_and_filters(cleaned):
    data, meta = make_datasets(cleaned)
    b1, b2 = BOUNDARIES
    assert data["train"].index.max() <= b1 < data["val"].index.min()
    assert data["val"].index.max() <= b2 < data["test"].index.min()
    assert data["train"].index.min().year == 2012 and data["test"].index.max().year == 2018
    for s in ("val", "test"):
        assert data[s]["target_imputed"].sum() == 0
    assert data["train"]["target_imputed"].sum() > 0
    groups = meta["feature_groups"]
    assert set(groups) == {"lags", "rolling", "calendar", "weather"}
    for s in SPLITS:
        assert set(feature_columns(groups)).issubset(data[s].columns)
        assert TARGET in data[s].columns
