"""Checks for src/models.py.

Run:  python -m pytest tests -q
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

from src.models import ChangeFromLastHour


def _data():
    X = pd.DataFrame({"lag_1": [100.0, 200.0, 300.0, 50.0], "hour": [1, 2, 3, 4]})
    y = pd.Series([110.0, 220.0, 330.0, 40.0])
    return X, y


def test_learns_change_and_adds_back_lag_1():
    X, y = _data()
    m = ChangeFromLastHour(DummyRegressor(strategy="mean")).fit(X, y)
    mean_change = float(np.mean(y - X["lag_1"]))            # (10 + 20 + 30 - 10) / 4 = 12.5
    np.testing.assert_allclose(m.predict(X), X["lag_1"] + mean_change)


def test_predictions_never_negative():
    X, y = _data()
    m = ChangeFromLastHour(DummyRegressor(strategy="constant", constant=-1000.0)).fit(X, y)
    assert (m.predict(X) == 0).all()


def test_perfect_tree_recovers_target():
    X, y = _data()
    m = ChangeFromLastHour(DecisionTreeRegressor(random_state=0)).fit(X, y)
    np.testing.assert_allclose(m.predict(X), y)
    assert list(m.feature_names_in_) == ["lag_1", "hour"]
