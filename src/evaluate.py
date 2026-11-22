"""Metrics, baselines and consistency checks for the benchmark (ADR-010).

Metrics
-------
- MAE  (primary: tuning and ranking), RMSE, R²
- MAPE on hours with traffic >= MAPE_MIN_VOLUME only (plain MAPE explodes at night)
- WAPE = sum|error| / sum(actual), a scale-free alternative that is safe near zero

Baselines (no learning, or a lookup table fitted on the training period)
---------
- last_hour:            prediction = lag_1
- same_hour_last_week:  prediction = lag_168
- hour_dow_mean:        mean traffic for that (hour, weekday) in the fitting period
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MAPE_MIN_VOLUME = 100  # veh/h; below this, percentage errors are meaningless
PEAK_HOURS = [6, 7, 8, 9, 15, 16, 17, 18]  # weekday rush hours (EDA: peaks at 07:00 and 16:00)


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred) -> dict:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    big = y >= MAPE_MIN_VOLUME
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": r2_score(y, p),
        "MAPE": float(np.mean(np.abs(y[big] - p[big]) / y[big]) * 100),
        "WAPE": float(np.abs(y - p).sum() / np.abs(y).sum() * 100),
    }


# ---------------------------------------------------------------- baselines
class LagBaseline(BaseEstimator, RegressorMixin):
    """Predict a lag column as-is (no fitting)."""

    def __init__(self, column: str = "lag_1"):
        self.column = column

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X[self.column].to_numpy(float)


class HourDowMean(BaseEstimator, RegressorMixin):
    """Mean target per (hour, weekday) cell, learnt on the fitting period only."""

    def fit(self, X, y):
        df = pd.DataFrame({"hour": X["hour"].to_numpy(), "dow": X["dow"].to_numpy(), "y": np.asarray(y)})
        self.table_ = df.groupby(["hour", "dow"])["y"].mean()
        self.fallback_ = float(np.mean(y))
        return self

    def predict(self, X):
        keys = pd.MultiIndex.from_arrays([X["hour"].to_numpy(), X["dow"].to_numpy()])
        return self.table_.reindex(keys).fillna(self.fallback_).to_numpy(float)


BASELINES = {
    "last_hour": lambda: LagBaseline("lag_1"),
    "same_hour_last_week": lambda: LagBaseline("lag_168"),
    "hour_dow_mean": HourDowMean,
}


# ---------------------------------------------------------------- consistency
def segment_labels(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Peak / off-peak, weekday / weekend and month for each target hour."""
    weekend = index.dayofweek >= 5
    peak = (~weekend) & index.hour.isin(PEAK_HOURS)
    return pd.DataFrame(
        {
            "period": np.where(peak, "peak", "off-peak"),
            "daytype": np.where(weekend, "weekend", "weekday"),
            "month": index.strftime("%Y-%m"),
        },
        index=index,
    )


def segment_mae(y_true: pd.Series, y_pred, by: str) -> pd.Series:
    seg = segment_labels(y_true.index)[by]
    err = (y_true - np.asarray(y_pred, float)).abs()
    return err.groupby(seg.to_numpy()).mean()


def bootstrap_improvement(y_true: pd.Series, pred_model, pred_base, n_boot: int = 1000, seed: int = 0) -> dict:
    """Day-block bootstrap of MAE(base) - MAE(model).

    Hours in one day are strongly correlated, so whole days are resampled.
    Positive = the model is better. Returns the point estimate and a 95% interval.
    """
    rng = np.random.default_rng(seed)
    e_m = (y_true - np.asarray(pred_model, float)).abs()
    e_b = (y_true - np.asarray(pred_base, float)).abs()
    day = y_true.index.normalize()
    daily = pd.DataFrame({"m": e_m.to_numpy(), "b": e_b.to_numpy(), "n": 1}, index=day).groupby(level=0).sum()
    m, b, n = (daily[c].to_numpy() for c in ("m", "b", "n"))
    idx = rng.integers(0, len(daily), size=(n_boot, len(daily)))
    diffs = b[idx].sum(1) / n[idx].sum(1) - m[idx].sum(1) / n[idx].sum(1)
    point = b.sum() / n.sum() - m.sum() / n.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    base_mae = b.sum() / n.sum()
    return {
        "mae_gain": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "gain_pct": float(point / base_mae * 100),
        "n_days": int(len(daily)),
    }
