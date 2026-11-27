"""Shared evaluation for every model: metrics, baselines, consistency checks and the results table.

Decisions: docs/Decisions/ADR-010 Evaluation Protocol.md

Every model (notebooks and the ``src/train.py`` benchmark) scores itself with the
same functions here, so the consolidated tables compare like with like.

Metrics
-------
- ``metrics``  MAE (primary: tuning and ranking), RMSE, R², MAPE_% and WAPE
  - MAPE_% skips actuals < MAPE_MIN_ACTUAL (plain MAPE explodes at night)
  - WAPE = sum|error| / sum(actual), a scale-free alternative that is safe near zero

Baselines (no learning, or a lookup table fitted on the training period)
---------
- ``baseline_predictions`` persistence (lag_1), seasonal naive (lag_168), hour x dow mean
- ``BASELINES``            the same three as sklearn estimators, for ``src/train.py``
                           (same names, so both pipelines write one row per baseline)

Tuning, results and error analysis
----------------------------------
- ``select_config``         pick a hyperparameter row: best validation MAE, ties to the simplest
- ``save_results``          upsert rows into docs/assets/models/results.csv by (model, split)
- ``error_by_segment``      MAE by peak / off-peak, weekday / weekend, hour (from feature columns)
- ``segment_mae``           MAE by period / daytype / month (from the datetime index)
- ``bootstrap_improvement`` day-block bootstrap CI of the MAE gain over a baseline
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from src.config import ROOT

RESULTS_DIR = ROOT / "docs" / "assets" / "models"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# Night traffic is a few hundred vehicles/h, so percentage errors there explode.
# MAPE is computed only on hours with at least this many vehicles (ADR-010).
MAPE_MIN_ACTUAL = 100.0

# Weekday rush hours from EDA Findings (peaks ~07:00 and ~16:00).
PEAK_HOURS = (6, 7, 8, 9, 15, 16, 17, 18)

METRIC_COLS = ["MAE", "RMSE", "R2", "MAPE_%"]


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred, mape_min_actual: float = MAPE_MIN_ACTUAL) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {p.shape}")
    err = p - y
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    keep = y >= mape_min_actual
    mape = float(np.mean(np.abs(err[keep]) / y[keep]) * 100) if keep.any() else float("nan")
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "MAPE_%": mape,
        "WAPE": float(np.abs(err).sum() / np.abs(y).sum() * 100),
        "n": int(len(y)),
    }


# ---------------------------------------------------------------- baselines
def baseline_predictions(X_train: pd.DataFrame, y_train: pd.Series, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Three reference forecasts every model must beat (ADR-010).

    - persistence:    traffic at T-1 (``lag_1``)
    - seasonal_naive: same hour last week (``lag_168``)
    - hour_dow_mean:  mean of the training target for that (hour, day-of-week)
    Only the training split is used to fit the hour x dow table.
    """
    table = y_train.groupby([X_train["hour"], X_train["dow"]]).mean()
    keys = pd.MultiIndex.from_arrays([X["hour"], X["dow"]])
    hd = table.reindex(keys).to_numpy()
    hd = np.where(np.isnan(hd), float(y_train.mean()), hd)
    return {
        "persistence": X["lag_1"].to_numpy(dtype=float),
        "seasonal_naive": X["lag_168"].to_numpy(dtype=float),
        "hour_dow_mean": hd,
    }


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
    "persistence": lambda: LagBaseline("lag_1"),
    "seasonal_naive": lambda: LagBaseline("lag_168"),
    "hour_dow_mean": HourDowMean,
}


# ---------------------------------------------------------------- tuning
def select_config(grid: pd.DataFrame, score: str = "val_MAE", tolerance: float = 0.01,
                  simplicity: list[tuple[str, bool]] | None = None) -> pd.Series:
    """Pick one row of a tuning grid.

    Candidates are rows within ``tolerance`` (relative) of the best ``score``. Among
    them, the simplest wins, ordered by ``simplicity`` = [(column, ascending), ...].
    With no simplicity order, the best score wins outright.
    """
    best = grid[score].min()
    cand = grid[grid[score] <= best * (1 + tolerance)]
    if simplicity:
        cols, asc = zip(*simplicity)
        cand = cand.sort_values(list(cols) + [score], ascending=list(asc) + [True])
    else:
        cand = cand.sort_values(score)
    return cand.iloc[0]


# ---------------------------------------------------------------- results table
def result_row(model: str, split: str, y_true, y_pred, **extra) -> dict:
    return {"model": model, "split": split, **metrics(y_true, y_pred), **extra}


def save_results(rows: list[dict], path=RESULTS_CSV) -> pd.DataFrame:
    """Upsert rows into the shared results CSV, keyed by (model, split)."""
    new = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["model"], new["split"]))
        old = old[[(m, s) not in keys for m, s in zip(old["model"], old["split"])]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["split", "MAE"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- error analysis
def segments(X: pd.DataFrame) -> pd.DataFrame:
    """Peak / off-peak and weekday / weekend / holiday labels from feature columns."""
    weekday = (X["is_weekend"] == 0) & (X["is_holiday"] == 0)
    peak = weekday & X["hour"].isin(PEAK_HOURS)
    return pd.DataFrame(
        {
            "period": np.where(peak, "peak", "off-peak"),
            "day_type": np.where(X["is_holiday"] == 1, "holiday",
                                 np.where(X["is_weekend"] == 1, "weekend", "weekday")),
            "hour": X["hour"].to_numpy(),
        },
        index=X.index,
    )


def error_by_segment(X: pd.DataFrame, y_true, y_pred, by: str) -> pd.DataFrame:
    """MAE, RMSE and row count per segment (``by`` = period, day_type or hour)."""
    seg = segments(X)[by]
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    df = pd.DataFrame({by: seg.to_numpy(), "abs": np.abs(err), "sq": err**2})
    out = df.groupby(by).agg(MAE=("abs", "mean"), RMSE=("sq", lambda s: float(np.sqrt(s.mean()))), n=("abs", "size"))
    return out


def segment_labels(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Peak / off-peak, weekday / weekend and month for each target hour (from the index)."""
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
