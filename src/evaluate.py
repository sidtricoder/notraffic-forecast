"""Shared evaluation for every model: metrics, baselines and the results table.

Decisions: docs/Decisions/ADR-010 Evaluation Protocol.md

Every model notebook (decision tree, random forest, PCA, boosting) scores itself
with the same functions here, so the consolidated table compares like with like.

- ``metrics``            MAE, RMSE, R², MAPE (MAPE skips actuals < MAPE_MIN_ACTUAL)
- ``baseline_predictions`` persistence (lag_1), seasonal naive (lag_168), hour x dow mean
- ``select_config``      pick a hyperparameter row: best validation MAE, ties to the simplest
- ``save_results``       upsert rows into docs/assets/models/results.csv by (model, split)
- ``error_by_segment``   MAE by peak / off-peak, weekday / weekend, hour (analysis E)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ROOT

RESULTS_DIR = ROOT / "docs" / "assets" / "models"
RESULTS_CSV = RESULTS_DIR / "results.csv"

# Night traffic is a few hundred vehicles/h, so percentage errors there explode.
# MAPE is computed only on hours with at least this many vehicles (ADR-010).
MAPE_MIN_ACTUAL = 100.0

# Weekday rush hours from EDA Findings (peaks ~07:00 and ~16:00), non-holiday only.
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
    """Peak / off-peak and weekday / weekend labels for each row."""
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
