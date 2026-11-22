"""Feature engineering for next-hour traffic prediction.

Decisions: docs/Decisions/ADR-009 Feature Set.md (built on ADR-002, ADR-004, ADR-008).

Row convention
--------------
Each row is indexed by the **target hour** T. The model predicts
``traffic_volume`` at T using only information available at the end of hour T-1
(the "current" hour at prediction time). This is the same as ADR-002's
"predict t+1 from information at t", with t = T-1.

- Lags:     traffic at T-1, T-2, T-3, T-24, T-168.
- Rolling:  mean / std over T-w .. T-1 (``shift(1)`` before ``rolling``).
- Calendar: properties of T itself. The calendar is known in advance, so no leakage.
- Weather:  observed at T-1 only (ADR-004). Weather at T would be a perfect forecast.

Every lag / rolling / weather value comes from a *time* shift on a complete hourly
index (ADR-008), never a row shift. A window that touches a long gap is NaN, and
the row is dropped by ``filter_rows``.

Run the full pipeline (features + split + save) with:  python -m src.split
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET

LAGS = [1, 2, 3, 24, 168]
ROLL_WINDOWS = [3, 6, 24]
WEATHER_NUM = ["temp", "rain_1h", "snow_1h", "clouds_all"]

# Columns kept next to the features for analysis (E) and filtering. Never model inputs.
META_COLS = ["target_imputed", "suspect_fault"]


# ---------------------------------------------------------------- feature blocks
def lag_features(y: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({f"lag_{k}": y.shift(k) for k in LAGS}, index=y.index)


def rolling_features(y: pd.Series) -> pd.DataFrame:
    past = y.shift(1)  # the window ends at T-1: the target hour is never included
    out = {}
    for w in ROLL_WINDOWS:
        r = past.rolling(window=w, min_periods=w)  # any missing hour -> NaN -> row dropped
        out[f"roll_mean_{w}"] = r.mean()
        out[f"roll_std_{w}"] = r.std()
    return pd.DataFrame(out, index=y.index)


def calendar_features(index: pd.DatetimeIndex, is_holiday: pd.Series) -> pd.DataFrame:
    hour, dow = index.hour, index.dayofweek
    return pd.DataFrame(
        {
            "hour": hour,
            "dow": dow,
            "month": index.month,
            "is_weekend": (dow >= 5).astype(int),
            "is_holiday": is_holiday.to_numpy().astype(int),
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
        },
        index=index,
    )


def weather_features(df: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Previous-hour weather (ADR-004). ``categories`` = weather_main values seen in train."""
    prev = df[WEATHER_NUM + ["weather_main"]].shift(1)
    out = pd.DataFrame(index=df.index)
    out["temp_c_prev"] = prev["temp"] - 273.15
    out["rain_1h_prev"] = prev["rain_1h"]
    out["snow_1h_prev"] = prev["snow_1h"]
    out["clouds_prev"] = prev["clouds_all"]
    main = prev["weather_main"]
    for c in categories:
        out[f"wx_prev_{c.lower()}"] = (main == c).astype(float)
    out["is_snow_prev"] = ((main == "Snow") | (prev["snow_1h"] > 0)).astype(float)
    # keep NaN where the previous hour is unobserved, so filter_rows can drop it
    out.loc[main.isna(), [c for c in out.columns if c.startswith(("wx_", "is_snow"))]] = np.nan
    return out


# ---------------------------------------------------------------- assembly
def build_features(clean: pd.DataFrame, weather_categories: list[str]) -> tuple[pd.DataFrame, dict]:
    """Return (frame, feature_groups). Frame = target + all features + META_COLS, unfiltered."""
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise TypeError("expected the cleaned frame indexed by date_time")
    if clean.index.has_duplicates or (clean.index.to_series().diff().dropna() != pd.Timedelta("1h")).any():
        raise ValueError("index must be a complete hourly range (run src.preprocess first)")

    y = clean[TARGET]
    blocks = {
        "lags": lag_features(y),
        "rolling": rolling_features(y),
        "calendar": calendar_features(clean.index, clean["is_holiday"]),
        "weather": weather_features(clean, weather_categories),
    }
    groups = {name: list(b.columns) for name, b in blocks.items()}
    meta = pd.DataFrame(
        {
            "target_imputed": clean["is_imputed"].astype(int),
            "suspect_fault": clean["suspect_fault"].astype(int),
            "in_long_gap": clean["in_long_gap"].astype(int),
        },
        index=clean.index,
    )
    frame = pd.concat([y.rename(TARGET), *blocks.values(), meta], axis=1)
    return frame, groups


def filter_rows(frame: pd.DataFrame, groups: dict, drop_imputed_target: bool) -> tuple[pd.DataFrame, dict]:
    """Leakage-safe row filtering.

    1. Target in a long gap (NaN): nothing to learn or score.
    2. Any feature NaN: its lag / rolling / weather window reaches into a long gap
       (or before the start of the series).
    3. Optionally, target was interpolated: used for validation and test so scores
       are computed on real observations only.
    """
    feats = [c for cols in groups.values() for c in cols]
    report = {"rows_in": len(frame)}
    m_target = frame[TARGET].isna() | (frame["in_long_gap"] == 1)
    m_feat = ~m_target & frame[feats].isna().any(axis=1)
    m_imp = ~m_target & ~m_feat & (frame["target_imputed"] == 1) if drop_imputed_target else pd.Series(False, index=frame.index)
    report["dropped_target_in_gap"] = int(m_target.sum())
    report["dropped_window_hits_gap"] = int(m_feat.sum())
    report["dropped_imputed_target"] = int(m_imp.sum())
    out = frame.loc[~(m_target | m_feat | m_imp)].drop(columns=["in_long_gap"])
    report["rows_out"] = len(out)
    return out, report


def feature_columns(groups: dict, include: list[str] | None = None, exclude: list[str] | None = None) -> list[str]:
    """Pick feature columns by group, e.g. ``feature_columns(g, exclude=["weather"])`` for ablation."""
    names = include or list(groups)
    names = [n for n in names if n not in (exclude or [])]
    return [c for n in names for c in groups[n]]
