"""Cleaning pipeline for the Metro Interstate Traffic Volume dataset.

Steps (each justified in docs/Decisions/ADR-008 Cleaning Strategy.md):
1. Normalise the holiday column and spread holiday labels to the whole day.
2. Collapse duplicate timestamps (one row per hour).
3. Mark physically impossible weather values as missing.
4. Reindex to a complete hourly range so gaps become explicit NaN rows.
5. Fill short gaps (<= MAX_INTERP_HOURS) by time interpolation; leave long gaps as NaN.

Run:  python -m src.preprocess
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, TARGET, TIME_COL
from src.data import load_raw

MAX_INTERP_HOURS = 3      # gaps up to this length are interpolated
TEMP_MIN_K = 220.0        # ~ -53 C; anything below is a sensor/logging fault
RAIN_MAX_MM = 100.0       # > 100 mm in one hour is not plausible for Minneapolis

WEATHER_NUM = ["temp", "rain_1h", "snow_1h", "clouds_all"]
WEATHER_CAT = ["weather_main", "weather_description"]

PROCESSED_CSV = DATA_PROCESSED / "metro_clean.csv"


def normalise_holiday(df: pd.DataFrame) -> pd.DataFrame:
    """Holiday names are only recorded on the 00:00 row; spread them to all 24 hours."""
    df = df.copy()
    h = df["holiday"].astype("string").str.strip()
    h = h.where(~h.isin(["None", "none", ""]), pd.NA)
    day = df[TIME_COL].dt.normalize()
    day_to_name = pd.Series(h.values, index=day).dropna()
    day_to_name = day_to_name[~day_to_name.index.duplicated()]
    df["holiday"] = day.map(day_to_name)
    df["is_holiday"] = df["holiday"].notna().astype(int)
    return df


def collapse_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Same hour can appear several times (one row per weather description).

    Traffic and numeric weather are identical across such rows, so we keep the
    first row's values and join the weather descriptions.
    """
    n_before = len(df)
    agg = {c: "first" for c in df.columns if c != TIME_COL}
    for c in WEATHER_CAT:
        agg[c] = lambda s: "|".join(pd.unique(s.astype(str)))
    agg[TARGET] = "mean"
    out = df.groupby(TIME_COL, as_index=False).agg(agg)
    out["weather_main"] = out["weather_main"].str.split("|").str[0]
    return out, n_before - len(out)


def fix_impossible_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    report = {
        "temp_below_min": int((df["temp"] < TEMP_MIN_K).sum()),
        "rain_above_max": int((df["rain_1h"] > RAIN_MAX_MM).sum()),
    }
    df.loc[df["temp"] < TEMP_MIN_K, "temp"] = np.nan
    df.loc[df["rain_1h"] > RAIN_MAX_MM, "rain_1h"] = np.nan
    return df, report


def reindex_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Insert missing hours as NaN rows and flag them."""
    df = df.set_index(TIME_COL).sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name=TIME_COL)
    df = df.reindex(full)
    df["was_missing"] = df[TARGET].isna().astype(int)
    return df


def gap_lengths(missing: pd.Series) -> pd.Series:
    """Length (in hours) of the missing run each row belongs to (0 if observed)."""
    run_id = (missing != missing.shift()).cumsum()
    lengths = missing.groupby(run_id).transform("size")
    return lengths.where(missing.astype(bool), 0)


def fill_short_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate gaps <= MAX_INTERP_HOURS; long gaps stay NaN (excluded later).

    Note: interpolation uses the value after the gap. This is fine for building a
    clean *history*, but lag features are always computed with shift(>=1), so the
    model never sees the target hour itself.
    """
    df = df.copy()
    gl = gap_lengths(df["was_missing"])
    short = (gl > 0) & (gl <= MAX_INTERP_HOURS)

    cols = [TARGET] + WEATHER_NUM
    interp = df[cols].interpolate(method="time", limit_area="inside")
    # target: fill only inside short gaps
    df.loc[short, TARGET] = interp.loc[short, TARGET]
    # weather: also fill isolated NaNs created by fix_impossible_values
    for c in WEATHER_NUM:
        m = (short | (gl == 0)) & df[c].isna()
        df.loc[m, c] = interp.loc[m, c]

    for c in WEATHER_CAT:
        df.loc[short, c] = df[c].ffill().loc[short]
    # holiday is a property of the calendar day, not of neighbouring rows:
    # re-derive it from the date so inserted hours get the right label
    # (ffill here would wrongly carry a holiday name into later gaps)
    day = df.index.normalize()
    day_to_name = df["holiday"].groupby(day).first().dropna()
    df["holiday"] = pd.Series(day, index=df.index).map(day_to_name)
    df["is_holiday"] = df["holiday"].notna().astype(int)

    df["is_imputed"] = short.astype(int)
    df["in_long_gap"] = (gl > MAX_INTERP_HOURS).astype(int)
    return df


FAULT_MAX_VOLUME = 100    # < 100 veh/h between 07:00-20:00 on a non-holiday = suspect


def flag_suspect_faults(df: pd.DataFrame) -> pd.DataFrame:
    """Flag (not remove) daytime near-zero readings: likely sensor faults or closures."""
    df = df.copy()
    daytime = (df.index.hour >= 7) & (df.index.hour <= 20)
    df["suspect_fault"] = (
        daytime & (df[TARGET] < FAULT_MAX_VOLUME) & (df["is_holiday"] == 0)
    ).astype(int)
    return df


def clean(df: pd.DataFrame | None = None, verbose: bool = True) -> pd.DataFrame:
    if df is None:
        df = load_raw()
    n_raw = len(df)
    df = normalise_holiday(df)
    df, n_dups = collapse_duplicates(df)
    df, bad = fix_impossible_values(df)
    df = reindex_hourly(df)
    n_missing = int(df["was_missing"].sum())
    df = fill_short_gaps(df)
    df = flag_suspect_faults(df)
    if verbose:
        print(f"holiday days:             {df.loc[df.is_holiday == 1].index.normalize().nunique()}")
        print(f"suspect fault hours:      {int(df['suspect_fault'].sum())}")
        print(f"raw rows:                 {n_raw:,}")
        print(f"duplicate rows removed:   {n_dups:,}")
        print(f"impossible values -> NaN: {bad}")
        print(f"missing hours inserted:   {n_missing:,}")
        print(f"  short gaps imputed:     {int(df['is_imputed'].sum()):,}")
        print(f"  hours in long gaps:     {int(df['in_long_gap'].sum()):,}")
        print(f"final hourly rows:        {len(df):,}")
    return df


if __name__ == "__main__":
    out = clean()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED_CSV)
    print(f"Saved to {PROCESSED_CSV}")
