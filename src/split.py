"""Chronological train / validation / test split and the model-ready datasets.

Split (ADR-003): train 2012-10 -> 2016-12, validation 2017, test 2018.
Features (ADR-009): see src/features.py.

Pipeline
--------
1. Load the cleaned hourly series (``data/processed/metro_clean.csv``; built if missing).
2. Boundary guard: an interpolated gap that touches a split boundary would let the
   earlier split see a value from the later one (ADR-008 leakage note). Any such
   gap is turned back into a long gap (NaN), and the check is re-run and asserted.
3. Build features on the *whole* series, then split by the target hour. Validation's
   first lags legitimately reach back into late 2016: that is the past, not leakage.
4. Leakage-safe filtering (``features.filter_rows``). Validation and test also drop
   rows whose target was interpolated, so scores are on real observations only.
5. Save ``train.csv`` / ``val.csv`` / ``test.csv`` and ``features.json``
   (feature groups for ablation, row counts, guard report).

Run:  python -m src.split
Use:  from src.split import load_split;  X, y, meta = load_split("train")
"""
from __future__ import annotations

import json

import pandas as pd

from src.config import DATA_PROCESSED, TARGET, TIME_COL, TRAIN_END, VAL_END
from src.features import META_COLS, build_features, feature_columns, filter_rows

CLEAN_CSV = DATA_PROCESSED / "metro_clean.csv"
FEATURES_JSON = DATA_PROCESSED / "features.json"
SPLITS = ("train", "val", "test")
BOUNDARIES = [pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)]


# ---------------------------------------------------------------- boundary guard
def imputed_runs(clean: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first, last) hour of each consecutive run of interpolated hours."""
    imp = clean["is_imputed"].astype(bool)
    run_id = (imp != imp.shift()).cumsum()
    runs = clean.index.to_series()[imp].groupby(run_id[imp])
    return [(g.iloc[0], g.iloc[-1]) for _, g in runs]


def runs_crossing_boundaries(clean: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Runs whose interpolation used values from both sides of a boundary B.

    A run [s, e] is interpolated between the observed hours s-1 and e+1. It mixes
    splits when some imputed hour is <= B and e+1 > B, i.e. s <= B <= e.
    """
    return [(s, e) for s, e in imputed_runs(clean) if any(s <= b <= e for b in BOUNDARIES)]


def guard_boundaries(clean: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Un-impute any interpolated run that touches a split boundary."""
    clean = clean.copy()
    crossing = runs_crossing_boundaries(clean)
    for s, e in crossing:
        clean.loc[s:e, TARGET] = float("nan")
        clean.loc[s:e, "is_imputed"] = 0
        clean.loc[s:e, "in_long_gap"] = 1
    assert not runs_crossing_boundaries(clean), "an imputed gap still crosses a split boundary"
    return clean, [(str(s), str(e)) for s, e in crossing]


# ---------------------------------------------------------------- split
def assign_split(index: pd.DatetimeIndex) -> pd.Series:
    b1, b2 = BOUNDARIES
    lab = pd.Series("test", index=index)
    lab[index <= b2] = "val"
    lab[index <= b1] = "train"
    return lab


def train_weather_categories(clean: pd.DataFrame) -> list[str]:
    """weather_main values seen in the training period (fixed one-hot columns)."""
    train = clean.loc[clean.index <= BOUNDARIES[0], "weather_main"].dropna()
    return sorted(train.unique().tolist())


def make_datasets(clean: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    clean, crossing = guard_boundaries(clean)
    cats = train_weather_categories(clean)
    frame, groups = build_features(clean, cats)
    labels = assign_split(pd.DatetimeIndex(frame.index))

    out, reports = {}, {}
    for name in SPLITS:
        part = frame.loc[labels == name]
        out[name], reports[name] = filter_rows(part, groups, drop_imputed_target=(name != "train"))

    # sanity: strictly ordered, non-overlapping, never shuffled
    tr, va, te = (out[s].index for s in SPLITS)
    assert tr.max() <= BOUNDARIES[0] < va.min() and va.max() <= BOUNDARIES[1] < te.min()
    for s in SPLITS:
        assert out[s].index.is_monotonic_increasing
        assert not out[s][feature_columns(groups)].isna().any().any()

    meta = {
        "target": TARGET,
        "row_convention": "row = target hour T; features use information up to T-1",
        "feature_groups": groups,
        "meta_columns": META_COLS,
        "weather_categories": cats,
        "boundaries": {"train_end": TRAIN_END, "val_end": VAL_END},
        "boundary_guard_unimputed_runs": crossing,
        "rows": reports,
        "spans": {s: [str(out[s].index.min()), str(out[s].index.max())] for s in SPLITS},
    }
    return out, meta


# ---------------------------------------------------------------- io
def load_clean() -> pd.DataFrame:
    if not CLEAN_CSV.exists():
        from src.preprocess import clean

        df = clean(verbose=False)
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_CSV)
        return df
    return pd.read_csv(CLEAN_CSV, index_col=TIME_COL, parse_dates=[TIME_COL])


def save(datasets: dict[str, pd.DataFrame], meta: dict) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, df in datasets.items():
        df.to_csv(DATA_PROCESSED / f"{name}.csv")
    FEATURES_JSON.write_text(json.dumps(meta, indent=2))


def load_feature_groups() -> dict:
    return json.loads(FEATURES_JSON.read_text())["feature_groups"]


def load_split(name: str, include: list[str] | None = None, exclude: list[str] | None = None):
    """Return (X, y, meta) for one split. ``include`` / ``exclude`` pick feature groups."""
    if name not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    df = pd.read_csv(DATA_PROCESSED / f"{name}.csv", index_col=TIME_COL, parse_dates=[TIME_COL])
    cols = feature_columns(load_feature_groups(), include, exclude)
    return df[cols], df[TARGET], df[META_COLS]


def main() -> None:
    datasets, meta = make_datasets(load_clean())
    save(datasets, meta)
    print(f"weather categories (from train): {meta['weather_categories']}")
    print(f"boundary guard, runs un-imputed: {meta['boundary_guard_unimputed_runs'] or 'none'}")
    for s in SPLITS:
        r, (a, b) = meta["rows"][s], meta["spans"][s]
        print(
            f"{s:5s} {r['rows_out']:6,} rows  {a[:13]} -> {b[:13]}  "
            f"(dropped: target in gap {r['dropped_target_in_gap']:,}, "
            f"window hits gap {r['dropped_window_hits_gap']:,}, "
            f"imputed target {r['dropped_imputed_target']:,})"
        )
    n = sum(len(v) for v in meta["feature_groups"].values())
    print(f"{n} features: " + ", ".join(f"{k} {len(v)}" for k, v in meta["feature_groups"].items()))
    print(f"saved to {DATA_PROCESSED}")


if __name__ == "__main__":
    main()
