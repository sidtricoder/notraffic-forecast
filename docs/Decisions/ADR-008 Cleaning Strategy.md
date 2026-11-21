---
tags: [decision, eda, preprocessing]
status: accepted
date: 2026-11-20
---
# ADR-008 Cleaning Strategy

Implemented in `src/preprocess.py`; evidence in `notebooks/01_eda.ipynb` and [[EDA Findings]].

## Context
The raw data (48,204 rows) is not a clean hourly series. It has duplicate hours, missing hours (including a ~10-month gap), impossible weather values, holiday labels only on 00:00, and a few suspicious near-zero readings.

## Decisions

| Issue | Evidence | Decision | Why |
|---|---|---|---|
| Duplicate timestamps | 7,629 extra rows; the same hour repeats once per weather description; **0** conflicts in `traffic_volume` | Collapse to one row per hour; keep the first `weather_main`; join the descriptions | Duplicates are an artefact of the weather join, not real observations. Keeping them would over-weight those hours |
| Missing hours | 11,976 of 52,551 expected hours; median gap 1 h | Reindex to a complete hourly range and flag `was_missing` | Lags must be computed in time, not rows. See [[Lag and Rolling Features]] |
| Short gaps (≤ 3 h) | 2,771 hours | Time interpolation, flagged `is_imputed` | Traffic is smooth over a few hours. Keeps lag features usable |
| Long gaps (> 3 h) | 9,205 hours; largest **2014-08-08 → 2015-06-11** (7,386 h) | Leave as NaN, flagged `in_long_gap`; exclude from training and evaluation | Interpolating days or months would invent data |
| `temp` = 0 K | 10 rows (Jan–Feb 2014) | Set to NaN, then interpolate | Physically impossible (logging fault) |
| `rain_1h` = 9,831 mm | 1 row (2016-07-11) | Set to NaN, then interpolate | Impossible. The world record for one hour is ~300 mm |
| Holiday only on 00:00 | 61 labels, all at hour 0 | Map the label to the whole calendar day by date (53 days survive outside long gaps) | A holiday affects the whole day. ⚠️ Don't forward-fill: an earlier bug did, and inflated holidays to 635 days |
| Near-zero daytime traffic | 18 hours on 4 days (mostly 2016-07-23, 2015-07-25) | **Flag** `suspect_fault`, don't remove | Likely sensor fault or road closure. Kept for error analysis (E); can be excluded from training as an experiment |

## Thresholds
`MAX_INTERP_HOURS = 3`, `TEMP_MIN_K = 220`, `RAIN_MAX_MM = 100`, `FAULT_MAX_VOLUME = 100` (07:00–20:00, non-holiday).

## Leakage note
Interpolation inside short gaps uses the value *after* the gap. That's acceptable because every model feature is lagged by ≥ 1 h, so the model never sees the hour it predicts. Only 5% of hours are imputed. Interpolation never spans the train/val/test boundaries (2016-12-31, 2017-12-31): check this in the feature step. See [[Data Leakage]].

## Consequences
- The clean output `data/processed/metro_clean.csv` has 52,551 hourly rows with flags `was_missing`, `is_imputed`, `in_long_gap`, `suspect_fault`, `is_holiday`.
- The training set loses the 2014-08 → 2015-06 period. Train still covers ~3 years.
- Viva: be able to justify each threshold.

## Related
[[Decision Log]] · [[EDA Findings]] · [[Metro Interstate Traffic Volume]]
