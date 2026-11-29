---
tags: [decision, features, leakage]
status: accepted
date: 2026-11-22
---
# ADR-009 Feature Set and Row Filtering

Implemented in `src/features.py` (features, filtering) and `src/split.py` (boundary guard, split, saving). Checked by `tests/test_features.py`.

## Context
Every model in step 5 must train on the same features and rows ([[ADR-002 Target and Horizon]], [[ADR-003 Chronological Split]]). Features must use only information available at prediction time ([[Data Leakage]]). The cleaned series has long gaps that lag windows can reach into ([[ADR-008 Cleaning Strategy]]).

## Row convention
Each row is indexed by the **target hour T**. The model predicts `traffic_volume` at T from information available at the end of T−1. This is ADR-002's "predict t+1 from information at t", with t = T−1.

## Decision: 36 features in 4 groups

| Group | Features | Why |
|---|---|---|
| `lags` (5) | `lag_1`, `lag_2`, `lag_3`, `lag_24`, `lag_168` | Autocorrelation 0.915 / 0.730 / 0.520 / 0.863 / **0.946** ([[EDA Findings]]). 1 h = momentum, 24 h = same hour yesterday, 168 h = same hour last week |
| `rolling` (6) | `roll_mean_w`, `roll_std_w` for w = 3, 6, 24 | Local level and volatility. Computed as `y.shift(1).rolling(w)`, so the window is T−w … T−1 and never contains T |
| `calendar` (9) | `hour`, `dow`, `month`, `is_weekend`, `is_holiday`, `hour_sin/cos`, `dow_sin/cos` | Properties of T itself. The calendar is known in advance, so this isn't leakage. Holidays cut daytime traffic by 30%. Sin/cos puts 23:00 next to 00:00 |
| `weather` (16) | `temp_c_prev`, `rain_1h_prev`, `snow_1h_prev`, `clouds_prev`, 11 one-hot `wx_prev_<weather_main>`, `is_snow_prev` | Observed at **T−1 only** ([[ADR-004 Weather Leakage Policy]]). Snow is the only clear weather effect (−12%), so it gets its own flag. One-hot categories are fixed from the training period |

Raw integers (`hour`, `dow`, `month`) are kept alongside sin/cos. Trees split on the integers, and regression or PCA models use the cyclic form.

The 11 weather categories (from train) are Clear, Clouds, Drizzle, Fog, Haze, Mist, Rain, Smoke, Snow, Squall and Thunderstorm. Smoke (11 h) and Squall (2 h) are near-empty columns. They're harmless for trees; drop or merge them if a regression model complains.

Groups are saved in `data/processed/features.json`. Ablation is one call: `load_split("train", exclude=["weather"])`.

## Decision: leakage-safe row filtering
1. **Time shifts, not row shifts.** All lags and windows are computed on the complete hourly index, so a missing hour is NaN rather than a silently wrong neighbour.
2. **Drop a row if its target is in a long gap**, or if **any feature is NaN**. That covers every lag, rolling or weather window reaching into a long gap, and the first week of the series (`lag_168`). Rolling uses `min_periods = w`, so a single missing hour invalidates the window.
3. **Boundary guard.** An interpolated short gap touching 2016-12-31 23:00 or 2017-12-31 23:00 would let an earlier split see a later split's value. Any such run is turned back into a long gap, and `src/split.py` asserts that none remain. On the real data **no run crosses a boundary**.
4. **Build features first, split after.** The first validation rows' lags reach into late 2016. That's legitimate past information.
5. **Validation and test drop rows whose target was interpolated**, so scores are on real observations only. Train keeps them (2,300 rows, 9%), flagged `target_imputed`.
6. `suspect_fault` hours are **kept and flagged**, per ADR-008, for error analysis (E). All 18 are in train.

## Result on the real data (`python -m src.split`)

| Split | Rows | Span (target hour) | Dropped: target in gap | Dropped: window hits gap | Dropped: imputed target |
|---|---|---|---|---|---|
| Train | **25,417** | 2012-10-09 09:00 → 2016-12-31 23:00 | 9,173 | 2,649 | — (kept) |
| Val | **8,591** | 2017-01-01 00:00 → 2017-12-31 23:00 | 26 | 122 | 21 |
| Test | **6,503** | 2018-01-01 00:00 → 2018-09-30 23:00 | 6 | 30 | 13 |

Correlation with the target holds in every split: `lag_1` 0.916 / 0.911 / 0.915 and `lag_168` 0.941 / 0.959 / 0.946 (train / val / test). So the "same hour last week" baseline will be hard to beat.

## Options considered
- **More lags (4–23 h, 48 h):** strongly collinear with the chosen ones. Lag 2 and 3 already decay fast. Can be added in ablation if trees ask for them.
- **Same-hour weather (perfect forecast):** rejected as the default (ADR-004). Can be reported as an upper bound.
- **Forward-fill across long gaps:** rejected. It invents data ([[ADR-008 Cleaning Strategy]]).
- **Scaling inside the features:** no. Scalers and PCA are fitted on train inside a sklearn `Pipeline` in step 5.

## Consequences
- Output: `data/processed/{train,val,test}.csv` plus `features.json` (groups, row counts per drop reason, spans, guard report). Regenerate with `python -m src.split`.
- `tests/test_features.py` checks lags, the rolling window, the previous-hour weather, gap dropping and the boundary guard. It also scrambles every value from hour T onward and asserts that the features at T don't change.
- Viva: "Why is `hour` not leakage but `temp` at T is?", "Why does a row after the 2014–15 gap only come back a week later?" (`lag_168`).

## Related
[[Decision Log]] · [[Lag and Rolling Features]] · [[Data Leakage]] · [[ADR-008 Cleaning Strategy]]
