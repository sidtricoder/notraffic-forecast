---
tags: [eda, analysis]
---
# EDA Findings

Source: `notebooks/01_eda.ipynb`. Cleaning decisions: [[ADR-008 Cleaning Strategy]].

## Data at a glance
- 48,204 raw rows → **52,551 hourly rows** after reindexing (2012-10-02 09:00 → 2018-09-30 23:00)
- Target `traffic_volume`: 0–7,280 veh/h, bimodal (night vs day)

![[target_hist.png]]

## Coverage and gaps
Most gaps are 1 hour long, but there is a ~10-month hole (2014-08 → 2015-06) and several multi-day gaps.

![[coverage.png]]

## Rush hours: weekday vs weekend
- Weekdays: double peak, **~6,000 at 07:00** and **~6,200 at 16:00**, with a dip to ~4,400 at 10:00.
- Weekends: one plateau (~4,400, 12:00–16:00). Late nights are busier than on weekdays.

![[hourly_weekday_weekend.png]]
![[heatmap_dow_hour.png]]

## Holidays
53 holiday days. On holiday weekdays the rush-hour peaks vanish, and daytime traffic drops from **5,137 to 3,605 (−30%)**. So the holiday flag matters.

![[holiday_profile.png]]

## Seasonality
Mild: December and January are ~10% lower than the summer months. There's no strong long-term trend.

![[seasonal.png]]

## Weather
Compared at the same hours (weekday 07:00–19:00):
- **Snow:** mean 4,479 vs 5,075 (**−12%**). This is the only clear effect.
- **Rain:** 5,045 vs 5,075 (negligible).
- Temperature correlation: 0.10.

Expectation: weather features will add little once lags are present. Worth confirming in ablation.

![[weather_box.png]]

## Autocorrelation: which lags matter
| Lag | Corr |
|---|---|
| 1 h | 0.915 |
| 2 h | 0.730 |
| 3 h | 0.520 |
| 24 h | 0.863 |
| **168 h** (same hour last week) | **0.946** |

So the key features are lags 1, 24 and 168, and the "same hour last week" baseline will be strong.

![[autocorr.png]]

## Outliers and faults
![[outliers_box.png]]
- 10 × temp 0 K, 1 × rain 9,831 mm, and 18 suspect near-zero daytime hours. See [[ADR-008 Cleaning Strategy]].

## Implications for the next step
- Features: lags 1, 2, 3, 24, 168; rolling means; hour × weekday; holiday; a snow flag.
- Baselines to beat: last hour and same hour last week.
- Exclude `in_long_gap` rows and rows whose lags fall into a long gap.
