---
tags: [decision, dataset]
status: accepted
date: 2026-11-20
---
# ADR-001 Dataset Choice

## Context
The brief requires a real-world traffic dataset with a citable original source, supporting EDA, feature engineering (lags, rolling, calendar, weather, neighbouring sensors), a chronological split and a UI.

## Options considered
See [[Datasets Considered]]. Shortlist: **LargeST** (San Diego subset), **PEMS04/08**, **Metro Interstate**. Rejected: UCI Traffic Flow Forecasting, Kaggle "4 junctions".

## Decision
Use **[[Metro Interstate Traffic Volume]]** (UCI id 492).

## Why
- Weather and holiday features are included; no external join needed.
- 6 years of hourly data, so seasonal patterns and a clean chronological split.
- Real data-quality problems (duplicates, ~1-year gap, outliers) give good EDA material.
- Small (~400 KB), so fast to iterate; simple UI.
- Clear source (MnDOT ATR 301), CC BY 4.0.

## Consequences
- ❗ **Single sensor**: no neighbouring-sensor features, no sensor holdout, no "variation across sensors". State this in the report's limitations.
- Avoid analysis D's "change in sensor set" part.
- The dataset is widely used, so expect viva questions probing originality. Our feature engineering and analysis must be our own.
- Observed weather creates a leakage issue; see [[ADR-004 Weather Leakage Policy]].

## Related
[[Decision Log]] · [[Datasets Considered]]
