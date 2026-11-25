---
tags: [decision, ui]
status: accepted
date: 2026-11-25
---
# ADR-006 UI with Streamlit

## Decision (accepted)
Streamlit app in `app/app.py` (with helper logic in `src/ui_helpers.py`), auto-discovering saved models from `models/*.joblib` alongside `docs/assets/models/results.csv` and `docs/assets/models/predictions/*_test.csv`.

## Features implemented
- **Tab 1 — Live Forecast & What-If Simulator:** pick any date/hour (or rush-hour/holiday/weekend preset) in validation/test, view predicted vs actual traffic with a 48-hour context plot, and adjust previous-hour weather, holiday status, or `lag_1` to see live predictions across all loaded models.
- **Tab 2 — Model Benchmarking:** consolidated `results.csv` table (`MAE`, `RMSE`, `R²`, `MAPE_%`), interactive comparison chart against the 3 baselines, and model efficiency table from `models/*.json`.
- **Tab 3 — Patterns & Error Analysis (B & E):** weekly actual-vs-predicted overlay, hourly MAE curve across models, and peak/off-peak & weekday/weekend/holiday segment comparison.
- **Tab 4 — Explainability (F):** global top-15 feature importance + local per-hour SHAP contribution breakdown (handling `ChangeFromLastHour` models cleanly).

## Why
Pure Python, fast to build, integrates directly with the sklearn pipeline and automatically supports teammates' upcoming models (PCA, Boosting) without UI code changes.

## Related
[[Decision Log]]
