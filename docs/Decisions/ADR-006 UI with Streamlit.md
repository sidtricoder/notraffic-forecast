---
tags: [decision, ui]
status: proposed
date: 2026-11-20
---
# ADR-006 UI with Streamlit

## Decision (proposed)
Streamlit app in `app/app.py`, loading saved models from `models/`.

## Features
- **Core:** pick a date and hour plus a model, then see the prediction vs the actual value and the last 24–48 h of traffic.
- **Extras (for marks):** side-by-side model comparison, a "what if" weather toggle (e.g. snow), SHAP explanation per prediction, an error dashboard.

## Why
Pure Python, fast to build, integrates directly with the sklearn pipeline.

## Related
[[Decision Log]]
