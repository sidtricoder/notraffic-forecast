---
tags: [project, roadmap]
---
# Roadmap

## 1. Setup
- [x] Project structure, README, requirements
- [x] Obsidian vault in `docs/`
- [x] `git init` and push to GitHub (`sidtricoder/notraffic-forecast`)
- [ ] Assign owners in [[Team & Contributions]]
- [x] Confirm 🟡 proposed decisions in [[Decision Log]] (ADR-002 to 005 accepted 2026-11-22)

## 2. EDA & cleaning → `notebooks/01_eda.ipynb`
- [x] Download data (`python -m src.data`)
- [x] Describe span, frequency, units, types, missingness
- [x] Verify quirks in [[Metro Interstate Traffic Volume]] (duplicates, gap, outliers, holidays)
- [x] Reindex to a full hourly range; gap handling per [[ADR-008 Cleaning Strategy]]
- [x] Findings written up in [[EDA Findings]]
- [x] Plots: hour-of-day, weekday vs weekend, month/season, weather

## 3. Feature engineering → `src/features.py` · [[ADR-009 Feature Set]]
- [x] Lags 1, 2, 3, 24, 168 h
- [x] Rolling mean/std over 3, 6, 24 h (shift first)
- [x] Calendar: hour, dow, month, weekend, holiday; sin/cos encodings
- [x] Weather per [[ADR-004 Weather Leakage Policy]] (previous hour, snow flag)
- [x] Drop rows with lag windows crossing gaps
- [x] Leakage tests in `tests/test_features.py` (`python -m pytest tests -q`)

## 4. Split → `src/split.py` · per [[ADR-003 Chronological Split]]
- [x] Train 2012–16 / val 2017 / test 2018, split by target hour
- [x] Boundary guard: no interpolated gap crosses a split boundary (none on the real data)
- [x] Save `train` / `val` / `test` + `features.json` (groups for ablation) to `data/processed/`
- [x] Run on the real data: 25,417 / 8,591 / 6,503 rows, 36 features (see [[ADR-009 Feature Set]])

## 5. Benchmarking → one notebook per model, shared protocol in `src/evaluate.py` · [[ADR-010 Evaluation Protocol]]
- [x] Shared metrics, baselines, selection rule and results table (`src/evaluate.py`, `tests/test_evaluate.py`)
- [x] Baselines: persistence (last hour), seasonal naive (same hour last week), hour×dow mean (same names in the notebooks and `src/train.py`)
- [x] Decision Tree → `notebooks/02_decision_tree.ipynb` · [[ADR-011 Decision Tree]]: test MAE 153.1 (best baseline 267.2). Target form tuned per [[ADR-012 Target Form]]
- [x] Random Forest → `notebooks/03_random_forest.ipynb` · [[ADR-013 Random Forest]]: change-form RF, test MAE 135.7 (best baseline 267.2)
- [x] Compare level vs change for AdaBoost.R2 and Gradient Boosting (both selected change)
- [ ] Compare level vs change in the remaining boosting grids
- [x] PCA + regressor → `python -m src.train --models linear pca_linear` · [[ADR-015 PCA Linear Regression]]: 27 components, test MAE 293.7 (does not beat the best baseline 267.2); exported to the dashboard
- [x] AdaBoost.R2 and Gradient Boosting → notebooks 04 and 05, [[ADR-014 Boosting Benchmarks]]
- [ ] Boosting: XGBoost, LightGBM, CatBoost
- [ ] Tune on validation only; one results table (MAE, RMSE, R², MAPE) on test
- [ ] Save models to `models/`

## 6. Analyses → per [[ADR-005 Analyses Selected]]
- [ ] B · [ ] E · [ ] F · [ ] (C backup)

## 7. UI → per [[ADR-006 UI with Streamlit]]
- [x] Interactive Streamlit app in `app/app.py` + `src/ui_helpers.py` (live forecast, what-if simulator, benchmarking, error analysis, local SHAP)

## 8. Report and viva
- [ ] Write the PDF report from vault notes
- [ ] README reproduce section
- [ ] Mock viva using [[Viva Questions]]
