---
tags: [project, roadmap]
---
# Roadmap

## 1. Setup
- [x] Project structure, README, requirements
- [x] Obsidian vault in `docs/`
- [x] `git init` and push to GitHub (`sidtricoder/notraffic-forecast`)
- [ ] Assign owners in [[Team & Contributions]]
- [ ] Confirm 🟡 proposed decisions in [[Decision Log]]

## 2. EDA & cleaning → `notebooks/01_eda.ipynb`
- [x] Download data (`python -m src.data`)
- [x] Describe span, frequency, units, types, missingness
- [x] Verify quirks in [[Metro Interstate Traffic Volume]] (duplicates, gap, outliers, holidays)
- [x] Reindex to a full hourly range; gap handling per [[ADR-008 Cleaning Strategy]]
- [x] Findings written up in [[EDA Findings]]
- [x] Plots: hour-of-day, weekday vs weekend, month/season, weather

## 3. Feature engineering → `src/features.py`
- [ ] Lags 1, 2, 3, 24, 168 h
- [ ] Rolling mean/std over 3, 6, 24 h (shift first)
- [ ] Calendar: hour, dow, month, weekend, holiday; sin/cos encodings
- [ ] Weather per [[ADR-004 Weather Leakage Policy]]
- [ ] Drop rows with lag windows crossing gaps

## 4. Split → per [[ADR-003 Chronological Split]]

## 5. Benchmarking → `notebooks/02_models.ipynb`
- [ ] Baselines: last hour, same hour last week, hour×dow mean
- [ ] Decision Tree, Random Forest, PCA + regressor
- [ ] Boosting: AdaBoost, GradientBoosting, XGBoost, LightGBM, CatBoost
- [ ] Tune on validation only; one results table (MAE, RMSE, R², MAPE) on test
- [ ] Save models to `models/`

## 6. Analyses → per [[ADR-005 Analyses Selected]]
- [ ] B · [ ] E · [ ] F · [ ] (C backup)

## 7. UI → per [[ADR-006 UI with Streamlit]]

## 8. Report and viva
- [ ] Write the PDF report from vault notes
- [ ] README reproduce section
- [ ] Mock viva using [[Viva Questions]]
