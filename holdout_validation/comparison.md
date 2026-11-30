# Model comparison: previous runs vs holdout-tuned polynomial models

Test = 6,503 hours of 2018 (2018-01-01 → 2018-09-30); every model is refitted on 2012–17 before this single test score. Validation = 2017, scored by the model fitted on 2012–16 only. Test metrics are recomputed from each model's saved predictions. Rows marked **new** come from `holdout_validation/run_holdout.py`; all other rows are the previous runs, unchanged.

Gain = MAE of the hour × weekday baseline minus the model's MAE, with a 95 % day-block bootstrap interval. MAPE uses hours with at least 100 vehicles.

## All models (sorted by test MAE)

| # | Model | Run | Tuning | Val MAE | Test MAE | Test RMSE | Test R² | Test MAPE % | Test WAPE % | Gain vs baseline [95% CI] | Fit (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | Random Forest | previous | random search, scored on 2017 | 149.1 | 135.7 | 213.9 | 0.9883 | 5.48 | 4.08 | +131.5 [+107.6, +157.1] | 6.35 |
| 2 | XGBoost | previous | random search, scored on 2017 | 151.4 | 139.3 | 216.5 | 0.9880 | 5.73 | 4.19 | +127.9 [+104.2, +153.7] | 2.73 |
| 3 | Gradient Boosting | previous | random search, scored on 2017 | 164.8 | 152.8 | 233.1 | 0.9861 | 6.55 | 4.59 | +114.4 [+90.4, +140.1] | 23.90 |
| 4 | Decision Tree | previous | grid, scored on 2017 | 168.5 | 153.1 | 237.8 | 0.9855 | 6.36 | 4.60 | +114.1 [+90.6, +139.6] | 0.40 |
| 5 | **Polynomial Regression (Elastic Net)** | **new** | grid, scored on 2017 (no CV) | 168.2 | 153.3 | 232.7 | 0.9861 | 7.02 | 4.61 | +113.9 [+90.7, +138.0] | 96.44 |
| 6 | Polynomial Regression (Elastic Net) | previous | 5-fold CV on 2012-16 | 168.7 | 153.6 | 233.2 | 0.9860 | 7.07 | 4.62 | +113.6 [+90.6, +137.9] | 89.39 |
| 7 | PCA + Polynomial Regression (Elastic Net) [32 comp.] | previous | 5-fold CV on 2012-16 | 171.9 | 156.0 | 239.1 | 0.9853 | 7.16 | 4.69 | +111.2 [+88.9, +135.1] | 24.15 |
| 8 | **PCA + Polynomial Regression (Elastic Net) [32 comp.]** | **new** | grid, scored on 2017 (no CV) | 173.5 | 158.1 | 241.3 | 0.9851 | 7.60 | 4.75 | +109.1 [+87.3, +132.7] | 30.16 |
| 9 | AdaBoost.R2 | previous | random search, scored on 2017 | 223.8 | 212.9 | 294.6 | 0.9777 | 10.93 | 6.40 | +54.3 [+29.2, +80.9] | 5.56 |
| 10 | Baseline: hour x weekday mean | previous | none | 285.5 | 267.2 | 468.5 | 0.9437 | 11.57 | 8.03 | — | — |
| 11 | Baseline: same hour last week | previous | none | 302.4 | 338.0 | 647.2 | 0.8925 | 13.55 | 10.16 | -70.9 [-107.2, -39.5] | — |
| 12 | Baseline: last hour | previous | none | 596.2 | 588.6 | 813.8 | 0.8300 | 26.76 | 17.69 | -321.4 [-356.0, -284.3] | — |

## 5-fold CV vs holdout validation (same model family, same grid)

Δ test MAE = holdout minus CV (negative = the holdout-tuned model is better). The interval is a paired day-block bootstrap of the difference on the same test days.

| Model | Tuning | Chosen settings | Val MAE | Test MAE | Test RMSE | Test R² | Δ test MAE [95% CI] |
|---|---|---|---:|---:|---:|---:|---|
| Polynomial Regression (Elastic Net) | 5-fold CV on 2012-16 | degree 3, l1 1, l2 0.001 | 168.7 | 153.6 | 233.2 | 0.9860 |  |
| Polynomial Regression (Elastic Net) | grid, scored on 2017 (no CV) | degree 3, l1 1, l2 0 | 168.2 | 153.3 | 232.7 | 0.9861 | -0.2 [-0.5, +0.0] |
| PCA + Polynomial Regression (Elastic Net) [32 comp.] | 5-fold CV on 2012-16 | PCA 0.999 var, degree 3, l1 1, l2 0.001 | 171.9 | 156.0 | 239.1 | 0.9853 |  |
| PCA + Polynomial Regression (Elastic Net) [32 comp.] | grid, scored on 2017 (no CV) | PCA 0.999 var, degree 3, l1 1, l2 0.01 | 173.5 | 158.1 | 241.3 | 0.9851 | +2.1 [+1.3, +3.0] |

## Holdout-tuned models, degree by degree

Best setting of each degree on 2017 (same within-1 % / simplest rule), refitted on 2012–17 and scored on 2018. The **bold** row is the setting chosen across all degrees.

| Model | Degree | Settings | Poly. terms | Val MAE | Test MAE | Test RMSE | Test R² | Test MAPE % | Fit (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Polynomial Regression (Elastic Net) | 1 | degree 1, l1 10, l2 0.001 | 36 | 276.6 | 277.5 | 404.6 | 0.9580 | 14.18 | 0.91 |
| Polynomial Regression (Elastic Net) | 2 | degree 2, l1 0.3, l2 0.001 | 702 | 186.6 | 172.2 | 257.1 | 0.9830 | 8.12 | 1.57 |
| **Polynomial Regression (Elastic Net)** | **3** | **degree 3, l1 1, l2 0** | **9,138** | **168.2** | **153.3** | **232.7** | **0.9861** | **7.02** | **96.44** |
| PCA + Polynomial Regression (Elastic Net) [27 comp.] | 1 | PCA 0.99 var, degree 1, l1 3, l2 0.001 | 27 | 289.2 | 294.8 | 441.1 | 0.9501 | 14.43 | 0.08 |
| PCA + Polynomial Regression (Elastic Net) [32 comp.] | 2 | PCA 0.999 var, degree 2, l1 1, l2 0.001 | 560 | 196.9 | 180.2 | 269.2 | 0.9814 | 8.44 | 1.11 |
| **PCA + Polynomial Regression (Elastic Net) [32 comp.]** | **3** | **PCA 0.999 var, degree 3, l1 1, l2 0.01** | **6,544** | **173.5** | **158.1** | **241.3** | **0.9851** | **7.60** | **30.16** |
