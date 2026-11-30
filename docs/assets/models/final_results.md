# Final results (test, 2018)

All models scored once on the same 6,503 test hours (2018-01-01 → 2018-09-30), fitted on train + val (2012–2017). Built from the saved prediction files by `python -m src.results_table`; no model was refitted.

Gain = MAE of the best baseline (`baseline_hour_dow_mean`, chosen on validation) minus the model's MAE, with a 95% day-block bootstrap interval (1,000 resamples of whole days). "Months won" counts the test months (of 9) in which the model's MAE is below the baseline's. MAPE is computed on hours with at least 100 vehicles. Fit and test-batch times are those recorded when each model was trained.

| # | Model | Family | MAE | RMSE | R² | MAPE % | WAPE % | Gain vs baseline [95% CI] | Gain % | Months won | Fit (s) | Test batch (s) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | Random Forest | Bagging | 135.7 | 213.9 | 0.9883 | 5.48 | 4.08 | +131.5 [+107.6, +157.1] | 49.2 | 9/9 | 6.35 | 1.794 |
| 2 | XGBoost | Boosting | 139.3 | 216.5 | 0.9880 | 5.73 | 4.19 | +127.9 [+104.2, +153.7] | 47.9 | 9/9 | 2.73 | 0.028 |
| 3 | Gradient Boosting | Boosting | 152.8 | 233.1 | 0.9861 | 6.55 | 4.59 | +114.4 [+90.4, +140.1] | 42.8 | 9/9 | 23.90 | 0.006 |
| 4 | Decision Tree | Tree | 153.1 | 237.8 | 0.9855 | 6.36 | 4.60 | +114.1 [+90.6, +139.6] | 42.7 | 9/9 | 0.40 | 0.004 |
| 5 | Polynomial Regression (Elastic Net) | Polynomial | 172.2 | 257.1 | 0.9830 | 8.12 | 5.18 | +95.0 [+72.8, +118.8] | 35.5 | 9/9 | 2.44 | 0.057 |
| 6 | PCA + Polynomial Regression (Elastic Net) | PCA + Polynomial | 180.2 | 269.2 | 0.9814 | 8.44 | 5.42 | +87.0 [+64.9, +111.3] | 32.6 | 9/9 | 1.12 | 0.093 |
| 7 | AdaBoost.R2 | Boosting | 212.9 | 294.6 | 0.9777 | 10.93 | 6.40 | +54.3 [+29.2, +80.9] | 20.3 | 8/9 | 5.56 | 0.014 |
| 8 | Baseline: hour x weekday mean | Baseline | 267.2 | 468.5 | 0.9437 | 11.57 | 8.03 | — | — | — | — | — |
| 9 | Baseline: same hour last week | Baseline | 338.0 | 647.2 | 0.8925 | 13.55 | 10.16 | -70.9 [-107.2, -39.5] | -26.5 | 2/9 | — | — |
| 10 | Baseline: last hour | Baseline | 588.6 | 813.8 | 0.8300 | 26.76 | 17.69 | -321.4 [-356.0, -284.3] | -120.3 | 0/9 | — | — |
