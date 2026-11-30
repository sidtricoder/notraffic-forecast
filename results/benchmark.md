Complete consolidated benchmark sourced from `docs/assets/models/final_results.csv` and the saved dashboard metrics.

| Model | Family | Val MAE | Test MAE | RMSE | R² | MAPE (%) | WAPE (%) | Gain vs baseline [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `random_forest` | Bagging | 149.1 | 135.7 | 213.9 | 0.9883 | 5.48 | 4.08 | +131.5 [+107.6, +157.1] |
| `xgboost` | Boosting | 151.4 | 139.3 | 216.5 | 0.9880 | 5.73 | 4.19 | +127.9 [+104.2, +153.7] |
| `gradient_boosting` | Boosting | 164.8 | 152.8 | 233.1 | 0.9861 | 6.55 | 4.59 | +114.4 [+90.4, +140.1] |
| `decision_tree` | Tree | 168.5 | 153.1 | 237.8 | 0.9855 | 6.36 | 4.60 | +114.1 [+90.6, +139.6] |
| `poly_enet` | Polynomial | 186.6 | 172.2 | 257.1 | 0.9830 | 8.12 | 5.18 | +95.0 [+72.8, +118.8] |
| `pca_poly_enet` | PCA + Polynomial | 196.9 | 180.2 | 269.2 | 0.9814 | 8.44 | 5.42 | +87.0 [+64.9, +111.3] |
| `adaboost` | Boosting | 223.8 | 212.9 | 294.6 | 0.9777 | 10.93 | 6.40 | +54.3 [+29.2, +80.9] |
| `baseline_hour_dow_mean` | Baseline | 285.5 | 267.2 | 468.5 | 0.9437 | 11.57 | 8.03 | — |
| `baseline_seasonal_naive` | Baseline | 302.4 | 338.0 | 647.2 | 0.8925 | 13.55 | 10.16 | -70.9 [-107.2, -39.5] |
| `baseline_persistence` | Baseline | 596.2 | 588.6 | 813.8 | 0.8300 | 26.76 | 17.69 | -321.4 [-356.0, -284.3] |
