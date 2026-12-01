Best baseline (chosen on validation MAE): `baseline_hour_dow_mean`. Gain = MAE(best baseline) − MAE(model) on test, 95% day-block bootstrap CI.

| Model | Family | Val MAE | Test MAE (± std) | RMSE | R² | MAPE ≥100 (%) | WAPE (%) | Gain vs baseline [95% CI] | Fit (s) | 1-row (ms) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `poly_enet` | Polynomial + Elastic Net | 168.2 | 153.3 | 232.7 | 0.986 | 7.0 | 4.6 | 113.9 (42.6%) [90.7, 138.0] | 80.7 | 1.06 | 0.22 |
| `pca_poly_enet` | PCA | 173.5 | 158.1 | 241.3 | 0.985 | 7.6 | 4.8 | 109.1 (40.8%) [87.3, 132.7] | 37.9 | 1.03 | 0.18 |
| `baseline_hour_dow_mean` | Baseline | 285.5 | 267.2 | 468.5 | 0.944 | 11.6 | 8.0 | — | 0.0 | 0.82 | 0.00 |
| `baseline_seasonal_naive` | Baseline | 302.4 | 338.0 | 647.2 | 0.892 | 13.6 | 10.2 | -70.9 (-26.5%) [-107.2, -39.5] | 0.0 | 0.07 | 0.00 |
| `baseline_persistence` | Baseline | 596.2 | 588.6 | 813.8 | 0.830 | 26.8 | 17.7 | -321.4 (-120.3%) [-356.0, -284.3] | 0.0 | 0.04 | 0.00 |
