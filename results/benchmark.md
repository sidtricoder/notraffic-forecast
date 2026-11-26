Best baseline (chosen on validation MAE): `baseline_hour_dow_mean`. Gain = MAE(best baseline) − MAE(model) on test, 95% day-block bootstrap CI.

| Model | Family | Val MAE | Test MAE (± std) | RMSE | R² | MAPE ≥100 (%) | WAPE (%) | Gain vs baseline [95% CI] | Fit (s) | 1-row (ms) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_hour_dow_mean` | Baseline | 285.5 | 267.2 | 468.5 | 0.944 | 11.6 | 8.0 | — | 0.0 | 0.82 | 0.00 |
| `linear` | Linear (PCA reference) | 276.5 | 269.2 | 381.7 | 0.963 | 13.6 | 8.1 | -2.0 (-0.8%) [-23.7, 21.8] | 0.1 | 2.40 | 0.00 |
| `pca_linear` | PCA | 287.8 | 293.7 | 440.5 | 0.950 | 14.3 | 8.8 | -26.5 (-9.9%) [-48.2, -3.6] | 0.1 | 1.47 | 0.01 |
| `baseline_same_hour_last_week` | Baseline | 302.4 | 338.0 | 647.2 | 0.892 | 13.6 | 10.2 | -70.9 (-26.5%) [-107.2, -39.5] | 0.0 | 0.07 | 0.00 |
| `baseline_last_hour` | Baseline | 596.2 | 588.6 | 813.8 | 0.830 | 26.8 | 17.7 | -321.4 (-120.3%) [-356.0, -284.3] | 0.0 | 0.04 | 0.00 |
