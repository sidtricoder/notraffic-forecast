---
tags: [decision, model]
status: proposed
date: 2026-11-26
---
# ADR-014 Boosting Benchmarks

Notebooks 04 and 05 benchmark AdaBoost.R2 and Gradient Boosting using [[ADR-010 Evaluation Protocol]] and [[ADR-012 Target Form]]. Both use all 36 features and the existing chronological splits.

## Validation selection

Each grid contains eight candidates. AdaBoost.R2 uses linear loss, a learning rate of 0.5, depths 3 and 6, and 25 or 60 trees. Gradient Boosting uses squared-error loss, a learning rate of 0.1, depths 2 and 4, and 50 or 120 trees. Both use a minimum leaf size of 5, seed 42, and evaluate level and change targets. Among candidates within 1% of the lowest validation MAE, prefer fewer trees, then smaller depth.

| Model | Selected trees / depth | Best level MAE | Selected change MAE |
|---|---:|---:|---:|
| AdaBoost.R2 | 25 / 6 | 228.49 | 223.77 |
| Gradient Boosting | 120 / 4 | 170.21 | 164.83 |

## Held-out comparison

Refit on 34,008 train and validation hours. Score the locked configurations on the same 6,503 test hours. MAPE uses actual volume of at least 100 vehicles/hour.

| Model | MAE (veh/h) | RMSE (veh/h) | R² | MAPE (%) |
|---|---:|---:|---:|---:|
| Random Forest | 135.67 | 213.87 | 0.9883 | 5.48 |
| Gradient Boosting | 152.77 | 233.11 | 0.9861 | 6.55 |
| Decision Tree | 153.12 | 237.78 | 0.9855 | 6.36 |
| AdaBoost.R2 | 212.85 | 294.55 | 0.9777 | 10.93 |
| Hour × weekday mean (strongest baseline) | 267.18 | 468.47 | 0.9437 | 11.57 |

Gradient Boosting reduces MAE by 42.8% relative to the strongest baseline. Its MAE is within 0.4 veh/h of the Decision Tree, and the tree has a lower MAPE. AdaBoost reduces baseline MAE by 20.3%. Random Forest retains the lowest error. These rankings describe the tested configurations and this chronological holdout.

The notebooks save the complete validation grids, timestamped test predictions, and consolidated scores under `docs/assets/models/`. Re-running either notebook regenerates the corresponding local model and metadata for the dashboard.
