---
tags: [decision, model]
status: accepted
date: 2026-11-30
---
# ADR-016 Polynomial Features + Elastic Net

Code: `src/poly_enet.py`, registry entry `poly_enet` in `src/models.py`.
Results: `results/poly_enet.json`, `results/benchmark.md`, `docs/assets/models/final_results.csv`.

## Context
A straight-line regression cannot express interactions such as "rush hour only on weekdays". Polynomial features add interactions and curvature by hand. The model uses Elastic Net regularisation with independently tuned L1 and L2 strengths.

## Decision

| Choice | Decision | Why |
|---|---|---|
| Pipeline | `StandardScaler → PolynomialFeatures(d) → StandardScaler → ElasticNet`; degree 1 skips polynomial expansion | Inputs and generated terms are scaled so the regularisation penalty treats terms comparably |
| Penalty | `(1/2n)‖y − Xw‖² + λ₁‖w‖₁ + (λ₂/2)‖w‖²`, mapped to sklearn as `alpha = λ₁ + λ₂`, `l1_ratio = λ₁ / (λ₁ + λ₂)` | λ₁ and λ₂ are tuned independently; λ₂ = 0 is the lasso |
| Degree ceiling | **Degree 1 or 2 only** | Degree 2 captures pairwise interactions while limiting expansion size and compute |
| Grid | degree {1, 2}; λ₁ {100, 30, 10, 3, 1, 0.3}; λ₂ {0, 0.001, 0.01, 0.1}; 48 configurations | Exhaustive grid with the existing penalty ranges |
| Tuning | **Train on 2012–2016 and validate on 2017 only**; no cross-validation | Same chronological holdout protocol as the other models; 2017 is reserved for model selection |
| Selection | Among configurations within 1% of the best 2017 validation MAE, choose the fewest polynomial terms, then the largest λ₁, then the largest λ₂ | Same simplicity rule used elsewhere in the project |
| Final fit | Refit the selected configuration on train + validation (2012–2017), then score the held-out 2018 test period once | Uses the available pre-test data without tuning on test |
| Iterations | Elastic Net coordinate descent, `tol = 1e-4`, up to `FINAL_MAX_ITER = 100,000` | Allows the final model to converge |

## Results

Selected configuration: **degree 2, λ₁ = 0.3, λ₂ = 0.001** (702 polynomial terms before coefficient sparsity).

| Split | Fitting data | MAE | RMSE | R² | MAPE ≥100 |
|---|---|---:|---:|---:|---:|
| Validation (2017) | Train (2012–2016) | 186.6 | 276.9 | 0.9805 | 8.78% |
| Test (2018) | Train + validation (2012–2017) | **172.2** | 257.1 | 0.9830 | 8.12% |

- The search evaluated 48 configurations: two degrees × six L1 values × four L2 values.
- The best raw validation MAE was 185.2; the 1% simplicity rule selected degree 2, λ₁ = 0.3, λ₂ = 0.001 with validation MAE 186.6.
- The test MAE is 172.2 vehicles/hour, 35.5% below the hour × weekday mean baseline (267.2); 95% day-block bootstrap gain interval: [72.8, 118.8] vehicles/hour.
- The selected final fit converged in 3,363 iterations. Fit time was approximately 2.4 seconds.

## Scope and caveats
This decision defines the project’s sole polynomial regression experiment, `poly_enet`. Test data is used only for final evaluation, never for configuration selection.

## Related
[[ADR-010 Evaluation Protocol]] · [[ADR-003 Chronological Split]] · [[Data Leakage]]


## PCA variant (added 2026-11-30)

A separately registered `pca_poly_enet` model is retained for direct comparison. Its pipeline is
`StandardScaler → PCA(99.9% variance) → PolynomialFeatures(degree 1 or 2) → StandardScaler → ElasticNet`.
PCA retains 32 of the 36 input components on the fitting data. Hyperparameters are selected on the 2017
validation year only (48 combinations; no cross-validation), then the selected pipeline is refitted on
2012–2017 and scored once on the 2018 test period.

Selected configuration: **degree 2, λ₁ = 1.0, λ₂ = 0.001** (560 expanded terms before coefficient sparsity).
Validation MAE: **196.9**; test MAE: **180.2**, RMSE **269.2**, R² **0.9814**. This is 8.0 vehicles/hour
worse than the non-PCA polynomial model (test MAE 172.2), although the PCA model's final fit is faster
(about 1.1 s versus 2.4 s in this run).
