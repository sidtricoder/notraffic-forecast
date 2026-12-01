---
tags: [decision, model]
status: proposed
date: 2026-11-29
revised: 2026-12-01
---
# ADR-016 Polynomial Features + Elastic Net (with and without PCA)

Code: `src/poly_enet.py`, registry entries `poly_enet` and `pca_poly_enet` in `src/models.py`, tests in `tests/test_poly_enet.py`.
Script: `python -m src.train --models poly_enet pca_poly_enet`. Results: `results/benchmark.md`, exported to the dashboard.

## Context
The rubric gives 1 mark for implementing and benchmarking PCA. A straight-line regression cannot express interactions such as "rush hour only on weekdays" (degree 1 in the grid below scores a validation MAE of 277, worse than the hour × dow baseline). Polynomial features add those interactions and curvature by hand. With up to 9,138 terms, the model needs regularisation, so the regression is an Elastic Net with separate lasso and ridge strengths.

## Decision

| Choice | Decision | Why |
|---|---|---|
| Pipeline | `StandardScaler → [PCA] → PolynomialFeatures(d) → StandardScaler → ElasticNet` (degree 1 skips the expansion) | First scaler: PCA needs it, and centred inputs keep x, x², x³ less collinear and numerically small. Second scaler: the penalty treats every coefficient alike, so every term must be on the same scale |
| Penalty | `(1/2n)‖y − Xw‖² + λ₁‖w‖₁ + (λ₂/2)‖w‖²`, mapped to sklearn as `alpha = λ₁ + λ₂`, `l1_ratio = λ₁ / (λ₁ + λ₂)` | λ₁ and λ₂ are tuned independently. λ₂ = 0 is the lasso |
| Grid (exhaustive) | degree {1, 2, 3}; λ₁ {100, 30, 10, 3, 1, 0.3}; λ₂ {0, 0.001, 0.01, 0.1}; PCA variance kept {0.80, 0.90, 0.95, 0.99, 0.999} (`pca_poly_enet` only) | Log spacing. λ₁ ≳ 1,800 zeroes every coefficient. λ₂ = 1 hurt badly in timing tests (degree 3: 171 → 214 val MAE). PCA is set by a variance threshold, not a fixed count |
| Tuning | **Every setting fitted on train (2012-16) and scored once on validation (2017)** (`poly_enet.val_tune`); scalers and PCA fitted on train only | The same protocol as every other model ([[ADR-010 Evaluation Protocol]]), so all seven models are tuned the same way |
| Selection | ADR-010 rule on validation MAE: within 1% of the best, take the fewest polynomial terms, then the largest λ₁, then the largest λ₂ | Same rule as every other model, with model size as the simplicity measure |
| Final fit | refit on train → val row; refit on train + val → test scored once | Keeps the results table comparable |
| Iterations | coordinate descent stops when the duality gap is below `tol = 1e-4`. Cap: 5,000 passes while tuning (`MAX_ITER`), 100,000 in the final refits (`FINAL_MAX_ITER`) | The cap bounds the 432 tuning fits; the slowest fits are the weak-penalty settings that lose anyway. The two final refits run until the tolerance is met |
| Speed | one Gram matrix XᵀX per (PCA setting, degree), shared by all 24 (λ₁, λ₂) fits, warm-started from the largest λ₁ | A plain degree-3 fit took > 8 min; degree 2 went from 130 s to 0.3 s per fit. Tested to give the same predictions as a plain pipeline fit |

## Results (test 2018, scored once, fitted on train + val)

| Model | Chosen setting | Val MAE | Test MAE | RMSE | R² | Gain vs hour × dow mean [95% CI] |
|---|---|---:|---:|---:|---:|---|
| `poly_enet` | degree 3, λ₁ = 1, λ₂ = 0 (9,138 terms, 759 non-zero) | 168.2 | **153.3** | 232.7 | 0.986 | 113.9 (42.6%) [90.7, 138.0] |
| `pca_poly_enet` | 99.9% variance → 32 components, degree 3, λ₁ = 1, λ₂ = 0.01 (6,544 terms, 1,620 non-zero) | 173.5 | 158.1 | 241.3 | 0.985 | 109.1 (40.8%) [87.3, 132.7] |
| Hour × dow mean (best baseline) | — | 285.5 | 267.2 | 468.5 | 0.944 | — |

Best setting of each degree (same selection rule), `poly_enet`: validation MAE 277 (1), 187 (2), 168 (3); test MAE 277.5, 172.2, 153.3.

- **Polynomial terms make a regression competitive.** Test MAE 153.3, a 42.6% gain over the best baseline, statistically tied with the decision tree (153.1, difference 0.2, paired day-block bootstrap [−3.6, 4.2], [[ADR-011 Decision Tree]]). Most of the gain comes from degree 2 (interactions such as hour × day type). Degree 3 adds a little more.
- **PCA does not help.** `pca_poly_enet` is 4.8 veh/h worse on test; a paired day-block bootstrap puts it at [2.5, 7.3], so it is a real difference. At degrees 2 and 3, more retained variance was better (degree-3 validation MAE: 248 at 80% → 172 at 99.9%). The winner sits at the top of the threshold grid, and the next step up (100%) is a pure rotation, which a full polynomial expansion cannot tell apart from `poly_enet`. Dimensionality reduction by variance is not supervised feature selection.
- **PCA made the final fit about 2× faster** and the saved model smaller, because the degree-3 expansion has 6,544 instead of 9,138 terms.

## Caveats
- Convergence: 4 of the 72 `poly_enet` tuning fits and 7 of the 360 `pca_poly_enet` ones reached the 5,000-pass cap with a duality gap above the tolerance, so their validation scores are close to, not exactly at, the optimum for that penalty. Both final models converged.
- Polynomial models of degree ≥ 2 have no exact local explanation in the dashboard; it shows "Local explanation unavailable". Degree 1 (with or without PCA) remains exactly explainable.

## History
The first version of this decision (2026-11-29) tuned both models by 5-fold cross-validation on train (contiguous, unshuffled folds), unlike every other model. It chose λ₂ = 0.001 for both and reached test MAE 153.6 (`poly_enet`) and 156.0 (`pca_poly_enet`). On 2026-12-01 the polynomial models were moved to the shared validation-year protocol so that all seven models are tuned the same way. The cross-validated models, their predictions and the analysis files built with them are archived in `holdout_validation/cv_original/`; `holdout_validation/comparison.md` compares the two tuning methods (plain model: −0.2 veh/h [−0.5, +0.0] for validation-year tuning; PCA model: +2.1 [+1.3, +3.0]). `poly_enet.cv_tune` is kept in the code for that comparison.

## Consequences
- A viva answer to "why not a plain linear regression?" is "it can't express interactions; with degree-2/3 terms and an Elastic Net it matches the decision tree".
- Tree models still capture the same interactions with far fewer parameters and exact local explanations.
- Viva: "Why scale twice?", "Why does a variance threshold fix the number of components?", "Why did PCA not help?", "Why tune on the validation year rather than by cross-validation?"

## Related
[[Decision Log]] · [[ADR-010 Evaluation Protocol]] · [[Data Leakage]]
