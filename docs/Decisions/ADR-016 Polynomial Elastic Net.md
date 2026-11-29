---
tags: [decision, model]
status: proposed
date: 2026-11-29
---
# ADR-016 Polynomial Features + Elastic Net (with and without PCA)

Code: `src/poly_enet.py`, registry entries `poly_enet` and `pca_poly_enet` in `src/models.py`, tests in `tests/test_poly_enet.py`.
Script: `python -m src.train --models poly_enet pca_poly_enet`. Results: `results/benchmark.md`, exported to the dashboard.

## Context
Plain linear regression only ties the hour × dow baseline (test MAE 269.2 vs 267.2, [[ADR-015 PCA Linear Regression]]): it cannot express interactions such as "rush hour only on weekdays". Polynomial features add those interactions and curvature by hand. With up to 9,138 terms, the model needs regularisation, so the regression is an Elastic Net with separate lasso and ridge strengths.

## Decision

| Choice | Decision | Why |
|---|---|---|
| Pipeline | `StandardScaler → [PCA] → PolynomialFeatures(d) → StandardScaler → ElasticNet` (degree 1 skips the expansion) | First scaler: PCA needs it, and centred inputs keep x, x², x³ less collinear and numerically small. Second scaler: the penalty treats every coefficient alike, so every term must be on the same scale |
| Penalty | `(1/2n)‖y − Xw‖² + λ₁‖w‖₁ + (λ₂/2)‖w‖²`, mapped to sklearn as `alpha = λ₁ + λ₂`, `l1_ratio = λ₁ / (λ₁ + λ₂)` | λ₁ and λ₂ are tuned independently. λ₂ = 0 is the lasso |
| Grid (exhaustive) | degree {1, 2, 3}; λ₁ {100, 30, 10, 3, 1, 0.3}; λ₂ {0, 0.001, 0.01, 0.1}; PCA variance kept {0.80, 0.90, 0.95, 0.99, 0.999} (`pca_poly_enet` only) | Log spacing. λ₁ ≳ 1,800 zeroes every coefficient. λ₂ = 1 hurt badly in timing tests (degree 3: 171 → 214 val MAE). PCA is set by a variance threshold, not a fixed count |
| Tuning | **5-fold CV on train (2012-16)**, contiguous blocks (`KFold(shuffle=False)`); scalers and PCA refitted in every fold | Requested instead of the validation-year protocol of [[ADR-010 Evaluation Protocol]]. Shuffled folds would leak: row T's `lag_1` is row T−1's target |
| Selection | ADR-010 rule on mean CV MAE: within 1% of the best, take the fewest polynomial terms, then the largest λ₁, then the largest λ₂ | Same rule as every other model, with model size as the simplicity measure |
| Final fit | unchanged: refit on train → val row; refit on train + val → test scored once | Keeps the results table comparable |
| Iterations | coordinate descent stops when the duality gap is below `tol = 1e-4`. Cap: 5,000 passes in CV (`MAX_ITER`), 100,000 in the final refits (`FINAL_MAX_ITER`) | The cap bounds the 360+ CV fits; the slowest fits are the weak-penalty settings that lose anyway. The two final refits run until the tolerance is met |
| Speed | one Gram matrix XᵀX per (PCA setting, degree, fold), shared by all 24 (λ₁, λ₂) fits, warm-started from the largest λ₁ | A plain degree-3 fit took > 8 min; degree 2 went from 130 s to 0.3 s per fit. Tested to give the same predictions as a plain pipeline fit |

## Results (test 2018, scored once, fitted on train + val)

| Model | Chosen setting | CV MAE (± std over folds) | Val MAE | Test MAE | RMSE | R² | Gain vs hour × dow mean [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `poly_enet` | degree 3, λ₁ = 1, λ₂ = 0.001 (9,138 terms) | 198.8 ± 35.8 | 168.7 | **153.6** | 233.2 | 0.986 | 113.6 (42.5%) [90.6, 137.9] |
| `pca_poly_enet` | 99.9% variance → 32 components, degree 3, λ₁ = 1, λ₂ = 0.001 (≈6,300 terms) | 195.6 ± 18.3 | 171.9 | 156.0 | 239.1 | 0.985 | 111.2 (41.6%) [88.9, 135.1] |
| Linear (reference) | — | — | 276.5 | 269.2 | 381.7 | 0.963 | −2.0 [−23.7, 21.8] |
| PCA + Linear | 99% variance → 27 components | — | 287.8 | 293.7 | 440.5 | 0.950 | −26.5 [−48.2, −3.6] |
| Hour × dow mean (best baseline) | — | — | 285.5 | 267.2 | 468.5 | 0.944 | — |

Best mean CV MAE per degree, `poly_enet`: 288 (1), 201 (2), 199 (3).

- **Polynomial terms fix the linear model.** Test MAE drops from 269 to 154, a 42% gain over the best baseline, level with the decision tree (153.1, [[ADR-011 Decision Tree]]). Most of the gain comes from degree 2 (interactions such as hour × day type). Degree 3 adds a little.
- **PCA neither helps nor clearly hurts.** `pca_poly_enet` is 2.4 veh/h worse on test, well inside both bootstrap CIs. More retained variance was better at every degree (degree-3 CV: ≈266 at 80% → ≈195 at 99.9%). The winner sits at the top of the threshold grid, and the next step up (100%) is a pure rotation, which a full polynomial expansion cannot tell apart from `poly_enet`. As with [[ADR-015 PCA Linear Regression]]: dimensionality reduction by variance is not supervised feature selection.
- **PCA made degree 3 more stable across folds** (± 18.3 vs ± 35.8; fold 4: 218 vs 252), fitted 3.7× faster (24 s vs 89 s for the final refit) and gave a smaller model.
- **CV MAE (≈ 196-199) is higher than val or test.** Each CV fit sees only 4/5 of 2012-16 (with the 2014-15 gap), and fold 4 is clearly harder for every setting. The final models see more data.

## Caveats
- `poly_enet`: the winner beat degree 2 (λ₁ = 0.3, λ₂ = 0: 201.3 ± 11.0) by 1.3%, just outside the 1% tie rule, and was much less stable across folds.
- Convergence: some of `poly_enet`'s degree-3 CV fits (λ₁ ≤ 1) reached the 5,000-pass cap with a duality gap about 5× the tolerance, so their CV scores are close to, not exactly at, the optimum for that penalty. Every top `pca_poly_enet` CV setting converged. Both final models converged (`poly_enet`'s test refit after 7,567 passes).
- Polynomial models of degree ≥ 2 have no exact local explanation in the dashboard; it shows "Local explanation unavailable". Degree 1 (with or without PCA) remains exactly explainable.

## Consequences
- The linear family now has a competitive member: a viva answer to "why is linear regression so weak?" is "it can't express interactions; with degree-2/3 terms and an Elastic Net it matches the decision tree".
- Tree models still capture the same interactions with far fewer parameters and exact local explanations.
- Viva: "Why contiguous folds, not shuffled?", "Why scale twice?", "Why does a variance threshold fix the number of components?", "Why did PCA not help?"

## Related
[[Decision Log]] · [[ADR-010 Evaluation Protocol]] · [[ADR-015 PCA Linear Regression]] · [[Data Leakage]]
