---
tags: [decision, model]
status: proposed
date: 2026-11-27
---
# ADR-015 PCA + Linear Regression

Script: `python -m src.train --models linear pca_linear` (registry in `src/models.py`). Protocol: [[ADR-010 Evaluation Protocol]]. Results: `results/benchmark.md`, exported to the dashboard via `src.train.export_dashboard`.

## Context
The rubric gives 1 mark for implementing and benchmarking PCA. PCA is unsupervised: it keeps the directions of largest variance in the 36 features, which need not be the directions that predict next-hour traffic. Pairing it with linear regression makes that trade-off measurable. A plain linear regression on the same scaled features is the reference.

## Decision
**`Pipeline([StandardScaler(), PCA(n_components=0.99), LinearRegression()])`** on all 36 features, level target. Scaler and PCA are fitted inside the pipeline on each fit's training data only (no leakage).

| Choice | Decision | Why |
|---|---|---|
| `n_components` | `0.99` of the variance → **27 components** | Searched `[0.80, 0.90, 0.95, 0.99, 5, 10, 15, 20, 25]` on validation (fit on train). Val MAE: 471.1 (0.80), 470.8 (0.90), 365.8 (0.95), **287.8 (0.99)**, 592.5 (5), 473.1 (10), 471.1 (15), 467.9 (20), 351.6 (25). No other setting is within 1% |
| Scaling | `StandardScaler` before PCA | PCA on raw features would be dominated by the lags (thousands of veh/h) and ignore the 0/1 flags |
| Reference | `linear` = scaler + linear regression, no PCA | Isolates what PCA itself costs or gains |
| Target form | level | With `lag_1` as an input, the change target only shifts the `lag_1` coefficient by 1 for plain linear regression. Not yet tested for the PCA pipeline (see Consequences) |

## Results (test 2018, scored once, fitted on train + val)

| Model | MAE | RMSE | R² | MAPE % | Gain vs hour × dow mean [95% day-block CI] |
|---|---:|---:|---:|---:|---|
| Linear (reference) | 269.2 | 381.7 | 0.963 | 13.6 | −2.0 [−23.7, 21.8] |
| PCA (27 comp.) + Linear | 293.7 | 440.5 | 0.950 | 14.3 | −26.5 [−48.2, −3.6] |
| Hour × dow mean (best baseline) | 267.2 | 468.5 | 0.944 | 11.6 | — |

- **PCA + LR does not beat the best baseline**: its MAE is 9.9% higher and the CI excludes zero. Plain linear regression is level with the baseline on MAE, with lower RMSE (fewer large errors).
- **PCA hurts the linear model.** Dropping the last 1% of variance (9 low-variance directions) costs 24.5 veh/h of MAE, so some predictive signal sits in low-variance directions. Fewer components are much worse (≥ 350 val MAE).
- **Linear vs trees.** Every tree model is far better (RF 135.7). Traffic depends on hour × day-type interactions that a linear model cannot express without hand-made interaction features.
- Cheapest model: fit 0.1 s, 11 KB, ~1.5 ms for one row.

## Explainability
The pipeline is linear in the original features: `f(x) = b + w · x` with `w = (PCA.components_ᵀ · coef) / scaler.scale_` (`src.ui_helpers.linear_effective_weights`). The app uses this for
- global importance: `|w_j × std_j|` = veh/h change for a one-std move in feature j
- local SHAP: contribution `w_j (x_j − mean_j)`, base value = prediction at the training mean. This is the exact SHAP value for a linear model (independent-features background), so `base + Σ contributions` equals the forecast.

## Consequences
- PCA + LR is a negative but informative result for the report: dimensionality reduction by variance is not supervised feature selection.
- PCA is not used in front of the tree models: trees are scale-invariant and choose splits on the raw features; rotating the features would break the clean splits on `hour`, `is_weekend` and the lags.
- Optional: try `ChangeFromLastHour(pca_linear)`, since PCA mixes `lag_1` into components and the level target may be what hurts it.
