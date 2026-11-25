---
tags: [decision, model]
status: proposed
date: 2026-11-25
---
# ADR-013 Random Forest

Notebook: `notebooks/03_random_forest.ipynb` (run on 2026-11-25). Protocol: [[ADR-010 Evaluation Protocol]]. Target form: [[ADR-012 Target Form]]. Builds on: [[Decision Tree]] / [[ADR-011 Decision Tree]].

## Context
The rubric gives 1 mark for implementing and benchmarking Random Forest. A single Decision Tree either overfits (`train MAE = 0`, `val MAE = 225.1` unconstrained) or produces step-shaped predictions (`val MAE = 168.5`, `test MAE = 153.1`). Random Forest reduces variance by training many trees on bootstrap samples (**bagging**) and random feature subsets (`max_features < 1.0`), then averaging their predictions.

## Decision
**`ChangeFromLastHour(RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=5, max_features=0.33, random_state=42, n_jobs=-1))`** on all 36 features. Refitted on `train + val` (34,008 rows) and saved locally as `models/random_forest.joblib` + `models/random_forest.json`.

| Choice | Decision | Why |
|---|---|---|
| Target form | **change** (`traffic_volume − lag_1`) via `src.models.ChangeFromLastHour` | Beats level-form RF (`149.77` vs `151.22` at 50 trees) and keeps the target protocol uniform |
| `max_depth`, `min_samples_leaf`, `max_features` | `18`, `5`, `0.33` | Selected via `ev.select_config` (simplest within 1% of the lowest 50-tree val MAE `148.74`). Smaller `max_features=0.33` (~12 of 36 features per split) decorrelates trees and speeds up fitting |
| `n_estimators` | `100` | Swept `[25, 50, 100, 150, 200]`: val MAE improves from `151.18` (25) → `149.77` (50) → `149.08` (100) → `148.89` (150). `100` is within 0.5% of 150 while keeping model size and latency smaller |
| Scaling / features | All 36 raw features | Tree splits are scale-invariant |

## Results

### Bagging vs Single Tree (level form, validation 2017)
- Unconstrained single tree: `train MAE = 0.00`, `val MAE = 225.14`
- Unconstrained 100-tree Random Forest (`max_features=0.5`): `train MAE = 59.67`, `val MAE = 153.09` (−32% val error just from averaging)

### Test (2018, scored once, fitted on train + val)
| Model | MAE | RMSE | R² | MAPE % |
|---|---|---|---|---|
| **Random Forest** | **135.67** | **213.87** | **0.988** | **5.48** |
| Decision Tree | 153.12 | 237.78 | 0.985 | 6.36 |
| Baseline: hour × dow mean | 267.18 | 468.47 | 0.944 | 11.57 |
| Baseline: same hour last week | 338.04 | 647.19 | 0.892 | 13.55 |
| Baseline: last hour | 588.61 | 813.81 | 0.830 | 26.76 |

- **49.2% lower MAE than the best baseline** (47.8% on validation) and **11.4% lower MAE than the single Decision Tree**.

### Error analysis (test, Analysis E)
| Segment | RF MAE | Decision Tree MAE | Persistence MAE | Rows |
|---|---|---|---|---|
| Peak (weekday 06–09, 15–18 h) | **190.8** | 217.7 | 981.1 | 1,501 |
| Off-peak | **119.1** | 133.7 | 470.9 | 5,002 |
| Weekday / weekend / holiday | **134.7 / 136.5 / 152.6** | 153.4 / 149.9 / 182.2 | 669.1 / 408.2 / 396.2 | 4,504 / 1,832 / 167 |

Random Forest improves every single segment, with the biggest drop on **holidays** (`182.2 → 152.6`) and **rush-hour peaks** (`217.7 → 190.8`).

### Interpretability & Efficiency (Analyses F & C)
- **Impurity importance (for change):** `calendar` 0.467, `lags` 0.278, `rolling` 0.248, `weather` 0.007.
- **Permutation importance (for full forecast, test MAE increase):** `lags` +2,124.3, `calendar` +427.4, `rolling` +139.5, `weather` +2.7.
- **Efficiency:** fit `6.35 s` on 34,008 rows · test batch `1.79 s` (`276 µs/row`) · 100 trees (`536,312` nodes) · `37.7 MB` on disk (`~570×` larger than the single tree's `66 KB`, illustrating the accuracy-vs-footprint trade-off).

## Consequences
- Outputs committed: `docs/assets/models/results.csv`, `docs/assets/models/predictions/random_forest_test.csv`, and figures/grid in `docs/assets/models/random_forest/`.
- Viva: "How does Random Forest reduce variance compared to a Decision Tree?", "Why does `max_features=0.33` help a forest when `max_features=0.8` hurt a single tree?", "What is OOB error?", "What is the accuracy vs model-size trade-off vs Decision Tree?"

## Related
[[Decision Log]] · [[ADR-010 Evaluation Protocol]] · [[ADR-011 Decision Tree]] · [[ADR-012 Target Form]] · [[Decision Tree]]
