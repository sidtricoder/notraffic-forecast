---
tags: [decision, evaluation, benchmarking]
status: proposed
date: 2026-11-24
---
# ADR-010 Evaluation Protocol (all models)

Implemented in `src/evaluate.py`, checked by `tests/test_evaluate.py`. First used in `notebooks/02_decision_tree.ipynb`.

## Context
The brief requires every model to use the **same target, splits and metrics**, and a consolidated results table that shows where models beat the baselines ([[Brief & Marking Scheme]] §3.2). Each model gets its own notebook, so the protocol has to live in shared code, not be copied into each notebook.

## Decisions

### Data
All models load `load_split("train" | "val" | "test")`: the same 36 features and rows ([[ADR-009 Feature Set]]), never shuffled ([[ADR-003 Chronological Split]]).

### Metrics
| Metric | Role | Note |
|---|---|---|
| **MAE** (veh/h) | **Primary**: model selection and ranking | Same units as the target, easy to explain, not dominated by a few huge errors |
| RMSE (veh/h) | Secondary | Punishes large misses (e.g. missed rush-hour peaks) more |
| R² | Secondary | Share of variance explained |
| MAPE (%) | Secondary | Only on hours with **actual ≥ 100 veh/h** (`MAPE_MIN_ACTUAL`). Night hours with ~20–200 vehicles would otherwise blow the percentage up |

### Baselines every model must beat
1. **Persistence:** next hour = this hour (`lag_1`).
2. **Seasonal naive:** same hour last week (`lag_168`). Correlation 0.946 with the target, so a strong baseline.
3. **Hour × weekday mean:** average training traffic for that (hour, dow). It's fitted on the same data as the model it is compared with: train for validation rows, train + val for test rows.

### Tuning and selection
- Hyperparameters are tuned on **validation (2017) only**. Each configuration is fitted on train and scored on validation.
- **Selection rule:** among configurations within **1%** of the best validation MAE, take the **simplest** (for trees, fewest leaves). Like the one-standard-error rule, it prefers a model that is as good in practice and less likely to have fitted 2017 noise.
- The target form (level, or change from the last hour) is a hyperparameter like any other ([[ADR-012 Target Form]]).
- Optional sanity check: expanding-window `TimeSeriesSplit` inside train for the top configurations.

### Final fit and test
- The chosen configuration is **refitted on train + val**, then **test (2018) is scored once**.
- Two rows go into the table per model: `val` (fitted on train, used for selection) and `test` (fitted on train + val).
- Nothing seen on test may change a hyperparameter.

### Outputs
- `docs/assets/models/results.csv`: one row per (model, split), upserted by each notebook (`save_results`). This becomes the consolidated table.
- `docs/assets/models/predictions/<model>_test.csv`: test predictions for cross-model error analysis (E).
- `models/<model>.joblib` + `<model>.json` (params, feature order, metrics) for the UI. `models/` is git-ignored.

### Error segments (analysis E)
Peak = **weekday, non-holiday, 06–09 h and 15–18 h** (rush hours from [[EDA Findings]]). Day type = weekday / weekend / holiday. Both are in `ev.error_by_segment`.

## Options considered
- **RMSE as primary:** common, but a few missed peaks or sensor faults would dominate the choice. Kept as secondary.
- **Plain MAPE:** misleading at night. Rejected in favour of thresholded MAPE.
- **Keep the train-only model for test:** simpler, but throws away 2017, the most recent and most relevant year. Refit is standard in forecasting. The cost is that the test model isn't exactly the one scored on validation, so we report both rows.
- **Cross-validation instead of a validation year:** `TimeSeriesSplit` on train is uneven because of the 2014–15 gap. Kept as an optional check, not the selection method.
- **Best validation score wins outright:** tends to pick the largest model for tiny gains. Rejected for the 1% simplicity rule.

## Consequences
- Random Forest, PCA and boosting notebooks must use `src/evaluate.py` and the same selection rule (with their own "simplicity" measure, e.g. fewer trees or components).
- First use (decision tree, 2026-11-24): the rule picked 365 leaves over 562 for +0.8% validation MAE, and the tree beat the best baseline by 41% on validation and 43% on test ([[ADR-011 Decision Tree]]).
- Viva: "Why MAE?", "Why is MAPE thresholded?", "Why refit on train + val?", "How do you know you didn't tune on test?"

## Related
[[Decision Log]] · [[ADR-011 Decision Tree]] · [[Chronological Split]] · [[Data Leakage]]
