---
tags: [decision, model, target]
status: proposed
date: 2026-11-24
---
# ADR-012 Target Form: predict the change from the last hour

Implemented in `src/models.py` (`ChangeFromLastHour`), checked by `tests/test_models.py`. Evidence: `notebooks/02_decision_tree.ipynb` §4 and [[ADR-011 Decision Tree]].

## Context
[[ADR-002 Target and Horizon]] fixes *what* every model is scored on: `traffic_volume` at the next hour. It doesn't fix what a model *learns internally*. A regression tree's leaves store constant values. If they store traffic levels, the forecast can only take `n_leaves` values, and a ramp like 1,000 → 5,500 veh/h between 05:00 and 08:00 has to be spread over many leaves.

## Options considered
1. **Level** (`y`): the plain approach.
2. **Change from the last hour** (`y − lag_1`), forecast = `lag_1 + change`.
3. **Change from the same hour last week** (`y − lag_168`).
4. **Log of the level** (`log1p(y)`).
5. **Ratio to last week** (`y / lag_168`).
6. **Residual from the hour × weekday mean** fitted on train.

## Decision
Treat the target form as a **hyperparameter**, tuned on validation like any other. For the decision tree, **option 2 (change from the last hour)** wins clearly:

| Target form | Best val MAE (decision tree) |
|---|---|
| **Change from `lag_1`** | **167.2** |
| Log level | 187.3 |
| Level | 189.4 |
| Residual from hour × dow mean | 201.5 |
| Change from `lag_168` | 208.0 |
| Ratio to `lag_168` | 213.7 |

It wins at every depth and in every error segment (peak, off-peak, weekday, weekend, holiday), with fewer leaves.

## Why it works
- Each leaf now stores a *rule of change*, such as "weekday, 05–07 h → about +1,700". The forecast `lag_1 + change` takes thousands of distinct values (6,246 on test from 452 leaves), not a few hundred fixed steps.
- The clock explains the change well (the rush hour always ramps up at the same time), while the level depends on the day. The tree spends its splits on the part that is predictable.

## Why it isn't leakage or a different target
- `lag_1` is traffic at T−1, already a feature, available at prediction time.
- The model's output is still `traffic_volume` at T, and it's scored with the same metrics on the same rows. Baselines and other models are compared on exactly the same thing.
- Predictions are clipped at 0.

## Consequences
- `ChangeFromLastHour` wraps any sklearn regressor. **Random Forest and boosting notebooks should include `target_form ∈ {level, change}` in their grids** and keep whichever wins on validation. Boosting may gain less: summing many trees already gives smooth outputs.
- Saved models are wrappers, so the UI needs `src` importable. The prediction API is unchanged (`model.predict(X)` → veh/h).
- Interpreting the tree: node values are *changes*. Say so in the report and the viva.
- Viva: "Isn't predicting the change just persistence?" No. Persistence predicts a change of 0 and has MAE 588; the tree predicts the expected change and has MAE 153.

## Related
[[Decision Log]] · [[ADR-011 Decision Tree]] · [[ADR-002 Target and Horizon]] · [[ADR-010 Evaluation Protocol]]
