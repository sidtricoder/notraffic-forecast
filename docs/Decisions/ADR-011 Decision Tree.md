---
tags: [decision, model]
status: proposed
date: 2026-11-24
---
# ADR-011 Decision Tree

Notebook: `notebooks/02_decision_tree.ipynb` (run on 2026-11-24, outputs saved in the notebook). Protocol: [[ADR-010 Evaluation Protocol]]. Target form: [[ADR-012 Target Form]]. Background: [[Decision Tree]].

## Context
The rubric gives 1 mark for implementing and benchmarking a Decision Tree. It is also the building block of Random Forest and boosting, so its behaviour (overfitting, step-shaped predictions) is the reference point for those models.

## Decision
**`ChangeFromLastHour(DecisionTreeRegressor(max_depth=14, min_samples_leaf=50, criterion="squared_error", random_state=42))`** on all 36 features. The tree predicts how much traffic changes in the next hour, and the forecast is `lag_1 + change`. It's refitted on train + val (452 leaves) and saved as `models/decision_tree.joblib`.

| Choice | Decision | Why |
|---|---|---|
| Estimator | `sklearn.tree.DecisionTreeRegressor`, `criterion="squared_error"` | Standard CART regressor; each leaf predicts a mean. `poisson` and `absolute_error` were tested and were worse (table below) |
| Target form | **change** (`traffic_volume − lag_1`), via `src.models.ChangeFromLastHour` | Validation MAE −12% vs the best level-form tree. See [[ADR-012 Target Form]] |
| Features | All 36, raw (no scaling, no PCA) | Trees split on thresholds, so scaling changes nothing. Dropping groups helped < 1% (within tolerance), and keeping all features keeps the comparison fair |
| Rows | All training rows, including the 18 `suspect_fault` hours and 2,300 imputed targets | Dropping either was no better (table below) |
| Grid | target form {level, change} × `max_depth` {3, 4, 5, 6, 8, 10, 12, 14, 16, 20, None} × `min_samples_leaf` {1, 5, 10, 20, 30, 50, 100, 200}, 176 fits, ~40 s | Depth and leaf size control tree size, i.e. the bias–variance trade-off |
| Selection | Simplest (fewest leaves) within 1% of the best validation MAE | Per ADR-010. Lowest MAE was change / 12 / 20 (167.2, 562 leaves). Selected change / 14 / 50 (168.5, 365 leaves): +0.8% MAE for 35% fewer leaves |
| `random_state` | 42 | Ties between equally good splits are broken randomly; fixing the seed makes runs reproducible |

## Results

### Tuning (validation 2017, fitted on train)
| Model | Val MAE | Leaves |
|---|---|---|
| Unconstrained level tree | 225.1 (train MAE 0) | 25,041 for 25,417 rows |
| Best level-form tree (depth 14, leaf 20) | 189.4 | 870 |
| Best change-form tree (depth 12, leaf 20) | 167.2 | 562 |
| **Selected** (change, depth 14, leaf 50) | **168.5** | **365** |

- Shallow trees underfit badly (depth 3: 419 level / 332 change).
- With leaf size 1, validation MAE bottoms out near depth 10 and then rises (overfitting). With leaf size 50 it flattens from depth 10 onward. So `min_samples_leaf` is what stops the overfitting (see `depth_curve.png`).
- Time-series CV inside train (4 expanding folds) put the top five change-form configurations at 195.7–198.7 MAE, with a fold std of 11–15. They can't be told apart, so the choice isn't fragile. Selected ranks 5th of 5, but only 3 veh/h behind the first.

### Other optimisation ideas (validation, vs the selected tree's 168.5)
| Idea | Val MAE | Change | Verdict |
|---|---|---|---|
| `criterion="poisson"` (level form; changes can be negative) | 198.3 | +17.7% | ❌ |
| `criterion="absolute_error"` (level form) | 212.7 | +26.3% | ❌, and 7× slower to fit |
| `max_features=0.8` (5 seeds) | 172.9 | +2.7% (169.0–179.0) | ❌ Randomness is Random Forest's job. One seed once looked 1.5% better: luck |
| `max_features=0.6` (5 seeds) | 175.4 | +4.1% (171.7–178.5) | ❌ |
| `ccp_alpha` pruning (leaf 5, best alpha 45) | 169.6 | +0.6% | ❌ No better than depth / leaf limits |
| Drop weather (20 features) | 168.6 | +0.1% | ❌ |
| Drop rolling (30 features) | 168.2 | −0.2% | ❌ Within tolerance |
| Drop weather + rolling (14 features) | 167.7 | −0.5% | ❌ Within tolerance; breaks "same features for every model" |
| Drop the 18 `suspect_fault` rows | 168.9 | +0.3% | ❌ |
| Drop the 2,300 imputed-target rows | 170.2 | +1.0% | ❌ |

Also tried in exploration (not in the notebook): the target as change from `lag_168` (best val MAE 208), log of volume (187), ratio to `lag_168` (214) and residual from the hour × dow mean (202). All were worse than predicting the change from `lag_1`.

### Test (2018, scored once, fitted on train + val)
| Model | MAE | RMSE | R² | MAPE % |
|---|---|---|---|---|
| **Decision tree** | **153.1** | **237.8** | **0.985** | **6.36** |
| Baseline: hour × dow mean | 267.2 | 468.5 | 0.944 | 11.57 |
| Baseline: same hour last week | 338.0 | 647.2 | 0.892 | 13.55 |
| Baseline: last hour | 588.6 | 813.8 | 0.830 | 26.76 |

- **42.7% lower MAE than the best baseline** (41.0% on validation), so the gain is consistent across years.
- Before optimisation (level form, depth 12, leaf 20) the test MAE was 179.3, so optimising gained 15%.
- Test is lower than validation (153 vs 168). The refit on train + val includes 2017, the year next to 2018.

### Error analysis (test)
| Segment | Tree MAE | Last-hour baseline MAE | Rows |
|---|---|---|---|
| Peak (weekday 06–09, 15–18 h) | 217.7 | 981.1 | 1,501 |
| Off-peak | 133.7 | 470.9 | 5,002 |
| Weekday / weekend / holiday | 153.4 / 149.9 / 182.2 | 669.1 / 408.2 / 396.2 | 4,504 / 1,832 / 167 |

- The worst hours are the **evening decline (21–23 h, MAE 225–268)** and the starts of rush hour (07 h, 16 h). Those are the hours where traffic changes fastest.
- Holidays are the hardest day type: only ~53 holiday days are in the training data.
- Worst week, ending 2018-01-21 (MAE 207): the forecast trails sudden drops by one hour, because the tree only sees a drop once it shows up in `lag_1`. This is a limit of next-hour forecasting from past traffic, not something tuning can fix.

### Interpretability
- The **top split is `hour_sin > 0.92`, i.e. 05:00–07:00**. On weekdays (`dow ≤ 4`) that branch predicts traffic **+1,700 veh/h** above the last hour: the morning ramp. The tree has learned the daily cycle as a set of expected changes.
- Impurity importance (for the *change*): `hour_sin` 0.42, `hour` 0.26, `dow` 0.07, `lag_1` 0.06, `roll_std_6` 0.05.
- Permutation importance (for the full forecast, test MAE increase): `lag_1` +1,910, `hour` +410, `hour_sin` +180. By group: lags +2,047, calendar +724, rolling +106, weather +2.
- All plausible: the clock decides the direction and size of the change, and the last hour sets the level. Weather barely matters at a one-hour horizon, matching [[EDA Findings]].

### Efficiency
Fit 0.36 s on 34,008 rows · single prediction 0.6 ms · batch 0.5 µs per row · 903 nodes, 452 leaves, depth 14 · 66 KB on disk.

## Consequences
- Outputs (in the repo): `docs/assets/models/results.csv` rows, `docs/assets/models/predictions/decision_tree_test.csv`, and figures plus `tuning_grid.csv` / `optimisation_experiments.csv` in `docs/assets/models/decision_tree/`.
- `models/decision_tree.joblib` is git-ignored. It's a `ChangeFromLastHour` object, so the UI must be able to `import src` before `joblib.load`. Its `.json` has the feature order.
- Random Forest and boosting should also try `target_form` in their grids ([[ADR-012 Target Form]]).
- Viva: "Why predict the change rather than the level?", "What does the top split mean?", "Why is `min_samples_leaf` more important than `max_depth` here?", "Why did random feature subsets hurt a single tree but help a forest?", "Why does the model lag sudden drops?"

## Related
[[Decision Log]] · [[ADR-010 Evaluation Protocol]] · [[ADR-012 Target Form]] · [[ADR-009 Feature Set]] · [[Decision Tree]]
