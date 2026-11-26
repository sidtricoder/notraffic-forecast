---
tags: [viva]
---
# Viva Questions

## Data
- Where does the data come from? What is ATR 301? Units of the target?
- What quality issues did you find, and how did you handle each one? Why?
- Why this dataset over the alternatives? → [[ADR-001 Dataset Choice]]

## Leakage and validation
- How did you prevent leakage? → [[Data Leakage]]
- Why a chronological split instead of a random one? → [[Chronological Split]]
- Is weather available at prediction time? → [[ADR-004 Weather Leakage Policy]]
- Why is `hour` of the target hour allowed but `temp` of the target hour isn't? → [[ADR-009 Feature Set]]
- How do you know no feature uses the target hour? (the scramble-the-future test) → [[ADR-009 Feature Set]]
- What happens to an interpolated gap on 2016-12-31? → boundary guard, [[ADR-009 Feature Set]]

## Models
- How do bagging (Random Forest) and boosting differ?
- AdaBoost vs Gradient Boosting vs XGBoost vs LightGBM vs CatBoost?
- How is PCA used here, and does it help tree models? Why or why not?
- Why don't tree models need feature scaling?
- What are the baselines, and did the models beat them? → [[ADR-010 Evaluation Protocol]]
- How does a regression tree choose a split? Why does an unconstrained tree overfit? → [[Decision Tree]]
- What do `max_depth` and `min_samples_leaf` control? How did you choose them? → [[ADR-011 Decision Tree]]
- Why is a tree's forecast a step function, and why can't it extrapolate?
- Why does the tree predict the *change* from the last hour? Isn't that just persistence? → [[ADR-012 Target Form]]
- How does Random Forest reduce variance vs a single Decision Tree? Why does `max_features=0.33` help a forest? What is OOB error? → [[ADR-013 Random Forest]]
- What does the top split (`hour_sin > 0.92`) mean? Why does the model trail sudden drops by an hour? → [[ADR-011 Decision Tree]]
- Why refit on train + val before testing? How do you know you never tuned on test?

## Metrics and results
- MAE vs RMSE vs MAPE: when does each mislead? (MAPE when traffic is near zero at night, so ours skips hours < 100 veh/h) → [[ADR-010 Evaluation Protocol]]
- Where does the model fail most? Why?

## Implementation
- How does the UI get its predictions? What did *you* contribute?
