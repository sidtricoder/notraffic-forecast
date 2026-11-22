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
- What are the baselines, and did the models beat them?

## Metrics and results
- MAE vs RMSE vs MAPE: when does each mislead? (MAPE when traffic is near zero at night)
- Where does the model fail most? Why?

## Implementation
- How does the UI get its predictions? What did *you* contribute?
