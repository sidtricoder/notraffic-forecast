---
tags: [concept]
---
# Chronological Split

Train on the past, validate on the next period, test on the period after that. Never shuffle. This mimics deployment, where the model only ever predicts the future.

- Our split: [[ADR-003 Chronological Split]]
- `TimeSeriesSplit` (expanding window) for cross-validation inside the training period
- Contrast: `train_test_split(shuffle=True)` leaks neighbouring hours. See [[Data Leakage]].
