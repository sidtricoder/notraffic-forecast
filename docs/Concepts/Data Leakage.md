---
tags: [concept, leakage]
---
# Data Leakage

Using information at training or prediction time that wouldn't be available in reality. It makes test scores look better than real-world performance.

## Where it can happen here
- **Random split:** future hours end up in train. Fix: [[Chronological Split]].
- **Rolling features including the current hour:** use `.shift(1)` before `.rolling()`. See [[Lag and Rolling Features]].
- **Same-hour observed weather:** see [[ADR-004 Weather Leakage Policy]].
- **Fitting scalers or PCA on the full data:** fit on train only (use a sklearn `Pipeline`).
- **Imputing with future values** (e.g. backward fill or centred interpolation across the split boundary).
- **Tuning on the test set:** tune on validation only.
