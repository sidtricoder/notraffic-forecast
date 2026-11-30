---
tags: [decision]
status: accepted
date: 2026-11-20
---
# ADR-005 Analyses Selected (3 of 6)

## Decision
- **B. Traffic pattern and prediction visualization**: hour/weekday/season patterns, actual vs predicted, peak periods.
- **E. Error analysis**: peak vs off-peak, weekday vs weekend, weather conditions, sudden changes; compare across models.
- **F. Interpretability**: built-in feature importance, permutation importance, SHAP, partial dependence.
- *Backup:* **C. Efficiency** (training time, inference latency, model size). It's cheap on this dataset.

## Why not A or D?
- A works but has no neighbouring-sensor group, and weather gains are likely small.
- D's "change in sensor set" is impossible with one sensor.

Accepted by the team on 2026-11-22.

**Update (2026-11-29):** the backup **C** was also completed, in `notebooks/10_model_efficiency.ipynb`, so the project covers four analyses: B, C, E and F.

## Related
[[Decision Log]] · [[Brief & Marking Scheme]]
