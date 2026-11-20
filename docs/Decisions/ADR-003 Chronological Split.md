---
tags: [decision]
status: proposed
date: 2026-11-20
---
# ADR-003 Chronological Split

## Context
Random splits leak future information into training. See [[Chronological Split]].

## Decision
- **Train:** 2012-10 → 2016-12
- **Validation:** 2017 (hyperparameter tuning only)
- **Test:** 2018 (touched once, for the final table)

Boundaries live in `src/config.py`.

## Consequences
- Never shuffle. Tune only on validation.
- The 2014–15 gap sits inside train, so drop rows whose lag windows cross it.
- Optional: time-series cross-validation (`TimeSeriesSplit`) on train for robustness.

## Related
[[Decision Log]] · [[Data Leakage]]
