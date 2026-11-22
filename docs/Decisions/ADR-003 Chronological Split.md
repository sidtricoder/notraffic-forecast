---
tags: [decision]
status: accepted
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
- The 2014–15 gap sits inside train, so drop rows whose lag windows cross it. Implemented in `src/split.py`, see [[ADR-009 Feature Set]].
- Optional: time-series cross-validation (`TimeSeriesSplit`) on train for robustness.

Accepted by the team on 2026-11-22.

## Related
[[Decision Log]] · [[Data Leakage]]
