---
tags: [decision]
status: accepted
date: 2026-11-20
---
# ADR-002 Target and Horizon

## Context
The brief requires all models to use the **same target and splits**.

## Decision
Target = `traffic_volume` (vehicles/hour) at **t+1 hour**, predicted from information available at time t.

## Options considered
- t+1 hour: simplest, strongest lags, matches real-time use.
- Multi-horizon (t+1, t+3, t+24): richer, but multiplies experiments.
- No-lag regression from weather and calendar only: easier, but ignores the forecasting framing.

## Consequences
- Lag-1 feature will dominate; the "same as last hour" baseline will be strong. Models must beat it.
- Possible extension: also report t+24 to show how performance degrades with horizon.

Accepted by the team on 2026-11-22.

## Related
[[Decision Log]] · [[Lag and Rolling Features]]
