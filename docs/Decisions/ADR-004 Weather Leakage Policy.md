---
tags: [decision, leakage]
status: accepted
date: 2026-11-20
---
# ADR-004 Weather Leakage Policy

## Context
Weather columns are **observed** values for the same hour as the traffic. At prediction time (hour t, predicting t+1), the weather at t+1 is unknown, and only a forecast would exist.

## Options considered
1. Use weather at t (previous-hour weather): strictly realistic.
2. Use weather at t+1 and call it a "perfect forecast": optimistic, must be stated clearly.
3. Report both: shows the value of weather forecasts (good for ablation A).

## Decision
Default to **option 1**. Optionally report option 2 as an upper bound.

## Consequences
Likely viva question: "Is your weather feature available at prediction time?"

Accepted by the team on 2026-11-22.

## Related
[[Data Leakage]] · [[Decision Log]]
