---
tags: [concept, features]
---
# Lag and Rolling Features

- **Lag k:** `y.shift(k)`, the value k hours ago. Useful lags: 1 (momentum), 24 (same hour yesterday), 168 (same hour last week).
- **Rolling:** `y.shift(1).rolling(w).mean()`. The shift makes sure the window ends at t−1.
- **Gaps:** shifting by rows ≠ shifting by time. Reindex to a full hourly index first, so missing hours become NaN instead of silently pairing the wrong hours.
- **Cyclical encoding:** `sin(2π·hour/24)`, `cos(2π·hour/24)`, so 23:00 and 00:00 are close.

Related: [[Data Leakage]] · [[ADR-002 Target and Horizon]]
