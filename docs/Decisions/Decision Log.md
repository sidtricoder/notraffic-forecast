---
tags: [moc, decision]
---
# Decision Log

| ADR | Decision | Status | Date |
|---|---|---|---|
| [[ADR-001 Dataset Choice]] | Use UCI Metro Interstate Traffic Volume | ✅ Accepted | 2026-11-20 |
| [[ADR-002 Target and Horizon]] | Predict next-hour `traffic_volume` | ✅ Accepted | 2026-11-20 |
| [[ADR-003 Chronological Split]] | Train 2012–16 / Val 2017 / Test 2018 | ✅ Accepted | 2026-11-20 |
| [[ADR-004 Weather Leakage Policy]] | Use previous-hour weather only | ✅ Accepted | 2026-11-20 |
| [[ADR-005 Analyses Selected]] | Analyses B, E, F (C as backup) | ✅ Accepted | 2026-11-20 |
| [[ADR-006 UI with Streamlit]] | Build the UI in Streamlit | 🟡 Proposed | 2026-11-20 |
| [[ADR-007 Docs as Obsidian Vault]] | `docs/` Obsidian vault instead of `reports/` | ✅ Accepted | 2026-11-20 |
| [[ADR-008 Cleaning Strategy]] | Dedupe, reindex hourly, interpolate gaps ≤ 3 h, flag long gaps and faults | ✅ Accepted | 2026-11-20 |
| [[ADR-009 Feature Set]] | 36 features (lags, rolling, calendar, prev-hour weather); leakage-safe row filtering | ✅ Accepted | 2026-11-22 |

**Status key:** 🟡 Proposed (suggested, team to confirm) · ✅ Accepted · ❌ Superseded
