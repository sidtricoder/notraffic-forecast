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
| [[ADR-006 UI with Streamlit]] | Multi-tab Streamlit UI in `app/app.py` (forecast, What-If, benchmark, errors, SHAP) | ✅ Accepted | 2026-11-25 |
| [[ADR-007 Docs as Obsidian Vault]] | `docs/` Obsidian vault instead of `reports/` | ✅ Accepted | 2026-11-20 |
| [[ADR-008 Cleaning Strategy]] | Dedupe, reindex hourly, interpolate gaps ≤ 3 h, flag long gaps and faults | ✅ Accepted | 2026-11-20 |
| [[ADR-009 Feature Set]] | 36 features (lags, rolling, calendar, prev-hour weather); leakage-safe row filtering | ✅ Accepted | 2026-11-22 |
| [[ADR-010 Evaluation Protocol]] | MAE primary (+RMSE, R², MAPE on ≥ 100 veh/h); 3 baselines; tune on val, simplest within 1%; refit on train + val, test once | 🟡 Proposed | 2026-11-24 |
| [[ADR-011 Decision Tree]] | Change-form tree, depth 14, leaf 50, all 36 features. Test MAE 153.1 (−43% vs best baseline) | 🟡 Proposed | 2026-11-24 |
| [[ADR-012 Target Form]] | Target form is tuned; models may learn `traffic_volume − lag_1` and add `lag_1` back (−12% val MAE for the tree) | 🟡 Proposed | 2026-11-24 |
| [[ADR-013 Random Forest]] | Change-form Random Forest (100 trees, depth 18, leaf 5, max_features 0.33). Test MAE 135.7 (−49.2% vs best baseline) | 🟡 Proposed | 2026-11-25 |
| [[ADR-014 Boosting Benchmarks]] | AdaBoost.R2 and Gradient Boosting both select change on validation. Test MAE 212.85 and 152.77 veh/h. | 🟡 Proposed | 2026-11-26 |
| [[ADR-016 Polynomial Elastic Net]] | Scaler → [PCA] → degree-3 polynomial → scaler → Elastic Net, tuned on the 2017 validation year like every other model (revised 2026-12-01; first version used 5-fold CV). Test MAE 153.3 (−42.6% vs best baseline); with PCA (99.9% variance, 32 comp.) 158.1 | 🟡 Proposed | 2026-11-29 |

**Status key:** 🟡 Proposed (suggested, team to confirm) · ✅ Accepted · ❌ Superseded
