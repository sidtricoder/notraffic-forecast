---
tags: [dataset]
---
# Datasets Considered

| Dataset | Pros | Cons | Verdict |
|---|---|---|---|
| **Metro Interstate (UCI 492)** | Weather and holidays included, 6 yrs, messy (good EDA), tiny | Single sensor | ✅ **Chosen**, see [[ADR-001 Dataset Choice]] |
| **LargeST (San Diego subset)**, Caltrans PeMS | Many sensors, 5 yrs, metadata with coordinates | Large, needs subsetting, no weather (join needed) | Strong alternative |
| **PEMS04 / PEMS08**, Caltrans PeMS | 307/170 sensors, ready CSVs | Only 2 months, no weather, no coordinates | Rejected: no seasons |
| **UCI Traffic Flow Forecasting (608)** | 36 sensors, ready features | Pre-built features, no timestamps, 2,101 rows, .mat | Rejected: can't do EDA, chronological split, dates, weather or UI |
| **Kaggle "4 junctions"** | Simple | Original source unidentified | Rejected: brief requires citing the original source |

## Links
- LargeST: https://github.com/liuxu77/LargeST
- PEMS0x: https://zenodo.org/records/7816008
- UCI 608: https://archive.ics.uci.edu/dataset/608/traffic+flow+forecasting
