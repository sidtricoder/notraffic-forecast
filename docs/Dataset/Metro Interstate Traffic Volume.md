---
tags: [dataset]
source: https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
---
# Metro Interstate Traffic Volume

- **Link:** https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- **Original source:** MnDOT ATR station 301, westbound I-94, roughly midway between Minneapolis and St Paul, MN
- **Donor:** John Hogue (UCI, 2019) · **License:** CC BY 4.0
- **Size:** 48,204 rows, ~400 KB · **Frequency:** hourly · **Span:** 2012-10 → 2018-09
- **Load:** `python -m src.data` (or `fetch_ucirepo(id=492)`)

## Columns
| Column | Type | Notes |
|---|---|---|
| `holiday` | categorical | US national and regional holidays (marked on the midnight hour only, to verify) |
| `temp` | float | Kelvin |
| `rain_1h` | float | mm of rain in the hour |
| `snow_1h` | float | mm of snow in the hour |
| `clouds_all` | int | % cloud cover |
| `weather_main` | categorical | short description |
| `weather_description` | categorical | long description |
| `date_time` | datetime | local CST hour |
| `traffic_volume` | int | 🎯 **target**, vehicles/hour |

## Known quirks (verify in EDA)
- [x] Duplicate timestamps: **7,629** extra rows, 0 traffic conflicts
- [x] Gap 2014-08-08 → 2015-06-11 (7,386 h); 11,976 missing hours in total
- [x] `temp` = 0 K: **10** rows
- [x] `rain_1h` = **9,831 mm**: 1 row (2016-07-11)
- [x] Holiday label only on 00:00 (61 labels), spread to whole days
- [x] *New:* 18 near-zero daytime hours (suspected faults)

Handled in [[ADR-008 Cleaning Strategy]]. Findings: [[EDA Findings]].

## Limitations
Single sensor and single direction. See [[ADR-001 Dataset Choice]].

## Related
[[Datasets Considered]] · [[Home]]
