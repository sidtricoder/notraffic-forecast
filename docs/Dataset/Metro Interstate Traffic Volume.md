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
- [ ] Duplicate timestamps: the same hour appears with several weather descriptions
- [ ] Large gap of ~1 year around 2014–2015, plus scattered missing hours
- [ ] `temp` = 0 K outliers
- [ ] An extreme `rain_1h` value (~9,800 mm)
- [ ] Holiday label only on 00:00, so extend it to the whole day

## Limitations
Single sensor and single direction. See [[ADR-001 Dataset Choice]].

## Related
[[Datasets Considered]] · [[Home]]
