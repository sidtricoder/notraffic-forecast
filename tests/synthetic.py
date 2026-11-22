"""Synthetic raw data with the same schema and quirks as UCI 492 (for tests only)."""
import numpy as np
import pandas as pd

WEATHER = ["Clear", "Clouds", "Rain", "Snow", "Mist"]


def synthetic_raw(start="2012-10-02 09:00", end="2018-09-30 23:00", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    h, d = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    base = 3000 + 2500 * np.exp(-((h - 7) ** 2) / 4) + 2700 * np.exp(-((h - 16) ** 2) / 6)
    base = np.where(d >= 5, 0.7 * base, base) * np.where((h < 5), 0.15, 1)
    vol = np.clip(base + rng.normal(0, 200, len(idx)), 0, None).round().astype(int)
    df = pd.DataFrame(
        {
            "holiday": "None",
            "temp": 270 + 15 * np.sin(2 * np.pi * idx.dayofyear / 365) + rng.normal(0, 2, len(idx)),
            "rain_1h": rng.exponential(0.1, len(idx)).round(2),
            "snow_1h": 0.0,
            "clouds_all": rng.integers(0, 100, len(idx)),
            "weather_main": rng.choice(WEATHER, len(idx)),
            "date_time": idx,
            "traffic_volume": vol,
        }
    )
    df["weather_description"] = df["weather_main"].str.lower()
    df.loc[(idx.month == 7) & (idx.day == 4) & (h == 0), "holiday"] = "Independence Day"
    df.loc[(idx.month == 12) & (idx.day == 25) & (h == 0), "holiday"] = "Christmas Day"

    drop = np.zeros(len(idx), bool)
    drop |= (idx >= "2014-08-08 02:00") & (idx <= "2015-06-11 19:00")        # long gap
    drop |= (idx >= "2016-12-31 22:00") & (idx <= "2017-01-01 01:00")        # 4h gap ON a boundary (long)
    drop |= (idx >= "2017-12-31 23:00") & (idx <= "2018-01-01 00:00")        # 2h short gap ON a boundary
    drop |= (idx >= "2016-03-10 10:00") & (idx <= "2016-03-10 11:00")        # 2h short gap inside train
    drop |= (idx >= "2017-05-01 08:00") & (idx <= "2017-05-01 08:00")        # 1h short gap inside val
    drop |= (idx >= "2016-06-01 00:00") & (idx <= "2016-06-03 00:00")        # multi-day gap inside train
    df = df.loc[~drop]
    dups = df.sample(500, random_state=seed).assign(weather_main="Mist", weather_description="mist")
    return pd.concat([df, dups]).sort_values("date_time").reset_index(drop=True)
