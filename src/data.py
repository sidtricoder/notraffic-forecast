"""Download and load the Metro Interstate Traffic Volume dataset (UCI id 492)."""
import pandas as pd

from src.config import DATA_RAW, RAW_CSV, TIME_COL, UCI_ID


def download(force: bool = False) -> pd.DataFrame:
    """Fetch the dataset from UCI and save it to data/raw/ (skips if present)."""
    if RAW_CSV.exists() and not force:
        return load_raw()
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=UCI_ID)
    df = ds.data.original
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {len(df):,} rows to {RAW_CSV}")
    return df


def load_raw() -> pd.DataFrame:
    """Load the raw CSV with parsed timestamps, sorted chronologically."""
    df = pd.read_csv(RAW_CSV)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    return df.sort_values(TIME_COL).reset_index(drop=True)


if __name__ == "__main__":
    download()
