# Traffic Volume Prediction — Metro Interstate I-94

ML course project (IIIT-Bangalore, Sem 5, Topic 4: Traffic Prediction).
Goal: forecast **next-hour traffic volume** on westbound I-94 (Minneapolis–St Paul) from past traffic, calendar and weather information, benchmark PCA / Decision Tree / Random Forest / Boosting models, analyse results, and serve predictions through a UI.

## Team: NoTraffic

| Name | Roll No. |
|---|---|
| Siddharth Brijesh Tripathi | IMT2024011 |
| Devaang Rastogi | BT2024031 |
| Divyanshu Ghosh | IMT2024068 |
| Romir Gupta | BT2024195 |
| Sushmit Biswas | BT2024038 |

## Dataset
- **Metro Interstate Traffic Volume** — UCI Machine Learning Repository, ID 492
  https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- Original source: Minnesota DoT (MnDOT) ATR station 301, westbound I-94; hourly, 2012–2018, with weather and holiday features. Donated by John Hogue. License: CC BY 4.0.
- Download: `python -m src.data` (uses `ucimlrepo`, saves to `data/raw/metro_interstate.csv`).

## Repository layout
```
data/raw/         original downloaded data (not committed)
data/processed/   cleaned + feature datasets
notebooks/        EDA, modelling and analysis notebooks
src/              reusable code (config, data loading, features, models)
models/           saved trained models
app/              Streamlit UI
docs/             Obsidian vault: decisions, dataset notes, roadmap, viva prep
```

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
```

## Reproducing experiments
_To be filled in as the pipeline is built (see `docs/Project/Roadmap.md`)._

## Documentation
Open the `docs/` folder as a vault in Obsidian and start from `Home.md`.
