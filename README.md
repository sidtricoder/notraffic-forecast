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
1. `python -m src.preprocess`: cleans the raw data into `data/processed/metro_clean.csv`
2. `notebooks/01_eda.ipynb`: EDA (regenerate with `python notebooks/build_eda_nb.py`)
3. `python -m src.split`: builds features (`src/features.py`) and the chronological split, saving `data/processed/{train,val,test}.csv` and `features.json`
4. `python -m pytest tests -q`: leakage and correctness checks for the features, split and evaluation helpers
5. `notebooks/02_decision_tree.ipynb`: Decision Tree tuning (validation), final fit (train + val) and test evaluation (~1 min). Saves `models/decision_tree.joblib` and appends to `docs/assets/models/results.csv`. Shared code: `src/evaluate.py` (metrics, baselines, results table) and `src/models.py` (`ChangeFromLastHour` target wrapper)
6. `notebooks/03_random_forest.ipynb`: Random Forest tuning (`target_form`, `max_depth`, `min_samples_leaf`, `max_features`, `n_estimators` / OOB sweep), train + val refit, and test evaluation. Saves `models/random_forest.joblib` and updates `docs/assets/models/results.csv`
7. Run `notebooks/04_adaboost.ipynb` and `notebooks/05_gradient_boosting.ipynb` one at a time. Each compares level and change targets on validation, refits the selected configuration, and writes its tuning grid, test predictions, and metrics under `docs/assets/models/`. The fitted model and metadata go into the local `models/` directory.
8. `python -m src.train --models linear pca_linear`: PCA + Linear Regression and the plain linear reference (random search of `n_components` on validation, train + val refit, test). Writes `results/benchmark.md` with a day-block bootstrap of each model's gain over the best baseline, and exports the models to the dashboard (`docs/assets/models/results.csv`, `predictions/`, `models/<name>.json`). `python -m src.train --report` rebuilds the tables and the export without refitting
9. `streamlit run app/app.py` launches the forecast, what-if simulator, benchmarking, error analysis, and explainability UI.

Loading a split in a notebook:
```python
from src.split import load_split
X_train, y_train, meta = load_split("train")                  # all 36 features
X_abl, _, _ = load_split("train", exclude=["weather"])        # ablation by group
```

_More steps will be added as the pipeline grows (see `docs/Project/Roadmap.md`)._

## Documentation
Open the `docs/` folder as a vault in Obsidian and start from `Home.md`.
