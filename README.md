# Traffic Volume Prediction — Metro Interstate I-94

ML course project (IIIT-Bangalore, Sem 5, Topic 4: Traffic Prediction).
Goal: forecast **next-hour traffic volume** on westbound I-94 (Minneapolis–St Paul) from past traffic, calendar and weather information, benchmark Decision Tree / Random Forest / Boosting / Polynomial Regression models, including a PCA + Polynomial Regression variant, analyse results, and serve predictions through a UI.
![I-94 Traffic Counter – MnDOT ATR 301](traffic-counter.png)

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
models/           saved trained model artifacts (committed to the repository)
app/              Streamlit UI
docs/             Obsidian vault: decisions, dataset notes, roadmap, viva prep
```

## Setup
```bash
git clone https://github.com/sidtricoder/notraffic-forecast.git
cd notraffic-forecast
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
```

## Reproducing experiments
Run every command from the repository root with the virtual environment active. Every step reads the outputs of the steps before it.

### 1. Data, features and split
1. `python -m src.data` downloads the raw data to `data/raw/metro_interstate.csv`.
2. `python -m src.preprocess` cleans it into `data/processed/metro_clean.csv` (52,551 hourly rows with quality flags, see ADR-008).
3. `notebooks/01_eda.ipynb` contains the exploratory analysis. Figures are saved in `docs/assets/eda/`.
4. `python -m src.split` builds the 36 features (`src/features.py`) and the chronological split: train 2012–2016 (25,417 rows), validation 2017 (8,591), test 2018 (6,503). It saves `data/processed/{train,val,test}.csv` and `features.json`.
5. `python -m pytest tests -q` runs the leakage and correctness checks for features, split, evaluation, target wrapper and UI helpers.

### 2. Models
Each model is tuned on the 2017 validation year only. Both polynomial models with Elastic Net search degrees 1 and 2 without cross-validation. The PCA variant applies StandardScaler → PCA (99.9% variance) before polynomial expansion. Models are refitted on train + validation and scored once on test (2018), using the shared protocol in `src/evaluate.py` (ADR-010). Each run upserts its rows into `docs/assets/models/results.csv`, writes `docs/assets/models/predictions/<model>_test.csv`, and saves `models/<model>.joblib` + `.json` for the UI.

| Step | Command / notebook | Model | Approx. time |
|---|---|---|---|
| 6 | `notebooks/02_decision_tree.ipynb` | Decision Tree (ADR-011) | ~1 min |
| 7 | `notebooks/03_random_forest.ipynb` | Random Forest (ADR-013) | a few min |
| 8 | `notebooks/04_adaboost.ipynb` | AdaBoost.R2 (ADR-014) | a few min |
| 9 | `notebooks/05_gradient_boosting.ipynb` | Gradient Boosting (ADR-014) | a few min |
| 10 | `notebooks/06_xgboost.ipynb` | XGBoost (CPU histogram) | ~1 min |
| 11 | `python -m src.train --models poly_enet` | Polynomial Regression (Elastic Net), degree 1–2 tuned on 2017 validation (ADR-016) | a few min |
| 12 | `python -m src.train --models pca_poly_enet` | PCA (99.9% variance) + Polynomial Regression + Elastic Net, degree 1–2, 2017 validation only | a few min |

Run the notebooks one at a time. `python -m src.train --report` rebuilds `results/benchmark.md` and the dashboard export without refitting.

The fitted models are committed in `models/`, so the app and the analysis notebooks work straight after cloning. Steps 6–11 refit and overwrite them.

### 3. Final results table
12. `python -m src.results_table` builds the consolidated test table `docs/assets/models/final_results.{md,csv}` from the saved prediction files. It needs only pandas and numpy and does not fit any model. It reports MAE, RMSE, R², MAPE, WAPE, the gain over the best baseline with a 95% day-block bootstrap interval, and the number of test months each model wins.

### 4. Analyses (B, E, F per ADR-005, plus the backup C)
These notebooks read the saved predictions and do not change any benchmark result.

13. `notebooks/07_traffic_visualization.ipynb` (B): traffic patterns and actual vs predicted traffic, saved to `docs/assets/analysis/traffic_visualization/`.
14. `notebooks/08_error_analysis.ipynb` (E): errors by peak/off-peak, day type, hour, previous-hour weather and sudden changes, saved to `docs/assets/analysis/error_analysis/`.
15. `notebooks/09_model_explainability.ipynb` (F): permutation importance for every model, joint feature-group permutation and local SHAP, saved to `docs/assets/analysis/model_explainability/`. Needs the fitted models (see the note above).
16. `notebooks/10_model_efficiency.ipynb` (C): re-fits each model once on one machine and measures training time, single-request latency, whole-test prediction time and saved model size, saved to `docs/assets/analysis/model_efficiency/`.

### 5. UI
17. `streamlit run app/app.py` launches the live forecast and what-if simulator, the benchmark tables, the error analysis and the explainability tabs. It loads every model found in `models/`.

### Report
The project report is `docs/Report/NoTraffic_Report.pdf`. Rebuild it with `python docs/Report/build_report.py` (needs `pip install reportlab`; uses the Windows Arial and Consolas fonts).

Loading a split in a notebook:
```python
from src.split import load_split
X_train, y_train, meta = load_split("train")                  # all 36 features
X_abl, _, _ = load_split("train", exclude=["weather"])        # ablation by group
```

## Results (test, 2018)
| Model | MAE | RMSE | R² | MAPE % |
|---|---:|---:|---:|---:|
| Random Forest | 135.7 | 213.9 | 0.988 | 5.48 |
| XGBoost | 139.3 | 216.5 | 0.988 | 5.73 |
| Gradient Boosting | 152.8 | 233.1 | 0.986 | 6.55 |
| Decision Tree | 153.1 | 237.8 | 0.985 | 6.36 |
| Polynomial Regression (Elastic Net) | 172.2 | 257.1 | 0.983 | 8.12 |
| PCA + Polynomial Regression (Elastic Net) | 180.2 | 269.2 | 0.981 | 8.44 |
| AdaBoost.R2 | 212.9 | 294.6 | 0.978 | 10.93 |
| Best baseline (hour × weekday mean) | 267.2 | 468.5 | 0.944 | 11.57 |

Full table with confidence intervals: `docs/assets/models/final_results.md`.

## Documentation
Open the `docs/` folder as a vault in Obsidian and start from `Home.md`.
