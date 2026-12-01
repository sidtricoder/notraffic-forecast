# Holdout-validation experiment: polynomial and PCA models without cross-validation

> **Status (2026-12-01):** the main pipeline now uses this protocol. `python -m src.train --models poly_enet pca_poly_enet`
> tunes both polynomial models on the 2017 validation year (`src/poly_enet.py: val_tune`) and reproduces the models in this
> folder (test predictions equal to within 2e-7). The earlier 5-fold-CV models, their predictions and every analysis file
> and report built with them were archived in `cv_original/` before being replaced, so this comparison can still be rerun.

The original `poly_enet` and `pca_poly_enet` models (`src/poly_enet.py`, ADR-016) choose their settings by
**5-fold cross-validation on train (2012–16)**. This folder holds a separate copy of the same two models that
chooses its settings on the **2017 validation year only**: one fit on train, one score on 2017, no folds. The tree
and boosting models were tuned the same way.

Nothing outside this folder is changed. The scripts only *import* the shared pipeline (`src.poly_enet.build`),
data loading (`src.split`) and metrics (`src.evaluate`).

## Models

| Name | Pipeline |
|---|---|
| `poly_enet_holdout` | StandardScaler → PolynomialFeatures(d) → StandardScaler → ElasticNet |
| `pca_poly_enet_holdout` | StandardScaler → PCA → PolynomialFeatures(d) → StandardScaler → ElasticNet |

Same grid as the CV models: degree **1, 2, 3**; l1 ∈ {100, 30, 10, 3, 1, 0.3}; l2 ∈ {0, 0.001, 0.01, 0.1};
PCA keeps 80 / 90 / 95 / 99 / 99.9 % of the variance. That gives 72 settings for the polynomial model and
360 for the PCA model.

## Protocol

1. **Tune**: fit every setting on train (2012–16) and score it on validation (2017). Scalers and PCA are fitted
   on train only.
2. **Select**: use the same rule as the CV models (ADR-010). Among settings within 1 % of the best validation MAE,
   take the simplest: fewest polynomial terms, then the strongest l1, then the strongest l2.
3. **Test**: refit the chosen setting on train + validation (2012–17) and score it once on 2018.

The best setting of each degree is also refitted and tested, so degrees 1–3 can be compared.

## Run (from the project root)

```bash
python holdout_validation/run_holdout.py      # tune, refit, test (resumable; cache in cache/)
python holdout_validation/compare_models.py   # comparison.md / comparison.csv
```

## Files

| Path | Contents |
|---|---|
| `holdout_poly_enet.ipynb` | **Start here**: runs or loads the experiment; charts, tables, comparison, findings |
| `run_holdout.py` | Tunes on 2017, refits on 2012–17, tests on 2018 |
| `compare_models.py` | Comparison of all previous models and the new ones |
| `comparison.md`, `comparison.csv` | **The comparison table** |
| `results/<model>.json` | Chosen settings, validation and test metrics, timings |
| `results/<model>_trials.csv` | Every setting with its validation score |
| `results/<model>_by_degree.csv` | Best setting of each degree: validation and test |
| `results/preds/<model>.csv` | Validation and test predictions |
| `models/<model>.joblib` | Final fitted models (train + validation) |
| `cache/` | Resumable intermediate results |
| `cv_original/` | Archive of the 5-fold-CV polynomial models and everything built with them (models, predictions, results, analysis CSVs and figures, notebooks 07-10, report), copied from the main pipeline before it switched |
| `report/` | The project report rebuilt with these two models in place of the CV ones (`report/README.md`) |
