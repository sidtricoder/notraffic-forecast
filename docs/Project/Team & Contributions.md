---
tags: [project]
---
# Team & Contributions

**Team name:** NoTraffic

| Member | Roll No. | Main area | Contributions |
|---|---|---|---|
| Siddharth Brijesh Tripathi | IMT2024011 | Setup, EDA & cleaning, Decision Tree | Repository, Obsidian vault and ADR-001 to ADR-008; data download and cleaning (`src/data.py`, `src/preprocess.py`); EDA (`notebooks/01_eda.ipynb`, [[EDA Findings]]); shared evaluation protocol (`src/evaluate.py`, ADR-010); `ChangeFromLastHour` target wrapper (`src/models.py`, ADR-012); Decision Tree (`notebooks/02_decision_tree.ipynb`, ADR-011); evaluation and model tests |
| Devaang Rastogi | BT2024031 | Features & split, PCA, benchmark pipeline | Feature engineering (`src/features.py`, ADR-009) and chronological split with boundary guard (`src/split.py`); leakage tests (`tests/test_features.py`); Polynomial Regression with an Elastic Net, with and without PCA, tuned on the 2017 validation year (`src/poly_enet.py`, ADR-016; the earlier 5-fold-CV version and the comparison are in `holdout_validation/`), and the scripted benchmark with day-block bootstrap (`src/train.py`, `results/benchmark.md`); dashboard export and PCA pipeline explanations in the UI; final results table (`src/results_table.py`); re-timed Analysis C with the polynomial models |
| Divyanshu Ghosh | IMT2024068 | XGBoost & analyses B, C, E, F | XGBoost benchmark and interpolation audit (`notebooks/06_xgboost.ipynb`); traffic pattern and prediction visualization (`notebooks/07_traffic_visualization.ipynb`, B); cross-model error analysis (`notebooks/08_error_analysis.ipynb`, E); cross-model explainability with permutation importance and local SHAP (`notebooks/09_model_explainability.ipynb`, F); model efficiency benchmark (`notebooks/10_model_efficiency.ipynb`, C); SHAP fix in the UI |
| Romir Gupta | BT2024195 | AdaBoost & Gradient Boosting | AdaBoost.R2 and Gradient Boosting benchmarks with level vs change targets (`notebooks/04_adaboost.ipynb`, `notebooks/05_gradient_boosting.ipynb`, `src/boosting.py`, ADR-014); prediction artifacts and reproduction steps |
| Sushmit Biswas | BT2024038 | Random Forest & Streamlit UI | Random Forest tuning, evaluation & diagnostics (`notebooks/03_random_forest.ipynb`, `ADR-013`), interactive Streamlit UI (`app/app.py`, `src/ui_helpers.py`), UI tests |
