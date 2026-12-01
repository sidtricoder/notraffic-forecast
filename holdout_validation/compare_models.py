"""Compare every model: the previous runs and the new holdout-tuned polynomial models.

Nothing is refitted. Sources (read only):
    previous models   holdout_validation/cv_original/docs/assets/models/results.csv   validation + test rows, timings
                          (snapshot taken before the main pipeline switched to the holdout-tuned models)
                      docs/assets/models/predictions/<name>_test.csv     test predictions (tree models)
                      holdout_validation/cv_original/docs/assets/models/predictions/   test predictions (5-fold-CV polynomial models)
                      results/preds/baseline_<b>.csv                     baseline test predictions
                      holdout_validation/cv_original/results/<name>.json chosen settings (poly / PCA, 5-fold CV)
    new models        holdout_validation/results/<name>.json, results/preds/<name>.csv, *_by_degree.csv

Every test metric is recomputed from the saved predictions on the same 6,503 hours of 2018
(and checked against the recorded value), so all rows are scored the same way. Gain = MAE of the
best baseline (hour x weekday mean) minus the model's MAE, with a 95 % day-block bootstrap
interval (src.evaluate.bootstrap_improvement, 1,000 resamples of whole days).

Writes holdout_validation/comparison.csv and holdout_validation/comparison.md.
Run from the project root:  python holdout_validation/compare_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import bootstrap_improvement, metrics  # noqa: E402
from src.split import load_split  # noqa: E402

BASE = "baseline_hour_dow_mean"
CV = HERE / "cv_original"  # the 5-fold-CV polynomial models, archived when the pipeline switched to holdout tuning
CV_MODELS = ("poly_enet", "pca_poly_enet")
OLD_RESULTS = CV / "docs" / "assets" / "models" / "results.csv"
OLD_PREDS = ROOT / "docs" / "assets" / "models" / "predictions"

# name -> (label, family, how it was tuned)
PREVIOUS = {
    "random_forest": ("Random Forest", "Bagging", "random search, scored on 2017"),
    "xgboost": ("XGBoost", "Boosting", "random search, scored on 2017"),
    "gradient_boosting": ("Gradient Boosting", "Boosting", "random search, scored on 2017"),
    "decision_tree": ("Decision Tree", "Tree", "grid, scored on 2017"),
    "poly_enet": ("Polynomial Regression (Elastic Net)", "Polynomial", "5-fold CV on 2012-16"),
    "pca_poly_enet": ("PCA + Polynomial Regression (Elastic Net)", "PCA", "5-fold CV on 2012-16"),
    "adaboost": ("AdaBoost.R2", "Boosting", "random search, scored on 2017"),
    "baseline_hour_dow_mean": ("Baseline: hour x weekday mean", "Baseline", "none"),
    "baseline_seasonal_naive": ("Baseline: same hour last week", "Baseline", "none"),
    "baseline_persistence": ("Baseline: last hour", "Baseline", "none"),
}
NEW = {
    "poly_enet_holdout": ("Polynomial Regression (Elastic Net)", "Polynomial", "grid, scored on 2017 (no CV)"),
    "pca_poly_enet_holdout": ("PCA + Polynomial Regression (Elastic Net)", "PCA", "grid, scored on 2017 (no CV)"),
}
PAIRS = [("poly_enet", "poly_enet_holdout"), ("pca_poly_enet", "pca_poly_enet_holdout")]


def _fmt_params(p: dict | None) -> str:
    if not p:
        return ""
    parts = []
    if p.get("n_components") is not None:
        parts.append(f"PCA {float(p['n_components']):g} var")
    parts += [f"degree {int(p['degree'])}", f"l1 {p['l1']:g}", f"l2 {p['l2']:g}"]
    return ", ".join(parts)


def _test_preds(name: str, y: pd.Series) -> pd.Series:
    if name in NEW:
        df = pd.read_csv(HERE / "results" / "preds" / f"{name}.csv", index_col=0, parse_dates=[0])
        s = df.loc[df["split"] == "test", "pred"]
    elif name.startswith("baseline_"):
        df = pd.read_csv(ROOT / "results" / "preds" / f"{name}.csv", index_col=0, parse_dates=[0])
        s = df.loc[df["split"] == "test", "pred"]
    else:
        folder = CV / "docs" / "assets" / "models" / "predictions" if name in CV_MODELS else OLD_PREDS
        s = pd.read_csv(folder / f"{name}_test.csv", index_col=0, parse_dates=[0])["pred"]
    s = s.reindex(y.index)
    assert s.notna().all(), f"{name}: test predictions do not cover the test hours"
    return s


def main() -> None:
    _, y, _ = load_split("test")
    old = pd.read_csv(OLD_RESULTS)
    preds = {n: _test_preds(n, y) for n in [*PREVIOUS, *NEW]}

    rows = []
    for name, (label, family, tuning) in {**PREVIOUS, **NEW}.items():
        m = metrics(y, preds[name])
        if name in NEW:
            r = json.loads((HERE / "results" / f"{name}.json").read_text())
            val, params = r["val"], r["best_params"]
            fit_s, pred_s, pca_k = r["fit_s"], r["predict_s"], r["pca_components"]
            run = "new"
        else:
            v = old[(old["model"] == name) & (old["split"] == "val")].iloc[0]
            t = old[(old["model"] == name) & (old["split"] == "test")].iloc[0]
            assert abs(t["MAE"] - m["MAE"]) < 1e-6, f"{name}: recomputed test MAE differs from the record"
            val = {"MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"], "MAPE_%": v["MAPE_%"]}
            fit_s, pred_s = t.get("fit_s"), t.get("predict_s")
            jpath = CV / "results" / f"{name}.json"
            params = json.loads(jpath.read_text())["best_params"] if name in ("poly_enet", "pca_poly_enet") else None
            pca_k = json.loads(jpath.read_text()).get("pca_components") if name == "pca_poly_enet" else None
            run = "previous"
        if pca_k:
            label = f"{label} [{pca_k} comp.]"
        gain = bootstrap_improvement(y, preds[name], preds[BASE]) if name != BASE else None
        rows.append({
            "model": name, "label": label, "family": family, "run": run, "tuning": tuning,
            "settings": _fmt_params(params),
            "val_MAE": val["MAE"], "val_RMSE": val["RMSE"], "val_R2": val["R2"], "val_MAPE_%": val["MAPE_%"],
            "test_MAE": m["MAE"], "test_RMSE": m["RMSE"], "test_R2": m["R2"], "test_MAPE_%": m["MAPE_%"],
            "test_WAPE_%": m["WAPE"],
            "gain_vs_baseline": gain["mae_gain"] if gain else np.nan,
            "gain_ci_low": gain["ci_low"] if gain else np.nan,
            "gain_ci_high": gain["ci_high"] if gain else np.nan,
            "gain_%": gain["gain_pct"] if gain else np.nan,
            "fit_s": fit_s, "test_batch_s": pred_s,
        })
    table = pd.DataFrame(rows).sort_values("test_MAE").reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    table.to_csv(HERE / "comparison.csv", index=False)

    # ---------------------------------------------------------------- markdown
    n = lambda x, f="{:.1f}": "—" if pd.isna(x) else f.format(x)  # noqa: E731
    L = ["# Model comparison: previous runs vs holdout-tuned polynomial models", "",
         f"Test = {len(y):,} hours of 2018 (2018-01-01 → 2018-09-30); every model is refitted on 2012–17 "
         "before this single test score. Validation = 2017, scored by the model fitted on 2012–16 only. "
         "Test metrics are recomputed from each model's saved predictions. Rows marked **new** come from "
         "`holdout_validation/run_holdout.py`; all other rows are the previous runs, unchanged.", "",
         "Gain = MAE of the hour × weekday baseline minus the model's MAE, with a 95 % day-block bootstrap "
         "interval. MAPE uses hours with at least 100 vehicles.", "",
         "## All models (sorted by test MAE)", "",
         "| # | Model | Run | Tuning | Val MAE | Test MAE | Test RMSE | Test R² | Test MAPE % | Test WAPE % "
         "| Gain vs baseline [95% CI] | Fit (s) |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for _, r in table.iterrows():
        gain = "—" if pd.isna(r["gain_vs_baseline"]) else \
            f"{r['gain_vs_baseline']:+.1f} [{r['gain_ci_low']:+.1f}, {r['gain_ci_high']:+.1f}]"
        name = f"**{r['label']}**" if r["run"] == "new" else r["label"]
        run = "**new**" if r["run"] == "new" else "previous"
        L.append(f"| {r['rank']} | {name} | {run} | {r['tuning']} | {n(r['val_MAE'])} | {n(r['test_MAE'])} "
                 f"| {n(r['test_RMSE'])} | {n(r['test_R2'], '{:.4f}')} | {n(r['test_MAPE_%'], '{:.2f}')} "
                 f"| {n(r['test_WAPE_%'], '{:.2f}')} | {gain} | {n(r['fit_s'], '{:.2f}')} |")

    # head-to-head: 5-fold CV vs holdout
    L += ["", "## 5-fold CV vs holdout validation (same model family, same grid)", "",
          "Δ test MAE = holdout minus CV (negative = the holdout-tuned model is better). The interval is a "
          "paired day-block bootstrap of the difference on the same test days.", "",
          "| Model | Tuning | Chosen settings | Val MAE | Test MAE | Test RMSE | Test R² | Δ test MAE [95% CI] |",
          "|---|---|---|---:|---:|---:|---:|---|"]
    t = table.set_index("model")
    for cv, ho in PAIRS:
        b = bootstrap_improvement(y, preds[cv], preds[ho])  # gain of CV over holdout = MAE(ho) - MAE(cv)
        for name in (cv, ho):
            r = t.loc[name]
            delta = "" if name == cv else f"{b['mae_gain']:+.1f} [{b['ci_low']:+.1f}, {b['ci_high']:+.1f}]"
            L.append(f"| {r['label']} | {r['tuning']} | {r['settings']} | {n(r['val_MAE'])} | {n(r['test_MAE'])} "
                     f"| {n(r['test_RMSE'])} | {n(r['test_R2'], '{:.4f}')} | {delta} |")

    # degree by degree for the new models
    L += ["", "## Holdout-tuned models, degree by degree", "",
          "Best setting of each degree on 2017 (same within-1 % / simplest rule), refitted on 2012–17 and "
          "scored on 2018. The **bold** row is the setting chosen across all degrees.", "",
          "| Model | Degree | Settings | Poly. terms | Val MAE | Test MAE | Test RMSE | Test R² | Test MAPE % | Fit (s) |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in NEW:
        chosen = json.loads((HERE / "results" / f"{name}.json").read_text())["best_params"]
        bd = pd.read_csv(HERE / "results" / f"{name}_by_degree.csv")
        for _, r in bd.iterrows():
            p = {k: (None if k == "n_components" and (k not in r or pd.isna(r[k])) else r[k])
                 for k in ("n_components", "degree", "l1", "l2") if k in r}
            same = all(np.isclose(float(chosen[k]), float(p[k])) for k in chosen)
            label = NEW[name][0] + (f" [{int(r['pca_components'])} comp.]" if pd.notna(r.get("pca_components")) else "")
            cells = [label, str(int(r["degree"])), _fmt_params(p), f"{int(r['n_terms']):,}", n(r["val_MAE"]),
                     n(r["test_MAE"]), n(r["test_RMSE"]), n(r["test_R2"], "{:.4f}"), n(r["test_MAPE_%"], "{:.2f}"),
                     n(r["fit_s"], "{:.2f}")]
            if same:
                cells = [f"**{c}**" for c in cells]
            L.append("| " + " | ".join(cells) + " |")
    L.append("")
    (HERE / "comparison.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
