"""Recompute every report input that depends on the two polynomial models, using the
holdout-tuned versions (tuned on the 2017 validation year, no cross-validation) instead of
the 5-fold-CV versions.

Nothing outside ``holdout_validation/`` is written. The tree models' prediction files and
analysis rows are read from docs/assets; the 5-fold-CV polynomial models and the analysis files
built with them are read from the archive ``holdout_validation/cv_original/`` (the main pipeline
now uses the holdout-tuned models). Every output goes to ``holdout_validation/report/``:

    assets/models/final_results.csv, final_results.md        (src.results_table, preds swapped)
    assets/analysis/error_analysis/segment_metrics.csv        (notebook 08 method)
    assets/analysis/error_analysis/sudden_change_mae.png, weather_mae.png
    assets/analysis/model_explainability/permutation_importance.csv, group_importance.csv
    assets/analysis/model_explainability/feature_importance_comparison.png, feature_group_importance.png
    assets/analysis/model_efficiency/efficiency_metrics.csv   (notebook 10 method)
    assets/analysis/model_efficiency/efficiency_comparison.png
    report_numbers.json                                       numbers quoted in the report text

Method
    The polynomial rows are recomputed with exactly the code of notebooks 07-10 and
    src/results_table.py. Rows for the five tree models are copied unchanged from the
    original CSVs (their predictions and models do not change). Before anything is
    written, the same code is run on the ORIGINAL CV polynomial models and checked
    against the original CSVs, so the method is shown to reproduce the published numbers.

Efficiency timings (fit, single request, whole test year) depend on the machine. The
other five models were timed on the team laptop by notebook 10; run this script on that
laptop for timings that are directly comparable with theirs. To make a run on any other
machine comparable, the script also re-times the ORIGINAL CV polynomial models in the same
run and scales each holdout timing by (published laptop timing / this run's timing) of the
corresponding CV model. On the laptop that factor is about 1. Raw timings, factors and
reported values are all kept in ``timing_check`` in report_numbers.json; pass
``--no-calibration`` to report raw timings instead.

Run from the project root:
    python holdout_validation/report/recompute_report_inputs.py              # everything
    python holdout_validation/report/recompute_report_inputs.py --skip-efficiency
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import warnings
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, perf_counter_ns

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent
ROOT = HOLDOUT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src import results_table as rt  # noqa: E402
from src.config import RANDOM_STATE, TARGET, TRAIN_END  # noqa: E402
from src.evaluate import bootstrap_improvement, error_by_segment, metrics, segments  # noqa: E402
from src.split import load_feature_groups, load_split  # noqa: E402
from src.ui_helpers import load_weather_categories  # noqa: E402

warnings.filterwarnings("ignore", message=".*InconsistentVersionWarning.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.base")

ASSETS = ROOT / "docs" / "assets"
# The 5-fold-CV polynomial models and the analysis files built with them, archived when the main
# pipeline switched to the holdout-tuned models. The checks below reproduce these files.
CV = HOLDOUT / "cv_original"
CV_ASSETS = CV / "docs" / "assets"
OUT = HERE / "assets"
POLY = {"poly_enet": "poly_enet_holdout", "pca_poly_enet": "pca_poly_enet_holdout"}  # report slug -> holdout name
NAMES = ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost", "poly_enet", "pca_poly_enet"]
BASELINE = "baseline_hour_dow_mean"
THREADS = 4

sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------- inputs
def holdout_test_preds(name: str) -> pd.Series:
    df = pd.read_csv(HOLDOUT / "results" / "preds" / f"{name}.csv", index_col=0, parse_dates=[0])
    return df.loc[df["split"] == "test", "pred"].astype(float)


def original_test_preds(name: str) -> pd.Series:
    """Tree models: docs/assets; polynomial models: the archived 5-fold-CV versions."""
    folder = (CV_ASSETS if name in POLY else ASSETS) / "models" / "predictions"
    df = pd.read_csv(folder / f"{name}_test.csv", index_col=0, parse_dates=[0])
    return df["pred"].astype(float)


def load_data():
    X_train, y_train, _ = load_split("train")
    X_val, y_val, _ = load_split("val")
    X_test, y_test, _ = load_split("test")
    return X_train, y_train, X_val, y_val, X_test, y_test


def prediction_frame(y_test: pd.Series, poly_source: str) -> pd.DataFrame:
    """Test predictions of the seven trained models; polynomial models from ``poly_source``
    ("holdout" or "cv")."""
    pred = pd.DataFrame(index=y_test.index)
    for name in NAMES:
        s = holdout_test_preds(POLY[name]) if (name in POLY and poly_source == "holdout") else original_test_preds(name)
        assert s.index.equals(y_test.index), name
        pred[name] = s
    assert np.isfinite(pred.to_numpy()).all()
    return pred


def check_close(new: pd.DataFrame, old: pd.DataFrame, keys: list[str], cols: list[str], what: str, tol: float):
    m = new.merge(old, on=keys, suffixes=("", "_orig"))
    assert len(m) == len(new) == len(old.merge(new[keys], on=keys)), f"{what}: rows differ"
    worst = max(float(np.max(np.abs(m[c] - m[c + "_orig"]))) for c in cols)
    assert worst <= tol, f"{what}: method does not reproduce the original CSV (max diff {worst:g})"
    print(f"  check: {what} reproduced (max abs diff {worst:.2g})")


# ---------------------------------------------------------------- A. final results table
def final_results(numbers: dict) -> pd.DataFrame:
    original_load = rt.load_predictions

    def swapped():
        y, preds = original_load()
        for name, ho in POLY.items():
            s = holdout_test_preds(ho)
            assert s.index.equals(y.index)
            preds[name] = s.to_numpy()
        return y, preds

    rt.load_predictions = swapped
    try:
        table = rt.build()
    finally:
        rt.load_predictions = original_load
    # recorded fit / batch times of the holdout final fits (results.csv has the CV ones)
    for name, ho in POLY.items():
        res = json.loads((HOLDOUT / "results" / f"{ho}.json").read_text())
        i = table.index[table.model == name][0]
        table.loc[i, ["fit_s", "predict_s"]] = res["fit_s"], res["predict_s"]
        np.testing.assert_allclose(table.loc[i, "MAE"], res["test"]["MAE"], rtol=1e-10)
    out = OUT / "models"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "final_results.csv", index=False)
    (out / "final_results.md").write_text(rt.to_markdown(table), encoding="utf-8")

    # untouched rows must equal the published table
    orig = pd.read_csv(CV_ASSETS / "models" / "final_results.csv")
    keep = ~table.model.isin(list(POLY))
    check_close(table[keep][["model", "MAE", "RMSE", "gain"]].fillna(0), orig[~orig.model.isin(list(POLY))][["model", "MAE", "RMSE", "gain"]].fillna(0),
                ["model"], ["MAE", "RMSE", "gain"], "final_results (non-polynomial rows)", 1e-9)
    t = table.set_index("model")
    numbers["final"] = {m: {k: (None if pd.isna(v) else float(v)) for k, v in t.loc[m, ["MAE", "RMSE", "R2", "MAPE_%", "gain", "gain_ci_low",
                                                                                         "gain_ci_high", "gain_pct", "months_beating_baseline",
                                                                                         "fit_s", "predict_s"]].items()}
                        for m in t.index}
    return table


def paired_numbers(y_test: pd.Series, pred: pd.DataFrame, numbers: dict):
    """Paired day-block bootstrap differences quoted in Section 8 (src.evaluate.bootstrap_improvement)."""
    out = {}
    for a, b, key in [("poly_enet", "decision_tree", "poly_minus_tree"), ("pca_poly_enet", "poly_enet", "pca_minus_poly")]:
        r = bootstrap_improvement(y_test, pred[b], pred[a])  # gain of b over a = MAE(a) - MAE(b)
        out[key] = {"diff": r["mae_gain"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]}
    out["fit_speedup_pca"] = numbers["final"]["poly_enet"]["fit_s"] / numbers["final"]["pca_poly_enet"]["fit_s"]
    for name, ho in POLY.items():
        bd = pd.read_csv(HOLDOUT / "results" / f"{ho}_by_degree.csv")
        out[f"{name}_val_by_degree"] = dict(zip(bd.degree.astype(int).astype(str), bd.val_MAE.astype(float)))
        out[f"{name}_test_by_degree"] = dict(zip(bd.degree.astype(int).astype(str), bd.test_MAE.astype(float)))
        res = json.loads((HOLDOUT / "results" / f"{ho}.json").read_text())
        out[f"{name}_params"] = res["best_params"]
        out[f"{name}_n_not_converged"] = res["n_trials_not_converged"]
        out[f"{name}_n_trials"] = res["n_trials"]
    # PCA: is keeping more variance better at every degree? (best validation MAE per degree x variance)
    tr = pd.read_csv(HOLDOUT / "results" / "pca_poly_enet_holdout_trials.csv")
    best = tr.groupby(["degree", "n_components"])["val_MAE"].min().unstack()
    out["pca_more_variance_better_by_degree"] = {str(int(d)): bool(row.is_monotonic_decreasing) for d, row in best.iterrows()}
    numbers["paired"] = out


# ---------------------------------------------------------------- B. notebook 07 peak differences
def peak_numbers(X_test, y_test, pred, numbers):
    seg = segments(X_test)
    wk = seg.day_type.eq("weekday")
    actual = y_test[wk].groupby(y_test[wk].index.hour).mean()
    prof = pred[wk].groupby(pred[wk].index.hour).mean()
    mh, eh = int(actual.loc[6:9].idxmax()), int(actual.loc[15:18].idxmax())
    numbers["peaks"] = {m: {"morning_hour": int(prof[m].loc[6:9].idxmax()), "evening_hour": int(prof[m].loc[15:18].idxmax()),
                            "morning_difference": float(prof.loc[mh, m] - actual.loc[mh]),
                            "evening_difference": float(prof.loc[eh, m] - actual.loc[eh])} for m in pred}


# ---------------------------------------------------------------- C. notebook 08 error analysis
def segment_tables(X_train, y_train, X_val, y_val, X_test, y_test, pred_models: pd.DataFrame):
    pred = pred_models.copy()
    pred[BASELINE] = rt.load_predictions()[1][BASELINE]  # same lookup the notebook uses (train + val)
    overall = pd.DataFrame({n: metrics(y_test, pred[n]) for n in pred}).T.sort_values("MAE")
    order = list(overall.index)
    pred = pred[order]
    errors = pred.sub(y_test, axis=0)
    seg = segments(X_test)
    tables = []
    for by in ["period", "day_type", "hour"]:
        for name in pred:
            t = error_by_segment(X_test, y_test, pred[name], by)
            t["mean_error"] = errors[name].groupby(seg[by]).mean()
            t = t.reset_index(names="segment")
            t["model"], t["segment_type"] = name, by
            tables.append(t)

    categories = load_weather_categories()
    cols = [f"wx_prev_{c.lower()}" for c in categories]
    weather = X_test[cols].idxmax(axis=1).map(dict(zip(cols, categories))).rename("weather")

    def grouped(group, stype):
        rows = []
        for value in group.dropna().unique():
            mask = group.eq(value)
            for name in pred:
                s = metrics(y_test.loc[mask], pred.loc[mask, name])
                rows.append({"model": name, "segment_type": stype, "segment": value, "n": s["n"], "MAE": s["MAE"],
                             "RMSE": s["RMSE"], "mean_error": float(errors.loc[mask, name].mean())})
        return pd.DataFrame(rows)

    weather_metrics = grouped(weather, "weather")
    tables.append(weather_metrics)

    clean = pd.read_csv(ROOT / "data/processed/metro_clean.csv", index_col="date_time", parse_dates=["date_time"])
    q = ["is_imputed", "was_missing", "suspect_fault"]

    def observed_pairs(target):
        cur = clean.reindex(target.index)
        prev = clean.reindex(target.index - pd.Timedelta(hours=1)).set_axis(target.index)
        reasons = pd.DataFrame({
            "a": ~np.isfinite(cur[TARGET]) | cur[q].isna().any(axis=1),
            "b": ~np.isfinite(prev[TARGET]) | prev[q].isna().any(axis=1),
            "c": cur.is_imputed.eq(1) | cur.was_missing.eq(1),
            "d": prev.is_imputed.eq(1) | prev.was_missing.eq(1),
            "e": cur.suspect_fault.eq(1) | prev.suspect_fault.eq(1)}, index=target.index)
        valid = ~reasons.any(axis=1)
        return pd.DataFrame({"delta": (cur[TARGET] - prev[TARGET]).where(valid), "valid": valid}, index=target.index)

    train_pairs = observed_pairs(y_train)
    assert train_pairs.index.max() <= pd.Timestamp(TRAIN_END)
    threshold = float(train_pairs.loc[train_pairs.valid, "delta"].abs().quantile(0.90, interpolation="linear"))
    test_pairs = observed_pairs(y_test)
    change = pd.Series(pd.NA, index=y_test.index, dtype="string")
    change.loc[test_pairs.valid] = "normal"
    change.loc[test_pairs.valid & test_pairs.delta.ge(threshold)] = "sudden_increase"
    change.loc[test_pairs.valid & test_pairs.delta.le(-threshold)] = "sudden_decrease"
    change_metrics = grouped(change, "sudden_change")
    tables.append(change_metrics)

    sm = pd.concat(tables, ignore_index=True)
    sm["segment"] = sm.segment.astype(str)
    sm = sm[["model", "segment_type", "segment", "n", "MAE", "RMSE", "mean_error"]]
    sm["n"] = sm.n.astype(int)
    sm = sm.sort_values(["segment_type", "segment", "model"]).reset_index(drop=True)
    extras = dict(order=order, weather=weather, weather_metrics=weather_metrics, change_metrics=change_metrics,
                  change=change, threshold=threshold, errors=errors, pred=pred)
    return sm, extras


def error_analysis(data, pred_holdout, pred_cv, numbers):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    orig = pd.read_csv(CV_ASSETS / "analysis" / "error_analysis" / "segment_metrics.csv")
    sm_cv, _ = segment_tables(X_train, y_train, X_val, y_val, X_test, y_test, pred_cv)
    check_close(sm_cv, orig, ["model", "segment_type", "segment"], ["n", "MAE", "RMSE", "mean_error"], "segment_metrics (CV models)", 1e-8)

    sm, ex = segment_tables(X_train, y_train, X_val, y_val, X_test, y_test, pred_holdout)
    out = OUT / "analysis" / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    sm.to_csv(out / "segment_metrics.csv", index=False)

    labels = {"random_forest": "Random Forest", "xgboost": "XGBoost", "gradient_boosting": "Gradient Boosting",
              "decision_tree": "Decision Tree", "adaboost": "AdaBoost", "poly_enet": "Polynomial Regression",
              "pca_poly_enet": "PCA + Polynomial", BASELINE: "Hour x weekday mean"}
    order = ex["order"]
    # weather heatmap (notebook 08, cell 5)
    weather_counts = ex["weather"].value_counts()
    supported = weather_counts.loc[weather_counts.ge(30)].sort_values(ascending=False).index
    wm = ex["weather_metrics"].pivot(index="segment", columns="model", values="MAE").loc[supported, order]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    sns.heatmap(wm, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.4, ax=ax, xticklabels=[labels[m] for m in order],
                yticklabels=[f"{c} (n={weather_counts[c]:,})" for c in supported], cbar_kws={"label": "MAE (vehicles/hour)"})
    ax.set(title="Held-out error by previous-hour weather | categories with n >= 30", xlabel="", ylabel="Previous-hour weather")
    ax.tick_params(axis="y", labelrotation=0)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out / "weather_mae.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    # sudden-change bars (notebook 08, cell 7)
    change_order = ["normal", "sudden_increase", "sudden_decrease"]
    counts = ex["change"].value_counts().reindex(change_order, fill_value=0)
    cm = ex["change_metrics"].pivot(index="segment", columns="model", values="MAE").reindex(index=change_order, columns=order)
    fig, ax = plt.subplots(figsize=(14, 6))
    cm.rename(columns=labels).plot.bar(ax=ax, width=0.82, color=sns.color_palette("colorblind", len(order)))
    ax.set_xticklabels([f"{g.replace('_', ' ').title()}\n(n={counts[g]:,})" for g in change_order], rotation=0)
    ax.set(xlabel="Observed change group (valid pairs only)", ylabel="MAE (vehicles/hour)",
           title=f"Held-out error during traffic changes | threshold = {ex['threshold']:,.0f} vehicles/hour")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "sudden_change_mae.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    def val(model, stype, segment, col="MAE"):
        return float(sm[(sm.model == model) & (sm.segment_type == stype) & (sm.segment == segment)][col].iloc[0])

    trained = [m for m in order if not m.startswith("baseline_")]
    inc = {m: val(m, "sudden_change", "sudden_increase") for m in trained}
    worst = {}
    for m in trained:
        e = ex["errors"][m].abs()
        worst[m] = str(e.idxmax())
    numbers["errors"] = {
        "poly_snow": val("poly_enet", "weather", "Snow"), "pca_snow": val("pca_poly_enet", "weather", "Snow"),
        "poly_increase": inc["poly_enet"], "increase_rank": sorted(inc, key=inc.get),
        "increase_mae": inc, "holiday_best": min(trained, key=lambda m: val(m, "day_type", "holiday")),
        "snow_hardest_for_all": all(max((val(m, "weather", c) for c in supported), default=0) == val(m, "weather", "Snow") for m in trained),
        "snow_overpredict_all": all(val(m, "weather", "Snow", "mean_error") > 0 for m in trained),
        "decrease_overpredict_all": all(val(m, "sudden_change", "sudden_decrease", "mean_error") > 0 for m in trained),
        "decrease_above_normal_all": all(val(m, "sudden_change", "sudden_decrease") > val(m, "sudden_change", "normal") for m in trained),
        "peak_above_offpeak_all": all(val(m, "period", "peak") > val(m, "period", "off-peak") for m in trained),
        "worst_hour": worst, "shared_worst_hour": len(set(worst.values())) == 1,
    }


# ---------------------------------------------------------------- D. notebook 09 explainability
def load_poly_model(name: str, source: str):
    path = (HOLDOUT / "models" / f"{POLY[name]}.joblib") if source == "holdout" else (CV / "models" / f"{name}.joblib")
    return joblib.load(path)


def importance_rows(models: dict, X_test, y_test):
    features = list(X_test.columns)
    groups = load_feature_groups()
    group_of = {f: g for g, cols in groups.items() for f in cols}
    rng = np.random.default_rng(RANDOM_STATE)
    positions = np.sort(rng.choice(len(X_test), size=min(600, len(X_test)), replace=False))
    Xs, ys = X_test.iloc[positions].copy(), y_test.iloc[positions].copy()
    feat_rows, group_rows = [], []
    group_rng = np.random.default_rng(RANDOM_STATE)
    perms = [group_rng.permutation(len(Xs)) for _ in range(3)]
    for name, model in models.items():
        base = metrics(ys, model.predict(Xs))["MAE"]
        with threadpool_limits(limits=THREADS):
            imp = permutation_importance(model, Xs, ys, scoring="neg_mean_absolute_error", n_repeats=3,
                                         random_state=RANDOM_STATE, n_jobs=1)
        for j, f in enumerate(features):
            feat_rows.append({"model": name, "feature": f, "feature_group": group_of[f], "sample_n": len(Xs), "baseline_mae": base,
                              "mae_increase_mean": imp.importances_mean[j], "mae_increase_std": imp.importances_std[j]})
        for g, cols in groups.items():
            changes = []
            for p in perms:
                sh = Xs.copy()
                sh.loc[:, cols] = Xs.iloc[p][cols].to_numpy()
                with threadpool_limits(limits=THREADS):
                    changes.append(metrics(ys, model.predict(sh))["MAE"] - base)
            group_rows.append({"model": name, "feature_group": g, "sample_n": len(Xs), "baseline_mae": base,
                               "mae_increase_mean": float(np.mean(changes)), "mae_increase_std": float(np.std(changes))})
    return pd.DataFrame(feat_rows), pd.DataFrame(group_rows)


def explainability(X_test, y_test, numbers):
    src = CV_ASSETS / "analysis" / "model_explainability"
    orig_f, orig_g = pd.read_csv(src / "permutation_importance.csv"), pd.read_csv(src / "group_importance.csv")
    # method check on the original CV models
    cv = {n: load_poly_model(n, "cv") for n in POLY}
    f_cv, g_cv = importance_rows(cv, X_test, y_test)
    check_close(f_cv, orig_f[orig_f.model.isin(list(POLY))], ["model", "feature"], ["mae_increase_mean"], "permutation_importance (CV models)", 0.05)
    check_close(g_cv, orig_g[orig_g.model.isin(list(POLY))], ["model", "feature_group"], ["mae_increase_mean"], "group_importance (CV models)", 0.05)

    ho = {n: load_poly_model(n, "holdout") for n in POLY}
    for n, m in ho.items():  # the saved holdout models must reproduce the saved holdout predictions
        np.testing.assert_allclose(m.predict(X_test), holdout_test_preds(POLY[n]).reindex(X_test.index), rtol=1e-7, atol=1e-5)
    f_ho, g_ho = importance_rows(ho, X_test, y_test)
    feat = pd.concat([orig_f[~orig_f.model.isin(list(POLY))], f_ho], ignore_index=True)
    grp = pd.concat([orig_g[~orig_g.model.isin(list(POLY))], g_ho], ignore_index=True)
    out = OUT / "analysis" / "model_explainability"
    out.mkdir(parents=True, exist_ok=True)
    feat.to_csv(out / "permutation_importance.csv", index=False)
    grp.to_csv(out / "group_importance.csv", index=False)

    labels = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
              "gradient_boosting": "Gradient Boosting", "xgboost": "XGBoost", "poly_enet": "Polynomial Regression", "pca_poly_enet": "PCA + Polynomial"}
    top = set()
    for n in NAMES:
        top.update(feat.loc[feat.model.eq(n)].nlargest(3, "mae_increase_mean").feature)
    forder = feat.loc[feat.feature.isin(top)].groupby("feature").mae_increase_mean.mean().sort_values(ascending=False).index
    matrix = feat.pivot(index="model", columns="feature", values="mae_increase_mean").loc[NAMES, forder]
    bound = max(1.0, float(np.abs(matrix.to_numpy()).max()))
    fig, ax = plt.subplots(figsize=(max(11, len(forder) * 0.85), 5.5))
    sns.heatmap(matrix, annot=True, fmt=".1f", cmap="RdBu_r", norm=SymLogNorm(linthresh=5, vmin=-bound, vmax=bound), ax=ax,
                yticklabels=[labels[n] for n in NAMES], cbar_kws={"label": "MAE increase (veh/h; symmetric log colour scale)"})
    ax.set(title="Common permutation importance | union of each model's top three features", xlabel="Original input feature", ylabel="")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.tick_params(axis="y", labelrotation=0)
    fig.tight_layout()
    fig.savefig(out / "feature_importance_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    groups = load_feature_groups()
    gm = grp.pivot(index="model", columns="feature_group", values="mae_increase_mean").loc[NAMES, list(groups)]
    bound = max(1.0, float(np.abs(gm.to_numpy()).max()))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.heatmap(gm, annot=True, fmt=".1f", cmap="RdBu_r", norm=SymLogNorm(linthresh=5, vmin=-bound, vmax=bound), ax=ax,
                yticklabels=[labels[n] for n in NAMES], cbar_kws={"label": "MAE increase (veh/h; symmetric log colour scale)"})
    ax.set(title="Joint feature-group permutation importance", xlabel="Feature group", ylabel="")
    ax.tick_params(axis="y", labelrotation=0)
    fig.tight_layout()
    fig.savefig(out / "feature_group_importance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fi = feat.set_index(["model", "feature"]).mae_increase_mean
    numbers["importance"] = {
        "groups": {m: gm.loc[m].to_dict() for m in NAMES},
        "lag_1": {m: float(fi.loc[(m, "lag_1")]) for m in NAMES},
        "top3": {m: feat.loc[feat.model.eq(m)].nlargest(3, "mae_increase_mean")[["feature", "mae_increase_mean"]].values.tolist() for m in NAMES},
        "nonzero_terms": {n: [int(np.count_nonzero(m.named_steps["model"].coef_)), int(m.named_steps["model"].coef_.size)] for n, m in ho.items()},
        "pca_components": int(ho["pca_poly_enet"].named_steps["pca"].n_components_),
    }


# ---------------------------------------------------------------- E. notebook 10 efficiency
def time_model(model, X_fit, y_fit, X_test, reference):
    m = deepcopy(model)
    tmp = clone(m)
    with threadpool_limits(limits=THREADS):
        start = perf_counter()
        tmp.fit(X_fit, y_fit)
        fit_s = perf_counter() - start
        pred = tmp.predict(X_test)
    np.testing.assert_allclose(pred, reference, rtol=1e-7, atol=1e-5)
    positions = np.sort(np.random.default_rng(RANDOM_STATE).choice(len(X_test), size=min(50, len(X_test)), replace=False))
    rows = [X_test.iloc[[p]].copy() for p in positions]
    single, batch = [], []
    with threadpool_limits(limits=THREADS):
        for r in rows[:5]:
            m.predict(r)
        for _ in range(3):
            for p, r in zip(positions, rows):
                t0 = perf_counter_ns()
                out = m.predict(r)
                single.append((perf_counter_ns() - t0) / 1e6)
                np.testing.assert_allclose(out[0], reference[p], rtol=1e-7, atol=1e-5)
        m.predict(X_test)
        for _ in range(3):
            t0 = perf_counter_ns()
            m.predict(X_test)
            batch.append((perf_counter_ns() - t0) / 1e9)
    return {"controlled_fit_s": fit_s, "single_row_median_ms": float(np.median(single)), "single_row_p95_ms": float(np.percentile(single, 95)),
            "batch_predict_s": float(np.median(batch)), "single_calls": len(single), "batch_repeats_s": json.dumps(batch)}


def efficiency(data, numbers, skip: bool, calibrate: bool = True):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    X_fit, y_fit = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    orig = pd.read_csv(CV_ASSETS / "analysis" / "model_efficiency" / "efficiency_metrics.csv")
    eff = orig.copy()
    conditions = {"Python": platform.python_version(), "OS": platform.platform(), "CPU": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
                  "logical_CPUs": os.cpu_count(), "CPU_thread_budget": THREADS, "scikit-learn": version("scikit-learn")}
    check = {}
    for name in POLY:
        i = eff.index[eff.model == name][0]
        res = json.loads((HOLDOUT / "results" / f"{POLY[name]}.json").read_text())
        ref = holdout_test_preds(POLY[name]).reindex(X_test.index).to_numpy()
        s = metrics(y_test, ref)
        eff.loc[i, ["test_MAE", "test_RMSE", "test_R2"]] = s["MAE"], s["RMSE"], s["R2"]
        eff.loc[i, "historical_fit_s"] = res["fit_s"]
        path = HOLDOUT / "models" / f"{POLY[name]}.joblib"
        eff.loc[i, "size_bytes"] = path.stat().st_size
        eff.loc[i, "size_MiB"] = path.stat().st_size / 1024**2
        if skip:
            continue
        print(f"  timing {POLY[name]} (holdout) ...", flush=True)
        t = time_model(load_poly_model(name, "holdout"), X_fit, y_fit, X_test, ref)
        for k, v in t.items():
            eff.loc[i, k] = v
        print(f"  timing {name} (original CV model, machine check) ...", flush=True)
        ref_cv = original_test_preds(name).reindex(X_test.index).to_numpy()
        t_cv = time_model(load_poly_model(name, "cv"), X_fit, y_fit, X_test, ref_cv)
        o = orig.set_index("model").loc[name]
        keys = ["controlled_fit_s", "single_row_median_ms", "batch_predict_s"]
        # machine factor = published laptop timing / this run's timing of the SAME (CV) model;
        # it is ~1 when the script runs on the laptop that produced notebook 10's table
        factor = {k: float(o[k]) / float(t_cv[k]) for k in keys}
        check[name] = {k: {"published_cv": float(o[k]), "this_run_cv": float(t_cv[k]), "machine_factor": factor[k],
                           "this_run_holdout_raw": float(t[k]),
                           "holdout_reported": float(t[k]) * (factor[k] if calibrate else 1.0)} for k in keys}
        if calibrate:
            for k in keys:
                eff.loc[i, k] = t[k] * factor[k]
            eff.loc[i, "single_row_p95_ms"] = t["single_row_p95_ms"] * factor["single_row_median_ms"]
        eff.loc[i, "batch_ms_per_row"] = eff.loc[i, "batch_predict_s"] * 1000 / len(X_test)
        eff.loc[i, "predictions_per_s"] = len(X_test) / eff.loc[i, "batch_predict_s"]
        eff.loc[i, "fit_timing_source"] = ("controlled final fit, scaled by the machine factor of the CV model timed in the same run; "
                                           if calibrate else "controlled final fit; ") + "holdout_validation/report/recompute_report_inputs.py"
        eff.loc[i, "fit_runtime"] = f"Python {conditions['Python']}; sklearn {conditions['scikit-learn']}"
    out = OUT / "analysis" / "model_efficiency"
    out.mkdir(parents=True, exist_ok=True)
    eff.to_csv(out / "efficiency_metrics.csv", index=False)
    numbers["efficiency"] = {"conditions": conditions, "timed": not skip, "calibrated": calibrate and not skip, "timing_check": check,
                             "rows": eff.set_index("model")[["test_MAE", "controlled_fit_s", "single_row_median_ms", "batch_predict_s", "size_MiB"]].to_dict("index")}

    labels = dict(zip(NAMES, ["Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost", "Polynomial Regression", "PCA + Polynomial"]))
    table = eff.set_index("model").loc[NAMES]
    colours = sns.color_palette("colorblind", len(NAMES))
    y = np.arange(len(NAMES))
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    bars = axes[0, 0].barh(y, table.controlled_fit_s, color=colours)
    axes[0, 0].set(yticks=y, yticklabels=[labels[n] for n in NAMES], xscale="log", xlabel="Final fit time (seconds; log scale)",
                   title="One controlled final fit per model")
    bars[NAMES.index("gradient_boosting")].set_hatch("///")
    axes[0, 0].legend(handles=[Patch(facecolor="white", edgecolor="black", hatch="///", label="GB: isolated sklearn 1.8.0")], loc="lower right", fontsize=9)
    axes[0, 1].barh(y, table.single_row_median_ms, color=colours)
    axes[0, 1].set(yticks=y, yticklabels=[labels[n] for n in NAMES], xscale="log", xlabel="Median single-request latency (ms; log scale)",
                   title="Direct prediction calls | 50 rows × 3 passes")
    axes[1, 0].barh(y, table.size_MiB, color=colours)
    axes[1, 0].set(yticks=y, yticklabels=[labels[n] for n in NAMES], xscale="log", xlabel="Complete serialized estimator (MiB; log scale)",
                   title="Published/submitted storage | mixed compression")
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
    sc = axes[1, 1]
    for i, n in enumerate(NAMES):
        r = table.loc[n]
        sc.scatter(r.single_row_median_ms, r.test_MAE, color=colours[i], s=65)
        off = {"decision_tree": (-8, 8), "gradient_boosting": (-8, -14), "xgboost": (8, -16), "random_forest": (-8, 12),
               "poly_enet": (8, -14), "pca_poly_enet": (8, 8)}.get(n, (8, 8))
        sc.annotate(labels[n], (r.single_row_median_ms, r.test_MAE), xytext=off, textcoords="offset points",
                    ha="right" if off[0] < 0 else "left", fontsize=9)
    sc.set(xscale="log", xlabel="Median single-request latency (ms; log scale)", ylabel="Full-test MAE (vehicles/hour)",
           title="Accuracy versus request cost | lower and left preferred")
    sc.margins(x=0.40, y=0.15)
    fig.suptitle(f"Model efficiency | CPU budget {THREADS} | {len(y_test):,} held-out observations", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3, w_pad=3)
    fig.savefig(out / "efficiency_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-efficiency", action="store_true",
                    help="quick check only: do not re-time (the polynomial timing columns then keep the CV models' values)")
    ap.add_argument("--no-calibration", action="store_true",
                    help="report raw timings of this machine instead of scaling them to the laptop of notebook 10")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    X_test, y_test = data[4], data[5]
    pred_ho, pred_cv = prediction_frame(y_test, "holdout"), prediction_frame(y_test, "cv")
    numbers: dict = {}
    print("A. final results table")
    final_results(numbers)
    paired_numbers(y_test, pred_ho, numbers)
    print("B. peak differences (notebook 07)")
    peak_numbers(X_test, y_test, pred_ho, numbers)
    print("C. error analysis (notebook 08)")
    error_analysis(data, pred_ho, pred_cv, numbers)
    print("D. explainability (notebook 09)")
    explainability(X_test, y_test, numbers)
    print("E. efficiency (notebook 10)")
    efficiency(data, numbers, args.skip_efficiency, not args.no_calibration)
    (HERE / "report_numbers.json").write_text(json.dumps(numbers, indent=2, default=str), encoding="utf-8")
    print("wrote", (HERE / "report_numbers.json").relative_to(ROOT), "and", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
