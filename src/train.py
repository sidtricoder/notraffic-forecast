"""Benchmark every model on the same target, splits and metrics (ADR-010).

For each model:
1. Tune: ``N_ITER`` random settings from ``MODELS[name]["space"]``. Each is fitted on
   **train** (2012-16) and scored on **validation** (2017). The best validation MAE wins.
   The test set is never used here. A model whose registry entry has ``tune`` brings its

2. Final fit: the chosen settings are refitted on **train + validation** and scored
   once on **test** (2018). Stochastic models are refitted with seeds 0, 1, 2 and
   reported as mean ± std. The seed-0 model is saved.
   Every trial and final fit is cached in ``results/cache/`` as it finishes, so an
   interrupted run resumes where it stopped (models with results are skipped unless --force).
3. Saved: ``models/<name>.joblib``, ``results/<name>.json`` (settings, all trials,
   validation and test metrics, timings, size) and ``results/preds/<name>.csv``
   (validation predictions from the train-only fit, test predictions from the final fit).

Baselines go through the same path (nothing to tune).
``--report`` builds ``results/benchmark.csv`` / ``benchmark.md`` and ``results/segments.csv``,
including a day-block bootstrap of each model's gain over the best baseline.
It also exports every non-baseline model in the formats the notebooks write for the
Streamlit app (``export_dashboard``): rows in ``docs/assets/models/results.csv``,
``docs/assets/models/predictions/<name>_test.csv`` and ``models/<name>.json``.
Baselines are not exported; the model notebooks already write identical baseline rows.

Run:
    python -m src.train                    # everything, then the report
    python -m src.train --models xgboost   # a subset
    python -m src.train --report           # only rebuild the tables
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.model_selection import ParameterGrid, ParameterSampler

from src import evaluate as ev
from src.config import MODELS_DIR, RANDOM_STATE, ROOT, TARGET
from src.evaluate import BASELINES, bootstrap_improvement, metrics, segment_mae
from src.models import MODELS
from src.split import load_split

N_ITER = 30
warnings.filterwarnings("ignore", message="The total space of parameters")
SEEDS = [0, 1, 2]
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
CACHE = RESULTS / "cache"


def _load():
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = (load_split(s) for s in ("train", "val", "test"))
    return Xtr, ytr, Xva, yva, Xte, yte


def _latency_ms(model, X: pd.DataFrame) -> dict:
    t = time.perf_counter()
    model.predict(X)
    batch = (time.perf_counter() - t) / len(X) * 1000
    single = []
    for i in range(0, 50 * 37, 37):
        row = X.iloc[[i % len(X)]]
        t = time.perf_counter()
        model.predict(row)
        single.append((time.perf_counter() - t) * 1000)
    return {"batch_ms_per_row": batch, "single_row_ms": float(np.median(single))}




def _cache(name: str, kind: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"{name}_{kind}"


def _read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _append_jsonl(path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def run_model(name: str, data, n_iter: int = N_ITER) -> dict:
    """Tune, refit and save one model. Resumable: every trial and final fit is cached
    in ``results/cache/`` as soon as it finishes, so an interrupted run picks up where it stopped."""
    Xtr, ytr, Xva, yva, Xte, yte = data
    if name.startswith("baseline_"):
        spec = dict(family="Baseline", build=lambda p, s: BASELINES[name[9:]](), space={}, stochastic=False)
    else:
        spec = MODELS[name]

    # 1. tune: the model's own routine (e.g. k-fold CV on train) or, by default,
    #    random search fitted on train and scored on val
    if "tune" in spec:
        trials, params = spec["tune"](Xtr, ytr, _cache(name, "cv.jsonl"))
        print(f"  [{name}] chosen by CV: {params}", flush=True)
    else:
        space = spec["space"]
        if name in {"poly_enet", "pca_poly_enet"}:
            candidates = list(ParameterGrid(space))  # exhaustive 48-setting degree-1/2 grid
        else:
            candidates = list(ParameterSampler(space, n_iter=n_iter, random_state=RANDOM_STATE)) if space else [{}]
        tpath = _cache(name, "trials.jsonl")
        done = {json.dumps(t["params"], sort_keys=True, default=str): t for t in _read_jsonl(tpath)}
        trials = []
        for i, params in enumerate(candidates):
            key = json.dumps(params, sort_keys=True, default=str)
            if key not in done:
                t = time.perf_counter()
                m = spec["build"](params, SEEDS[0]).fit(Xtr, ytr)
                fit_s = time.perf_counter() - t
                n_terms = int(m.named_steps["poly"].n_output_features_) if "poly" in m.named_steps else Xtr.shape[1]
                done[key] = {"params": params, "n_terms": n_terms, "n_components": int(m.named_steps["pca"].n_components_) if "pca" in m.named_steps else None, "fit_s": fit_s, **metrics(yva, m.predict(Xva))}
                _append_jsonl(tpath, done[key])
                print(f"  [{name}] trial {i + 1}/{len(candidates)} val MAE {done[key]['MAE']:.1f}  ({fit_s:.1f}s)  {params}", flush=True)
            trials.append(done[key])
        if name in {"poly_enet", "pca_poly_enet"}:
            tuning_grid = pd.DataFrame([
                {"i": i, "n_terms": t.get("n_terms", 0), "degree": t["params"]["degree"], "l1": t["params"]["l1"],
                 "l2": t["params"]["l2"], "val_MAE": t["MAE"]}
                for i, t in enumerate(trials)
            ])
            chosen = ev.select_config(
                tuning_grid, score="val_MAE", tolerance=0.01,
                simplicity=[("degree", True), ("n_terms", True), ("l1", False), ("l2", False)],
            )
            params = trials[int(chosen["i"])]["params"]
        else:
            params = min(trials, key=lambda r: r["MAE"])["params"]

    # validation predictions of the chosen settings (train-only fit)
    vpath = _cache(name, "valpred.csv")
    if not vpath.exists():
        pd.Series(spec["build"](params, SEEDS[0]).fit(Xtr, ytr).predict(Xva), index=yva.index).to_csv(vpath)
    val_pred = pd.read_csv(vpath, index_col=0).iloc[:, 0].to_numpy()

    # 2. final fit on train + val, score on test
    Xfit, yfit = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
    seeds = SEEDS if spec["stochastic"] else SEEDS[:1]
    fpath, mpath, ppath = _cache(name, "final.jsonl"), MODELS_DIR / f"{name}.joblib", _cache(name, "testpred.csv")
    finals = {r["seed"]: r for r in _read_jsonl(fpath)}
    if SEEDS[0] in finals and not (mpath.exists() and ppath.exists()):
        finals.pop(SEEDS[0])  # seed-0 model or predictions missing: redo it
    for s in seeds:
        if s in finals:
            continue
        t = time.perf_counter()
        m = spec["build"](params, s).fit(Xfit, yfit)
        fit_s = time.perf_counter() - t
        pred = m.predict(Xte)
        if s == SEEDS[0]:
            MODELS_DIR.mkdir(exist_ok=True)
            joblib.dump(m, mpath, compress=3)
            pd.Series(pred, index=yte.index).to_csv(ppath)
        del m
        finals[s] = {"seed": s, "fit_s": fit_s, **metrics(yte, pred)}
        _append_jsonl(fpath, finals[s])
        print(f"  [{name}] final seed {s}: test MAE {finals[s]['MAE']:.1f}  ({fit_s:.1f}s)", flush=True)
    per_seed = [finals[s] for s in seeds]
    test_pred = pd.read_csv(ppath, index_col=0).iloc[:, 0].to_numpy()

    saved = joblib.load(mpath)
    keys = ["MAE", "RMSE", "R2", "MAPE_%", "WAPE", "fit_s"]
    out = {
        "name": name,
        "family": spec["family"],
        "best_params": params,
        "n_trials": len(trials),
        "val": {k: v for k, v in metrics(yva, val_pred).items() if k != "n"},
        "test_mean": {k: float(np.mean([r[k] for r in per_seed])) for k in keys},
        "test_std": {k: float(np.std([r[k] for r in per_seed])) for k in keys},
        "test_seeds": per_seed,
        "size_mb": mpath.stat().st_size / 1e6,
        **_latency_ms(saved, Xte),
        "trials": trials,
    }
    RESULTS.mkdir(exist_ok=True)
    PREDS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2, default=str))
    pd.concat([
        pd.DataFrame({"split": "val", "y": yva, "pred": val_pred}, index=yva.index),
        pd.DataFrame({"split": "test", "y": yte, "pred": test_pred}, index=yte.index),
    ]).to_csv(PREDS / f"{name}.csv")
    return out


ALL = [f"baseline_{b}" for b in BASELINES] + list(MODELS)


def export_dashboard(name: str, results_dir=None, preds_dir=None, models_dir=None, dashboard_dir=None) -> dict:
    """Write one benchmarked model in the dashboard's formats (same as ``src/boosting.py``).

    Reads ``results/<name>.json`` and ``results/preds/<name>.csv`` (nothing is refitted) and writes
    - val + test rows into ``docs/assets/models/results.csv`` (upsert by model and split)
    - ``docs/assets/models/predictions/<name>_test.csv`` (date_time, actual, pred)
    - ``models/<name>.json`` metadata next to ``models/<name>.joblib`` (features, params, metrics, efficiency)
    """
    results_dir = results_dir or RESULTS
    preds_dir = preds_dir or PREDS
    models_dir = models_dir or MODELS_DIR
    dashboard_dir = dashboard_dir or ev.RESULTS_DIR

    r = json.loads((results_dir / f"{name}.json").read_text())
    p = pd.read_csv(preds_dir / f"{name}.csv", index_col=0, parse_dates=True)
    val, test = p[p["split"] == "val"], p[p["split"] == "test"]
    model_path = models_dir / f"{name}.joblib"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = joblib.load(model_path)
    # record the scikit-learn version that trained the model, not the one exporting it
    trained_with = next((w.message.original_sklearn_version for w in caught
                         if isinstance(w.message, InconsistentVersionWarning)), sklearn.__version__)

    options = {**r["best_params"], "target_form": "level"}
    fit_s = r["test_mean"]["fit_s"]
    predict_s = r["batch_ms_per_row"] * len(test) / 1000
    val_row = ev.result_row(name, "val", val["y"], val["pred"], trained_on="train", **options)
    test_row = ev.result_row(name, "test", test["y"], test["pred"], trained_on="train+val",
                             fit_s=fit_s, predict_s=predict_s, **options)
    ev.save_results([val_row, test_row], dashboard_dir / "results.csv")

    pred_dir = dashboard_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"actual": test["y"], "pred": test["pred"]}).rename_axis("date_time").to_csv(
        pred_dir / f"{name}_test.csv")

    features = getattr(model, "feature_names_in_", None)
    pipeline = None
    if name == "pca_poly_enet":
        fitted = joblib.load(model_path)
        pipeline = {"steps": [step for step, _ in fitted.steps],
                    "pca_variance_threshold": float(fitted.named_steps["pca"].n_components) if isinstance(fitted.named_steps["pca"].n_components, float) else None,
                    "pca_components_fitted": int(fitted.named_steps["pca"].n_components_),
                    "polynomial_terms": int(fitted.named_steps["poly"].n_output_features_)}
    meta = {
        "model": name, "family": r["family"], "target_form": "level", "target": TARGET,
        "features": [str(f) for f in features] if features is not None else None,
        "trained_on": "train+val", "params": r["best_params"],
        **({"pipeline": pipeline} if pipeline is not None else {}),
        "sklearn_version": trained_with,
        "metrics": {row["split"]: {k: row[k] for k in ev.METRIC_COLS} for row in (val_row, test_row)},
        "efficiency": {"fit_s": fit_s, "predict_s": predict_s, "size_bytes": model_path.stat().st_size},
    }
    model_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def report() -> pd.DataFrame:
    res = {n: json.loads((RESULTS / f"{n}.json").read_text()) for n in ALL if (RESULTS / f"{n}.json").exists()}
    preds = {n: pd.read_csv(PREDS / f"{n}.csv", index_col=0, parse_dates=True) for n in res}
    bases = [n for n in res if n.startswith("baseline_")]
    best_base = min(bases, key=lambda n: res[n]["val"]["MAE"])  # chosen on validation, not test
    pb = preds[best_base].query("split == 'test'")

    rows, segs = [], []
    for n, r in res.items():
        p = preds[n].query("split == 'test'")
        boot = bootstrap_improvement(p["y"], p["pred"], pb["pred"]) if n != best_base else {}
        tm, ts = r["test_mean"], r["test_std"]
        rows.append({
            "model": n, "family": r["family"],
            "val_MAE": r["val"]["MAE"],
            "test_MAE": tm["MAE"], "test_MAE_std": ts["MAE"],
            "test_RMSE": tm["RMSE"], "test_R2": tm["R2"], "test_MAPE": tm["MAPE_%"], "test_WAPE": tm["WAPE"],
            "gain_vs_best_baseline": boot.get("mae_gain"), "gain_ci_low": boot.get("ci_low"),
            "gain_ci_high": boot.get("ci_high"), "gain_pct": boot.get("gain_pct"),
            "fit_s": tm["fit_s"], "single_row_ms": r["single_row_ms"], "size_mb": r["size_mb"],
        })
        for by in ("period", "daytype", "month"):
            for seg, v in segment_mae(p["y"], p["pred"], by).items():
                segs.append({"model": n, "by": by, "segment": seg, "MAE": v})
    table = pd.DataFrame(rows).sort_values("test_MAE").reset_index(drop=True)
    table.to_csv(RESULTS / "benchmark.csv", index=False)
    pd.DataFrame(segs).to_csv(RESULTS / "segments.csv", index=False)

    def f(x, d=1):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"

    lines = [
        f"Best baseline (chosen on validation MAE): `{best_base}`. Gain = MAE(best baseline) − MAE(model) on test, 95% day-block bootstrap CI.",
        "",
        "| Model | Family | Val MAE | Test MAE (± std) | RMSE | R² | MAPE ≥100 (%) | WAPE (%) | Gain vs baseline [95% CI] | Fit (s) | 1-row (ms) | Size (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        gain = "—" if pd.isna(r.gain_vs_best_baseline) else f"{f(r.gain_vs_best_baseline)} ({f(r.gain_pct)}%) [{f(r.gain_ci_low)}, {f(r.gain_ci_high)}]"
        std = f" ± {f(r.test_MAE_std)}" if r.test_MAE_std > 0 else ""
        lines.append(
            f"| `{r.model}` | {r.family} | {f(r.val_MAE)} | {f(r.test_MAE)}{std} | {f(r.test_RMSE)} | {f(r.test_R2, 3)} | "
            f"{f(r.test_MAPE)} | {f(r.test_WAPE)} | {gain} | {f(r.fit_s)} | {f(r.single_row_ms, 2)} | {f(r.size_mb, 2)} |"
        )
    (RESULTS / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    for n in res:
        if not n.startswith("baseline_"):
            export_dashboard(n)
            print(f"exported {n} to the dashboard (results.csv, predictions/, models/{n}.json)")
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help=f"subset of {ALL}")
    ap.add_argument("--n-iter", type=int, default=N_ITER)
    ap.add_argument("--report", action="store_true", help="only rebuild the result tables")
    ap.add_argument("--force", action="store_true", help="rerun models that already have results")
    a = ap.parse_args()
    if not a.report:
        data = _load()
        for n in a.models or ALL:
            if not a.force and (RESULTS / f"{n}.json").exists():
                continue
            print(f"== {n}", flush=True)
            t = time.perf_counter()
            run_model(n, data, a.n_iter)
            print(f"== {n} done in {time.perf_counter() - t:.0f}s", flush=True)
    report()


if __name__ == "__main__":
    main()
