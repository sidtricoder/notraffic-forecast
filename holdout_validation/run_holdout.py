"""Polynomial Elastic Net and PCA + Polynomial Elastic Net, tuned on the 2017 validation year
(no k-fold cross-validation).

This is a separate experiment. When it was run, the main models (``poly_enet`` and ``pca_poly_enet``,
src/poly_enet.py, ADR-016) picked their settings by 5-fold CV on train. Since 2026-12-01 the main pipeline
uses this validation-year protocol (``poly_enet.val_tune``); the CV models are archived in ``cv_original/``.
Everything this script writes goes into ``holdout_validation/``.

Models
    poly_enet_holdout      StandardScaler -> PolynomialFeatures(d) -> StandardScaler -> ElasticNet
    pca_poly_enet_holdout  StandardScaler -> PCA -> PolynomialFeatures(d) -> StandardScaler -> ElasticNet
The pipelines are the same ones the CV models use (``src.poly_enet.build``), and so is the grid:
    degree 1, 2, 3
    l1     100, 30, 10, 3, 1, 0.3
    l2     0, 0.001, 0.01, 0.1
    PCA    keep 80 / 90 / 95 / 99 / 99.9 % of the variance (PCA model only)

Protocol
1. Tune: every setting is fitted on train (2012-16) and scored on validation (2017).
   Scalers and PCA are fitted on train only.
2. Select with the same rule as the CV models (ADR-010): among settings within 1 % of the
   best validation MAE, take the simplest (fewest polynomial terms, then the strongest
   penalties).
3. Final fit: refit the chosen setting on train + validation (2012-17) and score once on
   test (2018).
The same is also done for the best setting *of each degree*, so degrees 1, 2 and 3 can be
compared on test.

Outputs (all in holdout_validation/)
    results/<model>.json             chosen settings, validation and test metrics, timings
    results/<model>_trials.csv       every setting with its validation score
    results/<model>_by_degree.csv    the best setting of each degree, validation and test
    results/preds/<model>.csv        validation (train-only fit) and test predictions
    models/<model>.joblib            the final model (train + validation fit)
    cache/                           resumable caches (delete to rerun from scratch)

Run from the project root:
    python holdout_validation/run_holdout.py
    python holdout_validation/run_holdout.py --models poly_enet_holdout
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402

from src import poly_enet as pe  # noqa: E402  (read-only reuse of the original pipeline)
from src.evaluate import metrics, select_config  # noqa: E402
from src.models import PCA_VARIANCE  # noqa: E402
from src.split import load_split  # noqa: E402

RESULTS = HERE / "results"
PREDS = RESULTS / "preds"
MODELS = HERE / "models"
CACHE = HERE / "cache"

DEGREES = [1, 2, 3]
SPECS = {
    "poly_enet_holdout": {"family": "Polynomial", "components": [None],
                          "label": "Polynomial Regression (Elastic Net), holdout-tuned"},
    "pca_poly_enet_holdout": {"family": "PCA", "components": PCA_VARIANCE,
                              "label": "PCA + Polynomial Regression (Elastic Net), holdout-tuned"},
}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def _key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


# ---------------------------------------------------------------- 1. tune on validation
def tune(name: str, Xtr, ytr, Xva, yva) -> pd.DataFrame:
    """Score every (n_components, degree, l1, l2) fitted on train, on validation. Cached."""
    comps = SPECS[name]["components"]
    path = CACHE / f"{name}_val_trials.jsonl"
    done = {(r["n_components"], r["degree"], r["l1"], r["l2"]): r for r in _read_jsonl(path)}
    for c in comps:
        for d in DEGREES:
            if all((c, d, l1, l2) in done for l1 in pe.L1_GRID for l2 in pe.L2_GRID):
                continue
            t = time.perf_counter()
            # one train fit per (l1, l2), sharing the design and Gram matrix (src/poly_enet.py)
            preds = pe.fold_predictions(Xtr, ytr, Xva, d, pe.L1_GRID, pe.L2_GRID, c)
            k = preds.pop("k")
            for (l1, l2), (p, n_iter, fit_s) in preds.items():
                rec = {"n_components": c, "pca_k": k, "n_terms": pe.n_terms(k, d), "degree": d,
                       "l1": l1, "l2": l2, "n_iter": n_iter, "converged": n_iter < pe.MAX_ITER,
                       "fit_s": fit_s, **{f"val_{m}": v for m, v in metrics(yva, p).items() if m != "n"}}
                done[(c, d, l1, l2)] = rec
                _append_jsonl(path, rec)
            best = min(done[(c, d, l1, l2)]["val_MAE"] for l1 in pe.L1_GRID for l2 in pe.L2_GRID)
            pca = "" if c is None else f"PCA {c} ({k} comp.) "
            print(f"  [{name}] {pca}degree {d}: best val MAE {best:.1f}  ({time.perf_counter() - t:.0f}s)",
                  flush=True)
    rows = [done[(c, d, l1, l2)] for c in comps for d in DEGREES for l1 in pe.L1_GRID for l2 in pe.L2_GRID]
    return pd.DataFrame(rows)


def choose(trials: pd.DataFrame) -> dict:
    """ADR-010 rule, as in the CV models: within 1 % of the best val MAE, the simplest wins."""
    row = select_config(trials.reset_index(drop=True), score="val_MAE", tolerance=pe.TOLERANCE,
                        simplicity=pe.SIMPLICITY)
    params = {"degree": int(row["degree"]), "l1": float(row["l1"]), "l2": float(row["l2"])}
    if pd.notna(row["n_components"]):
        params = {"n_components": float(row["n_components"]), **params}
    return params


# ---------------------------------------------------------------- 2. fits
def fit_and_predict(name: str, params: dict, Xfit, yfit, Xpred, kind: str) -> tuple[np.ndarray, dict]:
    """``build(params)`` fitted on (Xfit, yfit), predictions for Xpred. Cached by (params, kind).
    ``kind`` is "val" (train-only fit) or "test" (train + validation fit)."""
    tag = f"{kind}_" + "_".join(f"{k}{v}" for k, v in sorted(params.items()))
    ppath = CACHE / f"{name}_{tag}.csv"
    mpath = CACHE / f"{name}_{tag}.json"
    if ppath.exists() and mpath.exists():
        return pd.read_csv(ppath, index_col=0).iloc[:, 0].to_numpy(), json.loads(mpath.read_text())
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = pe.build(params).fit(Xfit, yfit)
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(Xpred)
    predict_s = time.perf_counter() - t
    pca = model.named_steps.get("pca")
    info = {"fit_s": fit_s, "predict_s": predict_s, "n_iter": int(model.named_steps["model"].n_iter_),
            "pca_components": int(pca.n_components_) if pca is not None else None}
    pd.Series(pred, index=Xpred.index).to_csv(ppath)
    mpath.write_text(json.dumps(info))
    if kind == "test":
        (CACHE / f"{name}_{tag}.joblib").unlink(missing_ok=True)
        joblib.dump(model, CACHE / f"{name}_{tag}.joblib", compress=3)
    print(f"  [{name}] {kind} fit {params}: {fit_s:.1f}s", flush=True)
    return pred, info


def run(name: str, data) -> dict:
    Xtr, ytr, Xva, yva, Xte, yte = data
    print(f"[{name}] tuning on validation (2017)", flush=True)
    trials = tune(name, Xtr, ytr, Xva, yva)
    trials.sort_values("val_MAE").to_csv(RESULTS / f"{name}_trials.csv", index=False)
    params = choose(trials)
    best_raw = trials.loc[trials["val_MAE"].idxmin()]
    print(f"  [{name}] chosen: {params}", flush=True)

    Xfit, yfit = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])

    # best setting of every degree (the overall choice is one of these or is added below)
    by_degree = []
    for d in DEGREES:
        p = choose(trials[trials["degree"] == d])
        vp, _ = fit_and_predict(name, p, Xtr, ytr, Xva, "val")
        tp, ti = fit_and_predict(name, p, Xfit, yfit, Xte, "test")
        tr = trials[(trials["degree"] == d) & (trials["l1"] == p["l1"]) & (trials["l2"] == p["l2"])]
        if "n_components" in p:
            tr = tr[tr["n_components"] == p["n_components"]]
        by_degree.append({
            "model": name, **p, "pca_components": ti["pca_components"], "n_terms": int(tr["n_terms"].iloc[0]),
            **{f"val_{m}": v for m, v in metrics(yva, vp).items() if m != "n"},
            **{f"test_{m}": v for m, v in metrics(yte, tp).items() if m != "n"},
            "fit_s": ti["fit_s"], "predict_s": ti["predict_s"],
        })
    pd.DataFrame(by_degree).to_csv(RESULTS / f"{name}_by_degree.csv", index=False)

    # the overall choice
    val_pred, _ = fit_and_predict(name, params, Xtr, ytr, Xva, "val")
    test_pred, info = fit_and_predict(name, params, Xfit, yfit, Xte, "test")
    tag = "test_" + "_".join(f"{k}{v}" for k, v in sorted(params.items()))
    MODELS.mkdir(exist_ok=True)
    (MODELS / f"{name}.joblib").write_bytes((CACHE / f"{name}_{tag}.joblib").read_bytes())

    out = {
        "name": name,
        "label": SPECS[name]["label"],
        "family": SPECS[name]["family"],
        "tuning": "fitted on train (2012-16), scored on validation (2017); no cross-validation",
        "selection": "ADR-010: within 1% of the best validation MAE, fewest polynomial terms, "
                     "then strongest l1, then strongest l2",
        "best_params": params,
        "best_raw_val_params": {k: (None if pd.isna(best_raw[k]) else float(best_raw[k]))
                                for k in ("n_components", "degree", "l1", "l2")},
        "best_raw_val_MAE": float(best_raw["val_MAE"]),
        "pca_components": info["pca_components"],
        "n_trials": int(len(trials)),
        "n_trials_not_converged": int((~trials["converged"]).sum()),
        "trained_on": "train+val",
        "val": {k: v for k, v in metrics(yva, val_pred).items() if k != "n"},
        "test": {k: v for k, v in metrics(yte, test_pred).items() if k != "n"},
        "fit_s": info["fit_s"],
        "predict_s": info["predict_s"],
        "final_n_iter": info["n_iter"],
        "size_mb": (MODELS / f"{name}.joblib").stat().st_size / 1e6,
    }
    (RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2, default=str))
    pd.concat([
        pd.DataFrame({"split": "val", "y": yva, "pred": val_pred}, index=yva.index),
        pd.DataFrame({"split": "test", "y": yte, "pred": test_pred}, index=yte.index),
    ]).to_csv(PREDS / f"{name}.csv")
    print(f"  [{name}] val MAE {out['val']['MAE']:.1f}  test MAE {out['test']['MAE']:.1f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(SPECS), default=list(SPECS))
    args = ap.parse_args()
    for p in (RESULTS, PREDS, MODELS, CACHE):
        p.mkdir(parents=True, exist_ok=True)
    data = []
    for s in ("train", "val", "test"):
        X, y, _ = load_split(s)
        data += [X, y]
    for name in args.models:
        run(name, tuple(data))


if __name__ == "__main__":
    main()
