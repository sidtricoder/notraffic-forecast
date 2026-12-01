"""Polynomial features + Elastic Net, optionally after PCA, tuned on the 2017 validation year (ADR-016).

Model (``poly_enet``, degree 2 or 3):
    StandardScaler -> PolynomialFeatures(degree) -> StandardScaler -> ElasticNet
With PCA first (``pca_poly_enet``):
    StandardScaler -> PCA(n_components) -> PolynomialFeatures(degree) -> StandardScaler -> ElasticNet
Degree 1 skips the expansion, so it stays a plain linear model the dashboard can explain exactly.

Penalty, with a separate strength for the lasso (L1) and ridge (L2) parts:
    (1 / 2n) * ||y - Xw||^2  +  l1 * ||w||_1  +  (l2 / 2) * ||w||_2^2
scikit-learn's ElasticNet writes the same penalty as
    alpha * l1_ratio * ||w||_1  +  alpha * (1 - l1_ratio) / 2 * ||w||_2^2
so alpha = l1 + l2 and l1_ratio = l1 / (l1 + l2). l2 = 0 is the lasso.

Tuning (``val_tune``, used by ``src/train.py``): every (n_components, degree, l1, l2) in the
grid is fitted on train (2012-16) and scored once on validation (2017), the same protocol
as every other model (ADR-010). Scalers and PCA are fitted on train only.
Selection follows ADR-010: among settings within 1% of the best validation MAE, take the
simplest: fewest polynomial terms (PCA components and degree together), then the
strongest penalties.

``cv_tune`` (5-fold cross-validation on train with contiguous, unshuffled folds) was the
earlier tuning method. It is kept for reference and for the comparison in
``holdout_validation/``; the pipeline no longer uses it.

Speed: degree 3 expands 36 features into 9,138 columns. For each (n_components, degree)
the Gram matrix X^T X is computed once and shared by every (l1, l2) fit, and the fits are
warm-started from the strongest to the weakest L1 penalty. Results are cached per
(n_components, degree) so an interrupted run resumes.
"""
from __future__ import annotations

import json
import time
import warnings
from math import comb

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.evaluate import metrics, select_config

DEGREES = [1, 2, 3]
L1_GRID = [100.0, 30.0, 10.0, 3.0, 1.0, 0.3]  # strongest first (warm-start order)
L2_GRID = [0.0, 0.001, 0.01, 0.1]
N_FOLDS = 5
MAX_ITER = 5000  # tuning cap: keeps the grid search bounded (slow fits are the weak-penalty losers)
FINAL_MAX_ITER = 100_000  # final refits (build): in practice run until the tolerance is met
TOL = 1e-4
TOLERANCE = 0.01  # ADR-010 selection rule
SIMPLICITY = [("n_terms", True), ("l1", False), ("l2", False)]
PCA_SEED = 0


def _enet_args(l1: float, l2: float, max_iter: int | None = None) -> dict:
    if l1 <= 0 or l2 < 0:
        raise ValueError(f"need l1 > 0 and l2 >= 0, got l1={l1}, l2={l2}")
    alpha = l1 + l2
    return {"alpha": alpha, "l1_ratio": l1 / alpha, "max_iter": max_iter or MAX_ITER, "tol": TOL}


def n_terms(n_inputs: int, degree: int) -> int:
    """Columns after ``PolynomialFeatures(degree, include_bias=False)`` on ``n_inputs`` columns."""
    return comb(n_inputs + degree, degree) - 1


def build(params: dict, seed: int | None = None) -> Pipeline:
    """Unfitted pipeline for ``{"degree", "l1", "l2"}`` plus optional ``"n_components"`` (PCA).
    Used for the final refits, so it allows ``FINAL_MAX_ITER`` passes (tuning uses ``MAX_ITER``).
    ``seed`` is unused: the fit is deterministic."""
    degree, l1, l2 = int(params["degree"]), float(params["l1"]), float(params["l2"])
    k = params.get("n_components")
    steps = [("scale_in" if (degree > 1 or k is not None) else "scale", StandardScaler())]
    if k is not None:
        steps += [("pca", PCA(n_components=k, random_state=PCA_SEED))]
    if degree > 1:
        steps += [("poly", PolynomialFeatures(degree, include_bias=False))]
    if degree > 1 or k is not None:
        steps += [("scale", StandardScaler(copy=False))]  # penalise every term on the same scale
    big = degree > 1
    steps += [("model", ElasticNet(**_enet_args(l1, l2, FINAL_MAX_ITER),
                                   **({"precompute": True, "copy_X": False} if big else {})))]
    return Pipeline(steps)


def _design(Xa, Xb, degree: int, n_components=None) -> tuple[np.ndarray, np.ndarray, int]:
    """The matrix ``build`` feeds to ElasticNet, for fitting rows ``Xa`` and held-out rows ``Xb``,
    plus the number of inputs to the expansion. Every step is fitted on ``Xa`` only, and the
    fitting matrix comes out exactly centred."""
    s_in = StandardScaler().fit(Xa)
    za, zb = s_in.transform(Xa), s_in.transform(Xb)
    if n_components is not None:
        pca = PCA(n_components=n_components, random_state=PCA_SEED).fit(za)
        za, zb = pca.transform(za), pca.transform(zb)
    k = za.shape[1]
    if degree > 1:
        poly = PolynomialFeatures(degree, include_bias=False).fit(za)
        za, zb = poly.transform(za), poly.transform(zb)
    if degree > 1 or n_components is not None:
        s2 = StandardScaler(copy=False).fit(za)
        za, zb = s2.transform(za), s2.transform(zb)
    return za, zb, k


def fold_predictions(Xa, ya, Xb, degree: int, l1_grid=None, l2_grid=None, n_components=None) -> dict:
    """Fit every (l1, l2) on rows ``Xa`` and predict rows ``Xb``.

    Same result as ``build(params).fit(Xa, ya).predict(Xb)``, but the Gram matrix is built
    once and each fit starts from the previous solution. Returns
    ``{(l1, l2): (predictions, n_iter, fit_seconds)}`` and stores the number of expansion
    inputs (PCA components kept) under the key ``"k"``.
    """
    l1_grid = sorted(l1_grid or L1_GRID, reverse=True)
    l2_grid = l2_grid or L2_GRID
    za, zb, k = _design(Xa, Xb, degree, n_components)
    ya = np.asarray(ya, dtype=float)
    y_mean = ya.mean()
    yc = ya - y_mean  # za is centred, so the intercept is the mean of y
    gram = za.T @ za
    out = {"k": k}
    for l2 in l2_grid:
        model = ElasticNet(fit_intercept=False, precompute=gram, warm_start=True)
        for l1 in l1_grid:
            model.set_params(**_enet_args(l1, l2))
            t = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)  # recorded through n_iter
                model.fit(za, yc)
            out[(l1, l2)] = (zb @ model.coef_ + y_mean, int(model.n_iter_), time.perf_counter() - t)
    return out


def _read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def cv_tune(X: pd.DataFrame, y: pd.Series, cache_path, degrees=None, l1_grid=None, l2_grid=None,
            components=None, n_folds: int = N_FOLDS) -> tuple[list[dict], dict]:
    """5-fold CV over the (n_components, degree, l1, l2) grid. Returns ``(trials, chosen params)``.

    ``components`` lists PCA settings (int = components, float = share of variance kept);
    ``None`` means no PCA. Each trial has the mean and std of the fold MAEs, the mean fold
    RMSE / R², the mean number of polynomial terms, the total fit time and whether every
    fold converged within ``MAX_ITER``.
    """
    degrees = degrees or DEGREES
    l1_grid, l2_grid = l1_grid or L1_GRID, l2_grid or L2_GRID
    comps = list(components) if components else [None]
    folds = list(KFold(n_splits=n_folds, shuffle=False).split(X))
    done = {(r.get("n_components"), r["degree"], r["fold"], r["l1"], r["l2"]): r for r in _read_jsonl(cache_path)}
    for c in comps:
        for d in degrees:
            for f, (a, b) in enumerate(folds):
                if all((c, d, f, l1, l2) in done for l1 in l1_grid for l2 in l2_grid):
                    continue
                t = time.perf_counter()
                preds = fold_predictions(X.iloc[a], y.iloc[a], X.iloc[b], d, l1_grid, l2_grid, c)
                k = preds.pop("k")
                with open(cache_path, "a") as fh:
                    for (l1, l2), (p, n_iter, fit_s) in preds.items():
                        rec = {"n_components": c, "k": k, "n_terms": n_terms(k, d), "degree": d, "fold": f,
                               "l1": l1, "l2": l2, "n_iter": n_iter, "fit_s": fit_s, **metrics(y.iloc[b], p)}
                        done[(c, d, f, l1, l2)] = rec
                        fh.write(json.dumps(rec) + "\n")
                best = min(p_mae for p_mae in (done[(c, d, f, l1, l2)]["MAE"] for l1 in l1_grid for l2 in l2_grid))
                pca = "" if c is None else f"PCA {c} ({k} comp.) "
                print(f"  [cv] {pca}degree {d} fold {f + 1}/{n_folds}: best MAE {best:.1f} "
                      f"({time.perf_counter() - t:.0f}s)", flush=True)

    trials = []
    for c in comps:
        for d in degrees:
            for l1 in l1_grid:
                for l2 in l2_grid:
                    rs = [done[(c, d, f, l1, l2)] for f in range(n_folds)]
                    maes = [r["MAE"] for r in rs]
                    ks = [r.get("k", X.shape[1]) for r in rs]
                    params = {"degree": d, "l1": l1, "l2": l2}
                    if c is not None:
                        params = {"n_components": c, **params}
                    trials.append({
                        "params": params,
                        "cv_MAE": float(np.mean(maes)), "cv_MAE_std": float(np.std(maes)),
                        "cv_RMSE": float(np.mean([r["RMSE"] for r in rs])),
                        "cv_R2": float(np.mean([r["R2"] for r in rs])),
                        "fold_MAE": maes,
                        "pca_k": float(np.mean(ks)),
                        "n_terms": float(np.mean([n_terms(k, d) for k in ks])),
                        "fit_s": float(sum(r["fit_s"] for r in rs)),
                        "converged": all(r["n_iter"] < MAX_ITER for r in rs),
                    })
    grid = pd.DataFrame([{"i": i, "n_terms": t["n_terms"], "l1": t["params"]["l1"], "l2": t["params"]["l2"],
                          "cv_MAE": t["cv_MAE"]} for i, t in enumerate(trials)])
    best = select_config(grid, score="cv_MAE", tolerance=TOLERANCE, simplicity=SIMPLICITY)
    return trials, dict(trials[int(best["i"])]["params"])


def val_tune(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, cache_path,
             degrees=None, l1_grid=None, l2_grid=None, components=None) -> tuple[list[dict], dict]:
    """Fit every (n_components, degree, l1, l2) on train, score it on validation, pick one by ADR-010.

    Returns ``(trials, chosen params)``. ``components`` lists PCA settings (float = share of
    the variance kept); ``None`` means no PCA. Each trial has the validation metrics, the
    number of polynomial terms, the number of PCA components kept, the fit time and whether
    the fit converged within ``MAX_ITER``. Cached per trial in ``cache_path`` (JSON lines).
    """
    degrees = degrees or DEGREES
    l1_grid, l2_grid = l1_grid or L1_GRID, l2_grid or L2_GRID
    comps = list(components) if components else [None]
    done = {(r.get("n_components"), r["degree"], r["l1"], r["l2"]): r for r in _read_jsonl(cache_path)}
    for c in comps:
        for d in degrees:
            if all((c, d, l1, l2) in done for l1 in l1_grid for l2 in l2_grid):
                continue
            t = time.perf_counter()
            preds = fold_predictions(X_train, y_train, X_val, d, l1_grid, l2_grid, c)
            k = preds.pop("k")
            with open(cache_path, "a") as fh:
                for (l1, l2), (p, n_iter, fit_s) in preds.items():
                    rec = {"n_components": c, "k": k, "n_terms": n_terms(k, d), "degree": d, "l1": l1, "l2": l2,
                           "n_iter": n_iter, "converged": n_iter < MAX_ITER, "fit_s": fit_s, **metrics(y_val, p)}
                    done[(c, d, l1, l2)] = rec
                    fh.write(json.dumps(rec) + "\n")
            best = min(done[(c, d, l1, l2)]["MAE"] for l1 in l1_grid for l2 in l2_grid)
            pca = "" if c is None else f"PCA {c} ({k} comp.) "
            print(f"  [val] {pca}degree {d}: best validation MAE {best:.1f} ({time.perf_counter() - t:.0f}s)", flush=True)

    trials = []
    for c in comps:
        for d in degrees:
            for l1 in l1_grid:
                for l2 in l2_grid:
                    r = done[(c, d, l1, l2)]
                    params = {"degree": d, "l1": l1, "l2": l2}
                    if c is not None:
                        params = {"n_components": c, **params}
                    trials.append({"params": params, "val_MAE": r["MAE"], "val_RMSE": r["RMSE"], "val_R2": r["R2"],
                                   "val_MAPE_%": r["MAPE_%"], "pca_k": r["k"], "n_terms": r["n_terms"],
                                   "fit_s": r["fit_s"], "n_iter": r["n_iter"], "converged": r["converged"]})
    grid = pd.DataFrame([{"i": i, "n_terms": t["n_terms"], "l1": t["params"]["l1"], "l2": t["params"]["l2"],
                          "val_MAE": t["val_MAE"]} for i, t in enumerate(trials)])
    best = select_config(grid, score="val_MAE", tolerance=TOLERANCE, simplicity=SIMPLICITY)
    return trials, dict(trials[int(best["i"])]["params"])
