"""Shared validation sweep and artifact export for the boosting notebooks."""
import json
from time import perf_counter

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from src import evaluate as ev
from src.config import MODELS_DIR, TARGET
from src.models import ChangeFromLastHour
from src.split import load_split


def make_model(estimator, params, target_form):
    model = clone(estimator).set_params(**params)
    return ChangeFromLastHour(model) if target_form == "change" else model


def tune(estimator, grid, depth_param, X_train, y_train, X_val, y_val):
    """Compare the level and change targets on the same validation hours."""
    rows = []
    for params in ParameterGrid(grid):
        for form in ("level", "change"):
            model = make_model(estimator, params, form).fit(X_train, y_train)
            scores = ev.metrics(y_val, model.predict(X_val))
            rows.append({**params, "target_form": form, **{f"val_{k}": v for k, v in scores.items()}})
    trials = pd.DataFrame(rows)
    winner = ev.select_config(trials, simplicity=[("n_estimators", True), (depth_param, True)])
    # Retrieve native Python parameter values, including integer depths.
    params = {key: next(v for v in values if v == winner[key]) for key, values in grid.items()}
    return trials, params, winner["target_form"]


def evaluate_selected(name, estimator, params, form, X_train, y_train, X_val, y_val):
    """Score the locked configuration and write outputs in the dashboard's formats."""
    model = make_model(estimator, params, form)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    start = perf_counter()
    model.fit(X_full, y_full)
    fit_s = perf_counter() - start
    X_test, y_test, _ = load_split("test")
    start = perf_counter()
    test_pred = model.predict(X_test)
    predict_s = perf_counter() - start

    options = {**params, "target_form": form}
    val = ev.result_row(name, "val", y_val, val_pred, trained_on="train", **options)
    test = ev.result_row(name, "test", y_test, test_pred, trained_on="train+val",
                         fit_s=fit_s, predict_s=predict_s, **options)
    rows = [val, test]
    for split, X_fit, y_fit, X, y in [
        ("val", X_train, y_train, X_val, y_val),
        ("test", X_full, y_full, X_test, y_test),
    ]:
        for baseline, pred in ev.baseline_predictions(X_fit, y_fit, X).items():
            rows.append(ev.result_row(f"baseline_{baseline}", split, y, pred))

    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    meta = {
        "model": name, "target_form": form, "target": TARGET,
        "features": list(X_train.columns), "trained_on": "train+val",
        "params": params, "sklearn_version": sklearn.__version__,
        "metrics": {row["split"]: {k: row[k] for k in ev.METRIC_COLS} for row in (val, test)},
        "efficiency": {"fit_s": fit_s, "predict_s": predict_s, "size_bytes": path.stat().st_size},
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    prediction_dir = ev.RESULTS_DIR / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"actual": y_test, "pred": test_pred}).to_csv(prediction_dir / f"{name}_test.csv")
    return ev.save_results(rows)
