"""Helper functions for the Streamlit UI (model discovery, What-If simulation, explainability)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, MODELS_DIR, TARGET
from src.evaluate import RESULTS_CSV, RESULTS_DIR, error_by_segment
from src.split import load_clean, load_feature_groups, load_split

ROLL_WINDOWS = (3, 6, 24)  # must match src/features.py


PREDICTIONS_DIR = RESULTS_DIR / "predictions"


def display_model_name(slug: str) -> str:
    return slug.replace("_", " ").title()


def discover_models(models_dir: Path = MODELS_DIR) -> dict[str, dict[str, Any]]:
    """Load every saved ``*.joblib`` model and optional ``*.json`` metadata."""
    found: dict[str, dict[str, Any]] = {}
    if not models_dir.exists():
        return found
    for path in sorted(models_dir.glob("*.joblib")):
        name = path.stem
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        found[name] = {
            "name": name,
            "display_name": display_model_name(name),
            "path": path,
            "model": joblib.load(path),
            "meta": meta,
        }
    return found


def load_results_table(path: Path = RESULTS_CSV) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_test_predictions(pred_dir: Path = PREDICTIONS_DIR) -> dict[str, pd.DataFrame]:
    """Load saved ``*_test.csv`` prediction files keyed by model name."""
    out: dict[str, pd.DataFrame] = {}
    if not pred_dir.exists():
        return out
    for path in sorted(pred_dir.glob("*_test.csv")):
        name = path.stem.removesuffix("_test")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        out[name] = df
    return out


def load_weather_categories() -> list[str]:
    features_meta = json.loads((DATA_PROCESSED / "features.json").read_text(encoding="utf-8"))
    return list(features_meta.get("weather_categories", []))


def infer_weather_main(row: pd.Series, categories: list[str]) -> str:
    for cat in categories:
        col = f"wx_prev_{cat.lower()}"
        if col in row.index and float(row[col]) >= 0.5:
            return cat
    return categories[0] if categories else "Clear"


def apply_what_if(
    row: pd.Series,
    categories: list[str],
    *,
    temp_c: float | None = None,
    rain_1h: float | None = None,
    snow_1h: float | None = None,
    clouds: float | None = None,
    weather_main: str | None = None,
    is_holiday: int | None = None,
    lag_1: float | None = None,
    history: pd.Series | None = None,
    timestamp: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return a single-row DataFrame with requested What-If overrides applied.

    ``lag_1`` is also the newest value in every rolling window, so when ``history``
    (hourly traffic, see ``load_traffic_series``) and the target ``timestamp`` are given,
    the rolling means and standard deviations are recomputed with the new last-hour value.
    Without them only ``lag_1`` changes, which leaves the row internally inconsistent.
    """
    modified = row.copy()
    if temp_c is not None and "temp_c_prev" in modified.index:
        modified["temp_c_prev"] = float(temp_c)
    if rain_1h is not None and "rain_1h_prev" in modified.index:
        modified["rain_1h_prev"] = float(rain_1h)
    if snow_1h is not None and "snow_1h_prev" in modified.index:
        modified["snow_1h_prev"] = float(snow_1h)
    if clouds is not None and "clouds_prev" in modified.index:
        modified["clouds_prev"] = float(clouds)
    if is_holiday is not None and "is_holiday" in modified.index:
        modified["is_holiday"] = int(is_holiday)
    if lag_1 is not None and "lag_1" in modified.index:
        modified["lag_1"] = float(lag_1)
        if history is not None and timestamp is not None:
            _recompute_rolling(modified, history, pd.Timestamp(timestamp), float(lag_1))

    if weather_main is not None:
        for cat in categories:
            col = f"wx_prev_{cat.lower()}"
            if col in modified.index:
                modified[col] = 1.0 if cat == weather_main else 0.0

    if "is_snow_prev" in modified.index:
        cur_wx = weather_main if weather_main is not None else infer_weather_main(modified, categories)
        cur_snow = float(modified.get("snow_1h_prev", 0.0))
        modified["is_snow_prev"] = 1.0 if (cur_wx == "Snow" or cur_snow > 0.0) else 0.0

    return modified.to_frame().T.astype(float)


def _recompute_rolling(modified: pd.Series, history: pd.Series, ts: pd.Timestamp, lag_1: float) -> None:
    """Rebuild ``roll_mean_w`` / ``roll_std_w`` (window T-w .. T-1) with T-1 set to ``lag_1``."""
    for w in ROLL_WINDOWS:
        mean_col, std_col = f"roll_mean_{w}", f"roll_std_{w}"
        if mean_col not in modified.index:
            continue
        idx = pd.date_range(ts - pd.Timedelta(hours=w), ts - pd.Timedelta(hours=1), freq="h")
        window = history.reindex(idx).astype(float)
        window.iloc[-1] = lag_1
        if window.isna().any():  # window reaches into a gap: keep the stored values
            continue
        modified[mean_col] = float(window.mean())
        if std_col in modified.index:
            modified[std_col] = float(window.std())


def load_traffic_series() -> pd.Series:
    """Hourly traffic from the cleaned data on a complete hourly index (NaN inside long gaps).

    Unlike a split, this keeps hours that are observed but not used as model rows, so a
    context plot shows the real series and breaks its line only where data is missing.
    """
    return load_clean()[TARGET].astype(float).asfreq("h")


def _named_features(est: Any, names: np.ndarray) -> set[str] | None:
    tree = getattr(est, "tree_", None)
    if tree is not None:
        return {str(names[i]) for i in tree.feature if i >= 0}
    if hasattr(est, "get_booster"):  # XGBoost
        try:
            scores = est.get_booster().get_score(importance_type="weight")
        except Exception:
            return None
        out = set()
        for key in scores:
            if key in set(map(str, names)):
                out.add(key)
            elif key.startswith("f") and key[1:].isdigit() and int(key[1:]) < len(names):
                out.add(str(names[int(key[1:])]))
        return out
    sub = getattr(est, "estimators_", None)
    if sub is not None:
        out: set[str] = set()
        for e in np.ravel(np.asarray(sub, dtype=object)):
            got = _named_features(e, names)
            if got is None:
                return None
            out |= got
        return out
    return None


def features_used(model_obj: Any) -> set[str] | None:
    """Input features a fitted model can respond to, or ``None`` if it may use all of them.

    Trees and tree ensembles only react to features they split on; a what-if change to any
    other input cannot move their forecast. ``ChangeFromLastHour`` always uses its anchor
    (``lag_1``) because the forecast is ``lag_1 + change``. Linear and PCA pipelines use every
    input, so they return ``None``.
    """
    inner, extra = model_obj, set()
    if hasattr(model_obj, "estimator_") and hasattr(model_obj, "anchor"):
        inner, extra = model_obj.estimator_, {model_obj.anchor}
    names = getattr(model_obj, "feature_names_in_", None)
    if names is None:
        names = getattr(inner, "feature_names_in_", None)
    if names is None:
        return None
    got = _named_features(inner, np.asarray(names))
    return None if got is None else got | extra


def _path_features(est: Any, X: pd.DataFrame, names: np.ndarray) -> set[str] | None:
    """Features tested on the decision path(s) of ``X`` (one row) through a tree or tree ensemble."""
    tree = getattr(est, "tree_", None)
    if tree is not None:
        # Trees inside ensembles were fitted without column names; give each what it expects.
        X_in = X if hasattr(est, "feature_names_in_") else X.to_numpy(dtype=np.float32)
        nodes = est.decision_path(X_in).indices
        return {str(names[tree.feature[n]]) for n in nodes if tree.feature[n] >= 0}
    sub = getattr(est, "estimators_", None)
    if sub is None:
        return None
    out: set[str] = set()
    for e in np.ravel(np.asarray(sub, dtype=object)):
        got = _path_features(e, X, names)
        if got is None:
            return None
        out |= got
    return out


def features_on_path(model_obj: Any, X_row: pd.DataFrame) -> set[str] | None:
    """Input features that decide this one forecast, or ``None`` if that can't be determined.

    A tree's forecast is the value of the leaf the row falls into, so with the other inputs
    held fixed, only features tested on the row's path through the tree can change it; any
    other input can take any value without effect. For ensembles this is the union over all
    trees. ``ChangeFromLastHour`` also always uses its anchor (``lag_1``). Linear models and
    XGBoost return ``None`` (use ``features_used`` instead).
    """
    inner, extra = model_obj, set()
    if hasattr(model_obj, "estimator_") and hasattr(model_obj, "anchor"):
        inner, extra = model_obj.estimator_, {model_obj.anchor}
    names = getattr(model_obj, "feature_names_in_", None)
    if names is None:
        names = getattr(inner, "feature_names_in_", None)
    if names is None:
        return None
    try:
        got = _path_features(inner, X_row[list(names)].astype(float), np.asarray(names))
    except Exception:
        return None
    return None if got is None else got | extra


def linear_effective_weights(model_obj: Any) -> dict[str, np.ndarray] | None:
    """Collapse ``Pipeline([StandardScaler?, PCA?, <linear model>])`` into one linear map.

    The pipeline predicts ``f(x) = b + w · x`` on the original features, with
    ``w = (PCA.components_.T @ coef) / scaler.scale_``. Returns ``weights`` (w, per original
    feature), ``center`` (the training mean the scaler learnt) and ``scale`` (training std),
    or ``None`` if the model is not such a pipeline.
    """
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if not isinstance(model_obj, Pipeline):
        return None
    *pre, (_, final) = model_obj.steps
    coef = getattr(final, "coef_", None)
    if coef is None:
        return None
    w = np.asarray(coef, dtype=float).reshape(-1)
    center = scale = None
    for _, step in reversed(pre):
        if isinstance(step, PCA):
            w = step.components_.T @ w
        elif isinstance(step, StandardScaler):
            if step.scale_ is not None:
                w = w / step.scale_
                scale = np.asarray(step.scale_, dtype=float)
            if step.mean_ is not None:
                center = np.asarray(step.mean_, dtype=float)
        elif step in (None, "passthrough"):
            continue
        else:
            return None
    n_features = len(w)
    return {
        "weights": w,
        "center": center if center is not None else np.zeros(n_features),
        "scale": scale if scale is not None else np.ones(n_features),
    }


def _contribution_frame(X_row: pd.DataFrame, values) -> pd.DataFrame:
    df = pd.DataFrame(
        {"feature": X_row.columns, "value": X_row.iloc[0].to_numpy(dtype=float),
         "shap_value": np.asarray(values, dtype=float).reshape(-1)}
    )
    df["abs_shap"] = df["shap_value"].abs()
    return df.sort_values("abs_shap", ascending=False).reset_index(drop=True)


def compute_single_shap(model_obj: Any, X_row: pd.DataFrame) -> tuple[pd.DataFrame, float, bool]:
    """Return (contributions_df, base_value, is_change_target) for a single-row prediction.

    Unwraps ``ChangeFromLastHour`` when present so SHAP explains the inner estimator's
    predicted change from ``lag_1`` (or traffic level if unwrapped).

    - Linear pipelines (scaler / PCA / linear regression): exact linear SHAP. Each feature
      contributes ``w_j * (x_j - training mean_j)`` and the base value is the prediction at
      the training mean, so ``base + sum(contributions)`` equals the model's output.
    - Tree models: ``shap.TreeExplainer``.
    Raises RuntimeError when a valid local explanation is unavailable. Native global
    feature importance is not a substitute for signed local contributions.
    """
    is_change = hasattr(model_obj, "estimator_") and hasattr(model_obj, "anchor")
    inner = model_obj.estimator_ if is_change else model_obj

    linear = linear_effective_weights(inner)
    if linear is not None:
        x = X_row.iloc[0].to_numpy(dtype=float)
        vals = linear["weights"] * (x - linear["center"])
        base = float(np.asarray(inner.predict(X_row), dtype=float)[0] - vals.sum())
        return _contribution_frame(X_row, vals), base, is_change

    try:
        import shap

        explainer = shap.TreeExplainer(inner)
        sv = explainer.shap_values(X_row)
        base = float(np.asarray(explainer.expected_value, dtype=float).reshape(-1)[0])
        values = np.asarray(sv, dtype=float).reshape(-1)
        if len(values) != X_row.shape[1] or not np.isfinite(values).all() or not np.isfinite(base):
            raise ValueError("explainer returned invalid local contributions")
        return _contribution_frame(X_row, sv), base, is_change
    except Exception as exc:
        raise RuntimeError(f"Local Tree SHAP unavailable for {type(inner).__name__}: {exc}") from exc


def build_segment_comparison(
    X_test: pd.DataFrame,
    preds: dict[str, pd.DataFrame],
    by: str,
) -> pd.DataFrame:
    """Compute MAE per segment across all available saved test predictions."""
    frames = []
    for name, df in preds.items():
        seg = error_by_segment(X_test, df["actual"], df["pred"], by)[["MAE"]]
        seg = seg.rename(columns={"MAE": display_model_name(name)})
        frames.append(seg)
    if "lag_1" in X_test.columns and preds:
        first_actual = next(iter(preds.values()))["actual"]
        pers = error_by_segment(X_test, first_actual, X_test["lag_1"], by)[["MAE"]]
        frames.append(pers.rename(columns={"MAE": "Baseline: Persistence"}))
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()
