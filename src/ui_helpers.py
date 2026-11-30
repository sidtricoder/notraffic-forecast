"""Helper functions for the Streamlit UI (model discovery, What-If simulation, explainability)."""
from __future__ import annotations

import json
import warnings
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
TRAINED_MODELS = ("decision_tree", "random_forest", "adaboost", "gradient_boosting", "xgboost", "poly_enet", "pca_poly_enet")
BASELINE_MODELS = ("baseline_persistence", "baseline_seasonal_naive", "baseline_hour_dow_mean")


def display_model_name(slug: str) -> str:
    return {
        "decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
        "gradient_boosting": "Gradient Boosting", "xgboost": "XGBoost",
        "poly_enet": "Polynomial Regression (Elastic Net)", "pca_poly_enet": "PCA + Polynomial Regression (Elastic Net)",
        "baseline_persistence": "Baseline: Persistence", "baseline_seasonal_naive": "Baseline: Seasonal Naive",
        "baseline_hour_dow_mean": "Baseline: Hour × Weekday Mean",
    }.get(slug, slug.replace("_", " ").title())


def _issue(message: str, issues: list[str] | None) -> None:
    if issues is not None:
        issues.append(message)
    else:
        warnings.warn(message, RuntimeWarning, stacklevel=2)


def discover_models(models_dir: Path = MODELS_DIR, *, issues: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Load every saved ``*.joblib`` model and optional ``*.json`` metadata."""
    found: dict[str, dict[str, Any]] = {}
    if not models_dir.exists():
        return found
    for path in sorted(models_dir.glob("*.joblib")):
        name = path.stem
        meta_path = path.with_suffix(".json")
        meta = {}
        try:
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("metadata must be a JSON object")
            elif name in TRAINED_MODELS:
                _issue(f"{meta_path.name}: metadata unavailable; estimator remains usable.", issues)
        except (OSError, ValueError) as exc:
            meta = {}
            _issue(f"{meta_path.name}: invalid metadata ({exc}); estimator remains usable.", issues)
        try:
            model = joblib.load(path)
            if not callable(getattr(model, "predict", None)):
                raise ValueError("artifact has no prediction method")
        except Exception as exc:
            _issue(f"{path.name}: model unavailable ({exc}).", issues)
            continue
        found[name] = {
            "name": name,
            "display_name": display_model_name(name),
            "path": path,
            "model": model,
            "meta": meta,
            "is_baseline": name.startswith("baseline_"),
        }
    return found


def load_results_table(path: Path = RESULTS_CSV) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def align_test_predictions(frame: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    """Require exact observation coverage and align by timestamp, never by row position."""
    if not {"actual", "pred"} <= set(frame.columns):
        raise ValueError("prediction file requires actual and pred columns")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans or not frame.index.is_unique:
        raise ValueError("prediction timestamps must be valid and unique")
    if not actual.index.is_unique or not actual.index.is_monotonic_increasing:
        raise ValueError("reference timestamps must be unique and chronological")
    if len(frame) != len(actual) or len(frame.index.difference(actual.index)) or len(actual.index.difference(frame.index)):
        raise ValueError("prediction timestamps do not match the held-out observations")
    aligned = frame.reindex(actual.index).copy()
    if not np.isfinite(aligned[["actual", "pred"]].to_numpy(dtype=float)).all() or not np.isfinite(actual.to_numpy(dtype=float)).all():
        raise ValueError("prediction or target values are not finite")
    if not np.allclose(aligned["actual"], actual, rtol=0, atol=1e-8):
        raise ValueError("saved actual values disagree with the held-out target")
    return aligned


def load_test_predictions(pred_dir: Path = PREDICTIONS_DIR, *, issues: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Load saved ``*_test.csv`` prediction files keyed by model name."""
    out: dict[str, pd.DataFrame] = {}
    if not pred_dir.exists():
        return out
    _, actual, _ = load_split("test")
    for path in sorted(pred_dir.glob("*_test.csv")):
        name = path.stem.removesuffix("_test")
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            out[name] = align_test_predictions(df, actual)
        except (OSError, ValueError, TypeError) as exc:
            _issue(f"{path.name}: prediction comparison unavailable ({exc}).", issues)
    return out


def load_saved_analysis(kind: str) -> pd.DataFrame:
    """Read one of the four completed tables without recomputing experiments."""
    specs = {
        "efficiency": ("model_efficiency/efficiency_metrics.csv", ["model"],
                       ["test_MAE", "controlled_fit_s", "single_row_median_ms", "batch_predict_s", "size_MiB"]),
        "segments": ("error_analysis/segment_metrics.csv", ["model", "segment_type", "segment"], ["n", "MAE", "RMSE", "mean_error"]),
        "features": ("model_explainability/permutation_importance.csv", ["model", "feature"],
                     ["sample_n", "baseline_mae", "mae_increase_mean", "mae_increase_std"]),
        "groups": ("model_explainability/group_importance.csv", ["model", "feature_group"],
                   ["sample_n", "baseline_mae", "mae_increase_mean", "mae_increase_std"]),
    }
    relative, keys, numeric = specs[kind]
    path = RESULTS_DIR.parent / "analysis" / relative
    frame = pd.read_csv(path)
    required = keys + numeric + (["feature_group"] if kind == "features" else [])
    if not set(required) <= set(frame.columns) or frame.empty:
        raise ValueError(f"{path.name}: missing required analysis columns or rows")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"{path.name}: missing or duplicate segment identifiers")
    allowed = TRAINED_MODELS + BASELINE_MODELS if kind == "segments" else TRAINED_MODELS
    if not set(frame.model) <= set(allowed) or not set(TRAINED_MODELS) <= set(frame.model):
        raise ValueError(f"{path.name}: model identifiers do not match the seven trained models")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].dropna() if kind == "efficiency" else frame[column]
        if (kind != "efficiency" and values.isna().any()) or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{path.name}: invalid numerical values in {column}")
    if kind == "efficiency" and frame.test_MAE.isna().any():
        raise ValueError(f"{path.name}: test MAE is required for every model")
    return frame


def preset_timestamp(X: pd.DataFrame, preset: str) -> pd.Timestamp | None:
    """Choose an existing observation; rush presets require non-holiday weekdays."""
    if X.empty:
        return None
    weekday = X["dow"].lt(5) & X["is_holiday"].eq(0)
    if preset.startswith("Morning"):
        candidates = X.index[weekday & X.hour.eq(7)]
    elif preset.startswith("Evening"):
        candidates = X.index[weekday & X.hour.eq(16)]
    elif preset.startswith("Holiday"):
        candidates = X.index[X.is_holiday.eq(1) & X.hour.between(8, 17)]
    elif preset.startswith("Weekend"):
        candidates = X.index[X.dow.ge(5) & X.hour.eq(14)]
    else:
        candidates = X.index[X.hour.eq(7)]
    return candidates[len(candidates) // 2] if len(candidates) else X.index[len(X) // 2]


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

    Reports the split features on the current paths, not a causal explanation or a
    guarantee about simulator changes that also update derived features. For ensembles
    this is the union over all trees. ``ChangeFromLastHour`` also uses its anchor
    (``lag_1``). Linear models and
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

    from sklearn.pipeline import Pipeline
    if isinstance(inner, Pipeline):
        raise RuntimeError("Local explanation is unavailable for this nonlinear pipeline; use saved global permutation importance.")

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
    _, actual = load_split("test")[:2]
    actual = actual.reindex(X_test.index)
    frames = []
    for name, df in preds.items():
        df = align_test_predictions(df, actual)
        seg = error_by_segment(X_test, actual, df["pred"], by)[["MAE"]]
        seg = seg.rename(columns={"MAE": display_model_name(name)})
        frames.append(seg)
    if "lag_1" in X_test.columns and preds:
        first_actual = next(iter(preds.values()))["actual"]
        pers = error_by_segment(X_test, first_actual, X_test["lag_1"], by)[["MAE"]]
        frames.append(pers.rename(columns={"MAE": "Baseline: Persistence"}))
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()
