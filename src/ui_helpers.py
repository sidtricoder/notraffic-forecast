"""Helper functions for the Streamlit UI (model discovery, What-If simulation, explainability)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, MODELS_DIR
from src.evaluate import RESULTS_CSV, RESULTS_DIR, error_by_segment
from src.split import load_feature_groups, load_split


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
) -> pd.DataFrame:
    """Return a single-row DataFrame with requested What-If overrides applied."""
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
