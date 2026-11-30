"""Final consolidated test table, built from saved predictions only (no model is fitted).

Reads every ``docs/assets/models/predictions/<model>_test.csv`` written by the model
notebooks and ``src.train``, rebuilds the three baselines from the processed splits
(the hour x weekday mean is a lookup table fitted on train + val, as in ADR-010), and
writes one table with the same metrics for every model:

- ``docs/assets/models/final_results.csv``
- ``docs/assets/models/final_results.md``

Columns: MAE, RMSE, R², MAPE (actual >= 100 veh/h), WAPE, the gain in MAE over the
best baseline with a 95% day-block bootstrap interval, the number of test months in
which the model beats that baseline, and the recorded fit / test-batch times from
``results.csv``.

Only pandas and numpy are needed. The metric and bootstrap definitions mirror
``src.evaluate.metrics`` and ``src.evaluate.bootstrap_improvement``.

Run: ``python -m src.results_table``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS_DOCS = ROOT / "docs" / "assets" / "models"
PRED_DIR = MODELS_DOCS / "predictions"
RESULTS_CSV = MODELS_DOCS / "results.csv"
OUT_CSV = MODELS_DOCS / "final_results.csv"
OUT_MD = MODELS_DOCS / "final_results.md"

TIME_COL = "date_time"
TARGET = "traffic_volume"
MAPE_MIN_ACTUAL = 100.0  # ADR-010
N_BOOT, SEED = 1000, 0

LABELS = {
    "random_forest": ("Random Forest", "Bagging"),
    "xgboost": ("XGBoost", "Boosting"),
    "gradient_boosting": ("Gradient Boosting", "Boosting"),
    "decision_tree": ("Decision Tree", "Tree"),
    "adaboost": ("AdaBoost.R2", "Boosting"),
    "poly_enet": ("Polynomial Regression (Elastic Net)", "Polynomial"),
    "pca_poly_enet": ("PCA + Polynomial Regression (Elastic Net)", "PCA + Polynomial"),
    "baseline_hour_dow_mean": ("Baseline: hour x weekday mean", "Baseline"),
    "baseline_seasonal_naive": ("Baseline: same hour last week", "Baseline"),
    "baseline_persistence": ("Baseline: last hour", "Baseline"),
}


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = p - y
    keep = y >= MAPE_MIN_ACTUAL
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "R2": 1 - float(np.sum(err**2)) / ss_tot,
        "MAPE_%": float(np.mean(np.abs(err[keep]) / y[keep]) * 100),
        "WAPE_%": float(np.abs(err).sum() / np.abs(y).sum() * 100),
    }


def bootstrap_gain(y: pd.Series, p_model: np.ndarray, p_base: np.ndarray) -> tuple[float, float, float]:
    """Day-block bootstrap of MAE(base) - MAE(model); positive = model better."""
    rng = np.random.default_rng(SEED)
    daily = pd.DataFrame(
        {"m": np.abs(y.to_numpy() - p_model), "b": np.abs(y.to_numpy() - p_base), "n": 1},
        index=y.index.normalize(),
    ).groupby(level=0).sum()
    m, b, n = (daily[c].to_numpy() for c in ("m", "b", "n"))
    idx = rng.integers(0, len(daily), size=(N_BOOT, len(daily)))
    diffs = (b[idx].sum(1) - m[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float((b.sum() - m.sum()) / n.sum()), float(lo), float(hi)


def load_predictions() -> tuple[pd.Series, dict[str, np.ndarray]]:
    read = lambda name: pd.read_csv(PROCESSED / f"{name}.csv", index_col=TIME_COL, parse_dates=[TIME_COL])
    fit = pd.concat([read("train"), read("val")])
    test = read("test")
    y = test[TARGET].astype(float)

    table = fit[TARGET].groupby([fit["hour"], fit["dow"]]).mean()
    hd = table.reindex(pd.MultiIndex.from_arrays([test["hour"], test["dow"]])).to_numpy()
    preds = {
        "baseline_persistence": test["lag_1"].to_numpy(float),
        "baseline_seasonal_naive": test["lag_168"].to_numpy(float),
        "baseline_hour_dow_mean": np.where(np.isnan(hd), fit[TARGET].mean(), hd),
    }
    for path in sorted(PRED_DIR.glob("*_test.csv")):
        name = path.name.removesuffix("_test.csv")
        df = pd.read_csv(path, index_col=TIME_COL, parse_dates=[TIME_COL])
        if not df.index.equals(y.index):
            raise ValueError(f"{path.name}: timestamps differ from the test split")
        if not np.allclose(df["actual"].to_numpy(float), y.to_numpy()):
            raise ValueError(f"{path.name}: saved actuals differ from the test split")
        preds[name] = df["pred"].to_numpy(float)
    return y, preds


def build() -> pd.DataFrame:
    y, preds = load_predictions()
    months = y.index.to_period("M")
    rows = {name: metrics(y.to_numpy(), p) for name, p in preds.items()}

    # Best baseline is chosen on validation MAE (results.csv), per ADR-010.
    recorded = pd.read_csv(RESULTS_CSV)
    val = recorded[(recorded["split"] == "val") & recorded["model"].str.startswith("baseline_")]
    best = val.sort_values("MAE")["model"].iloc[0]
    base_err = pd.Series(np.abs(y.to_numpy() - preds[best]), index=y.index)
    base_month = base_err.groupby(months).mean()

    times = recorded[recorded["split"] == "test"].set_index("model")[["fit_s", "predict_s"]]
    out = []
    for name, r in rows.items():
        label, family = LABELS.get(name, (name, ""))
        row = {"model": name, "label": label, "family": family, **r}
        if name != best:
            gain, lo, hi = bootstrap_gain(y, preds[name], preds[best])
            err = pd.Series(np.abs(y.to_numpy() - preds[name]), index=y.index)
            row.update(gain=gain, gain_ci_low=lo, gain_ci_high=hi,
                       gain_pct=gain / rows[best]["MAE"] * 100,
                       months_beating_baseline=int((err.groupby(months).mean() < base_month).sum()))
        if name in times.index:
            row.update(times.loc[name].to_dict())
        out.append(row)
    table = pd.DataFrame(out).sort_values("MAE").reset_index(drop=True)
    table.attrs.update(best_baseline=best, n=len(y), n_months=months.nunique(),
                       start=y.index.min(), end=y.index.max())
    return table


def to_markdown(t: pd.DataFrame) -> str:
    a = t.attrs
    f = lambda v, d=1: "—" if pd.isna(v) else f"{v:,.{d}f}"
    lines = [
        "# Final results (test, 2018)",
        "",
        f"All models scored once on the same {a['n']:,} test hours ({a['start']:%Y-%m-%d} → {a['end']:%Y-%m-%d}), "
        "fitted on train + val (2012–2017). Built from the saved prediction files by `python -m src.results_table`; "
        "no model was refitted.",
        "",
        f"Gain = MAE of the best baseline (`{a['best_baseline']}`, chosen on validation) minus the model's MAE, "
        "with a 95% day-block bootstrap interval (1,000 resamples of whole days). "
        f"\"Months won\" counts the test months (of {a['n_months']}) in which the model's MAE is below the baseline's. "
        "MAPE is computed on hours with at least 100 vehicles. Fit and test-batch times are those recorded when each model was trained.",
        "",
        "| # | Model | Family | MAE | RMSE | R² | MAPE % | WAPE % | Gain vs baseline [95% CI] | Gain % | Months won | Fit (s) | Test batch (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for i, r in t.iterrows():
        gain = "—" if pd.isna(r.get("gain")) else f"{r['gain']:+.1f} [{r['gain_ci_low']:+.1f}, {r['gain_ci_high']:+.1f}]"
        won = "—" if pd.isna(r.get("months_beating_baseline")) else f"{int(r['months_beating_baseline'])}/{a['n_months']}"
        lines.append(
            f"| {i + 1} | {r['label']} | {r['family']} | {f(r['MAE'])} | {f(r['RMSE'])} | {r['R2']:.4f} | "
            f"{f(r['MAPE_%'], 2)} | {f(r['WAPE_%'], 2)} | {gain} | {f(r.get('gain_pct'))} | {won} | "
            f"{f(r.get('fit_s'), 2)} | {f(r.get('predict_s'), 3)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    t = build()
    t.to_csv(OUT_CSV, index=False)
    OUT_MD.write_text(to_markdown(t), encoding="utf-8")
    print(to_markdown(t))
    print(f"wrote {OUT_CSV.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
