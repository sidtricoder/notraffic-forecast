"""Streamlit UI for I-94 Westbound Next-Hour Traffic Volume Forecast.

Run from repository root:
    streamlit run app/app.py

Auto-discovers any trained model saved under ``models/*.joblib`` along with
consolidated metrics in ``docs/assets/models/results.csv`` and test predictions
in ``docs/assets/models/predictions/*_test.csv``.
"""
from __future__ import annotations

import pathlib
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluate import METRIC_COLS
from src.split import load_feature_groups, load_split
from src.ui_helpers import (
    TRAINED_MODELS,
    BASELINE_MODELS,
    load_saved_analysis,
    preset_timestamp,
    apply_what_if,
    build_segment_comparison,
    compute_single_shap,
    discover_models,
    display_model_name,
    features_on_path,
    features_used,
    infer_weather_main,
    linear_effective_weights,
    load_results_table,
    load_test_predictions,
    load_traffic_series,
    load_weather_categories,
)

st.set_page_config(
    page_title="NoTraffic · I-94 Traffic Forecast",
    page_icon="🚦",
    layout="wide",
)


ANALYSIS_ROOT = ROOT / "docs/assets/analysis"
ANALYSIS_TABLES = {
    "efficiency": "model_efficiency/efficiency_metrics.csv", "segments": "error_analysis/segment_metrics.csv",
    "features": "model_explainability/permutation_importance.csv", "groups": "model_explainability/group_importance.csv",
}


def file_stamp(paths):
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file())


def legend_below(fig, plot_height=340):
    """Reserve a separate legend area, including when what-if traces are added."""
    lines = 0
    for trace in fig.data:
        if trace.showlegend is not False:
            label = textwrap.wrap(str(trace.name or ""), width=32, break_long_words=False, break_on_hyphens=False)
            trace.name = "<br>".join(label)
            lines += max(1, len(label))
    legend_space = 80 + 23 * lines
    fig.update_layout(
        title=None, height=plot_height + 20 + legend_space,
        margin=dict(l=45, r=20, t=20, b=legend_space),
        legend=dict(orientation="v", x=0, xanchor="left", y=-0.22, yanchor="top",
                    title_text="", font=dict(size=11)),
    )


@st.cache_resource
def get_models(signature):
    issues = []
    found = discover_models(issues=issues)
    return found, issues


@st.cache_data
def get_split(split_name: str):
    return load_split(split_name)


@st.cache_data
def get_results(signature):
    try:
        frame = load_results_table()
        required = {"model", "split", "MAE", "RMSE", "R2", "MAPE_%", "n"}
        if not required <= set(frame.columns) or frame.duplicated(["model", "split"]).any():
            raise ValueError("missing benchmark columns or duplicate model/split rows")
        if not set(frame.model) <= set(TRAINED_MODELS + BASELINE_MODELS):
            raise ValueError("unrecognized benchmark model identifiers")
        for column in ["MAE", "RMSE", "R2", "MAPE_%", "n"]:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not np.isfinite(frame[column]).all():
                raise ValueError(f"invalid benchmark values in {column}")
        return frame, ""
    except (OSError, ValueError) as exc:
        return pd.DataFrame(), f"Benchmark results unavailable: {exc}"


@st.cache_data
def get_predictions(signature):
    issues = []
    try:
        found = load_test_predictions(issues=issues)
        return {k: v for k, v in found.items() if k in TRAINED_MODELS}, issues
    except (OSError, ValueError) as exc:
        return {}, [f"Held-out prediction comparison unavailable: {exc}"]


@st.cache_data
def get_analysis(kind, signature):
    try:
        return load_saved_analysis(kind), ""
    except (OSError, ValueError, TypeError) as exc:
        return pd.DataFrame(), f"Saved {kind} analysis unavailable: {exc}"


def analysis_table(kind):
    frame, error = get_analysis(kind, file_stamp([ANALYSIS_ROOT / ANALYSIS_TABLES[kind]]))
    if error:
        st.warning(error)
    return frame


def show_asset(relative, caption):
    asset = ROOT / relative
    if not asset.is_file():
        st.warning(f"Saved figure unavailable: {asset.name}")
        return
    try:
        st.image(str(asset), caption=caption, width="stretch")
    except Exception as exc:
        st.warning(f"Saved figure unavailable: {asset.name} ({exc})")


@st.cache_data
def get_meta():
    return load_feature_groups(), load_weather_categories()


@st.cache_data
def get_traffic():
    return load_traffic_series()


@st.cache_data(show_spinner=False)
def get_features_used(model_key: str, signature):
    return features_used(get_models(signature)[0][model_key]["model"])


@st.cache_data(show_spinner=False)
def get_cached_shap(model_key: str, split: str, timestamp: str, X_row: pd.DataFrame, signature):
    return compute_single_shap(get_models(signature)[0][model_key]["model"], X_row)


model_signature = file_stamp(sorted((ROOT / "models").glob("*.joblib")) + sorted((ROOT / "models").glob("*.json")))
all_models, model_issues = get_models(model_signature)
models = {k: all_models[k] for k in TRAINED_MODELS if k in all_models}
baseline_models = {k: all_models[k] for k in BASELINE_MODELS if k in all_models}
results_df, results_error = get_results(file_stamp([ROOT / "docs/assets/models/results.csv"]))
preds_dict, prediction_issues = get_predictions(file_stamp(sorted((ROOT / "docs/assets/models/predictions").glob("*_test.csv"))))
traffic = get_traffic()
feature_groups, weather_cats = get_meta()
group_of = {col: grp for grp, cols in feature_groups.items() for col in cols}

st.title("🚦 I-94 Westbound Traffic Volume Forecast")
st.caption(
    "Team NoTraffic · Next-hour traffic volume prediction (`veh/h`) on UCI Metro Interstate I-94 "
    "using past traffic lags, rolling statistics, calendar features, and previous-hour weather. "
    "Existing short-gap interpolation can use future observations in some lagged inputs; results inherit this limitation."
)

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("Configuration")
    if models:
        model_keys = list(models.keys())
        default_idx = model_keys.index("random_forest") if "random_forest" in model_keys else 0
        selected_key = st.selectbox(
            "Primary Model",
            options=model_keys,
            index=default_idx,
            format_func=lambda k: models[k]["display_name"],
        )
    else:
        selected_key = None
        st.warning(
            "No `.joblib` models found in `models/`. Restore the published model artifacts "
            "with compatible dependencies to enable historical predictions. Saved analyses remain available below."
        )

    split_name = st.radio("Historical Replay Period", options=["test", "val"], index=0, horizontal=True)
    split_note = "2018 (Test)" if split_name == "test" else "2017 (Validation)"
    st.caption(f"Inspecting **{split_note}** hourly observations.")
    if split_name == "val":
        st.caption("Replay uses final models fitted on train + validation, including 2017. It is not an independent validation score; saved validation benchmarks use the original protocol.")
    else:
        st.caption("Test replay uses held-out 2018 observations.")
    for issue in model_issues:
        st.warning(issue)
    for key in TRAINED_MODELS:
        if key not in models:
            st.caption(f"Unavailable locally: {display_model_name(key)}")

    st.divider()
    st.subheader(f"Trained Models ({len(models)}/7 available)")
    if models:
        for k, info in models.items():
            tf = info["meta"].get("target_form", "change" if hasattr(info["model"], "anchor") else "level")
            match = results_df.loc[results_df.model.eq(k) & results_df.split.eq("test"), "MAE"] if not results_df.empty else pd.Series(dtype=float)
            test_mae = float(match.iloc[0]) if len(match) else None
            mae_txt = f" · Test MAE `{test_mae:.1f}`" if isinstance(test_mae, (int, float)) else ""
            st.markdown(f"- **{info['display_name']}** (`{tf}`){mae_txt}")
    else:
        st.caption("None loaded yet.")

    st.caption(f"{len(baseline_models)} baseline estimators available separately as benchmark references.")
    st.divider()
    st.caption("Built with Streamlit · Shared protocol in `src/evaluate.py` (ADR-006 / ADR-010).")

try:
    X_split, y_split, meta_split = get_split(split_name)
except (OSError, ValueError) as exc:
    st.warning(f"Historical observations unavailable: {exc}")
    X_split, y_split = pd.DataFrame(), pd.Series(dtype=float)
ts = row = X_row = X_sim = None

tab_forecast, tab_bench, tab_errors, tab_explain = st.tabs(
    [
        "1. Historical Forecast & What-If",
        "2. Model Benchmarking",
        "3. Patterns & Error Analysis",
        "4. Model Explainability",
    ]
)

# ------------------------------------------------------------------ Tab 1: Forecast & What-If
with tab_forecast:
    if X_split.empty:
        st.info("No historical forecast rows are available. Saved benchmarks and analyses remain accessible in the other tabs.")
    else:
        st.subheader("Next-Hour Forecast & What-If Simulator")

        dates = sorted(pd.Index(X_split.index.date).unique())
        date_key, hour_key, preset_key = (f"{key}_{split_name}" for key in ["target_date", "target_hour", "preset"])
        default_ts = preset_timestamp(X_split, "Custom selection")
        if st.session_state.get(date_key) not in dates:
            st.session_state[date_key] = default_ts.date()
            st.session_state[hour_key] = int(default_ts.hour)

        def _select_preset():
            target = preset_timestamp(X_split, st.session_state[preset_key])
            if target is not None:
                st.session_state[date_key] = target.date()
                st.session_state[hour_key] = int(target.hour)

        c_date, c_hour, c_preset = st.columns([2, 1, 2])
        with c_preset:
            st.selectbox("Quick Preset", ["Custom selection", "Morning Rush (07:00)", "Evening Rush (16:00)",
                         "Holiday Daytime", "Weekend Afternoon"], key=preset_key, on_change=_select_preset)
        with c_date:
            picked_date = st.selectbox("Target Date", options=dates, key=date_key, format_func=lambda d: d.isoformat())
        avail_hours = sorted(X_split.index[X_split.index.date == picked_date].hour.unique().tolist())
        if st.session_state.get(hour_key) not in avail_hours:
            st.session_state[hour_key] = avail_hours[0]
        with c_hour:
            picked_hour = st.selectbox("Target Hour (T)", options=avail_hours, key=hour_key)
        ts = pd.Timestamp(f"{picked_date} {picked_hour:02d}:00:00")
        st.caption(f"Selected observation: {ts:%Y-%m-%d %H:00} · historical input row; forecasts are vehicles/hour.")
        row = X_split.loc[ts]
        actual_val = float(y_split.loc[ts])
        X_row = row.to_frame().T

        model_preds = {k: float(info["model"].predict(X_row)[0]) for k, info in models.items()}

        # The KPIs and the chart sit above the simulator controls but must show the simulated
        # forecast, so reserve their place now and fill them after the controls are read.
        palette = px.colors.qualitative.Set1
        kpi_area = st.container()
        chart_area = st.container()

        # ---------------------------------------------------------- What-If controls
        st.markdown("### What-If Weather & Calendar Simulator")
        st.caption(
            "Adjust previous-hour weather (`T-1`), holiday status, or `lag_1` traffic. The forecast cards, "
            "the chart and the table below update with the simulated inputs. This is feature-level sensitivity, "
            "not a causal traffic simulator."
        )
        # Keys include the target hour, so every new hour starts from its real inputs.
        wk = f"{split_name}_{ts:%Y%m%d%H}"
        defaults = {
            f"wx_{wk}": infer_weather_main(row, weather_cats),
            f"hol_{wk}": bool(int(row["is_holiday"])),
            f"temp_{wk}": float(np.clip(round(row["temp_c_prev"] * 2) / 2, -30.0, 40.0)),
            f"clouds_{wk}": int(np.clip(round(row["clouds_prev"] / 5) * 5, 0, 100)),
            f"snow_{wk}": float(np.clip(round(row["snow_1h_prev"], 1), 0.0, 15.0)),
            f"rain_{wk}": float(np.clip(round(row["rain_1h_prev"] * 2) / 2, 0.0, 50.0)),
            f"lag1_{wk}": float(round(row["lag_1"], 0)),
        }
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)

        def _reset_what_if():
            for key, value in defaults.items():
                st.session_state[key] = value

        w1, w2, w3, w4 = st.columns(4)
        with w1:
            sim_wx = st.selectbox("Weather Condition (T-1)", options=weather_cats, key=f"wx_{wk}")
            sim_holiday = st.checkbox("Public Holiday", key=f"hol_{wk}")
        with w2:
            sim_temp = st.slider("Temp (°C, T-1)", -30.0, 40.0, step=0.5, key=f"temp_{wk}")
            sim_clouds = st.slider("Cloud Cover (%)", 0, 100, step=5, key=f"clouds_{wk}")
        with w3:
            sim_snow = st.slider("Snow (mm/h, T-1)", 0.0, 15.0, step=0.1, key=f"snow_{wk}")
            sim_rain = st.slider("Rain (mm/h, T-1)", 0.0, 50.0, step=0.5, key=f"rain_{wk}")
        with w4:
            sim_lag1 = st.number_input(
                "Previous Hour Volume (lag_1)", min_value=0.0, max_value=8000.0, step=50.0, key=f"lag1_{wk}"
            )
            st.button("Reset to actual inputs", on_click=_reset_what_if, width="stretch")

        # Only pass the inputs the user actually changed, so untouched features keep their exact values.
        def _changed(key, current):
            return current != defaults[key]

        overrides = {}
        if _changed(f"wx_{wk}", sim_wx):
            overrides["weather_main"] = sim_wx
        if _changed(f"hol_{wk}", sim_holiday):
            overrides["is_holiday"] = int(sim_holiday)
        if _changed(f"temp_{wk}", sim_temp):
            overrides["temp_c"] = sim_temp
        if _changed(f"clouds_{wk}", sim_clouds):
            overrides["clouds"] = sim_clouds
        if _changed(f"snow_{wk}", sim_snow):
            overrides["snow_1h"] = sim_snow
        if _changed(f"rain_{wk}", sim_rain):
            overrides["rain_1h"] = sim_rain
        if _changed(f"lag1_{wk}", sim_lag1):
            overrides["lag_1"] = sim_lag1
        simulating = bool(overrides)

        X_sim = apply_what_if(row, weather_cats, history=traffic, timestamp=ts, **overrides)
        sim_preds = {k: float(info["model"].predict(X_sim)[0]) for k, info in models.items()}

        unusual = [models[k]["display_name"] for k in ("poly_enet", "pca_poly_enet") if k in sim_preds
                   and (sim_preds[k] < 0 or sim_preds[k] > float(y_split.max()))]
        if simulating and unusual:
            st.warning("Polynomial extrapolation outside the observed traffic range: " + ", ".join(unusual)
                       + ". Raw model outputs are retained; these scenarios are not verified traffic outcomes.")

        # Which changed inputs appear in the fitted feature-use diagnostic.
        input_cols = {
            "weather_main": ("Weather condition", [c for c in X_split.columns if c.startswith("wx_prev_")] + ["is_snow_prev"]),
            "is_holiday": ("Public holiday", ["is_holiday"]),
            "temp_c": ("Temperature", ["temp_c_prev"]),
            "clouds": ("Cloud cover", ["clouds_prev"]),
            "snow_1h": ("Snow", ["snow_1h_prev", "is_snow_prev"]),
            "rain_1h": ("Rain", ["rain_1h_prev"]),
            "lag_1": ("Previous hour volume and derived rolling statistics", ["lag_1"] + feature_groups["rolling"]),
        }
        # Which changed inputs can move each model's forecast for *this* hour. A tree's forecast is
        # the value of the leaf the row lands in, so only features tested on the row's path matter.
        ignored_notes = []
        for k, info in models.items():
            on_path = features_on_path(info["model"], X_sim)
            used = on_path if on_path is not None else get_features_used(k, model_signature)
            if used is None:
                continue
            ignored = [label for name, (label, cols) in input_cols.items() if name in overrides and not set(cols) & used]
            if ignored:
                scope = "on the current tree paths" if on_path is not None else "in its fitted tree splits"
                path_txt = (
                    f" Its forecast for this hour is decided by: {', '.join(f'`{c}`' for c in sorted(used))}."
                    if on_path is not None else ""
                )
                ignored_notes.append(
                    f"**{info['display_name']}** does not use {', '.join(ignored)} {scope}.{path_txt}"
                )

        if models:
            sim_rows = [
                {
                    "Model": info["display_name"],
                    "Original Forecast": round(model_preds[k], 1),
                    "Simulated Forecast": round(sim_preds[k], 1),
                    "Difference": round(sim_preds[k] - model_preds[k], 1),
                }
                for k, info in models.items()
            ]
            st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)
            if ignored_notes:
                st.info(
                    "Feature-use diagnostic (including derived rolling inputs):\n\n- " + "\n- ".join(ignored_notes)
                    + "\n\nThis describes recorded splits or paths, not causality or all joint changes. A flat forecast over the limited sweep does not establish that an input is never useful."
                )
            if "lag_1" in overrides:
                st.caption(
                    "Changing `lag_1` also updates the 3-, 6- and 24-hour rolling means and standard deviations, "
                    "which include the previous hour."
                )

            # ------------------------------------------------------ Sensitivity sweep
            st.markdown("#### How the forecast responds to one input")
            st.caption(
                "Every model's forecast for this hour as one input moves across its range, with all other inputs at "
                "their current (what-if) values. Flat lines show no response over this range; steps are tree splits. "
                "Polynomial pipelines can extrapolate to implausible volumes outside familiar feature combinations."
            )
            sweep_opts = {
                "Previous Hour Volume (lag_1)": ("lag_1", np.linspace(0, 8000, 81), sim_lag1, "veh/h"),
                "Temp (°C, T-1)": ("temp_c", np.linspace(-30, 40, 71), sim_temp, "°C"),
                "Cloud Cover (%)": ("clouds", np.linspace(0, 100, 21), sim_clouds, "%"),
                "Snow (mm/h, T-1)": ("snow_1h", np.linspace(0, 15, 31), sim_snow, "mm/h"),
                "Rain (mm/h, T-1)": ("rain_1h", np.linspace(0, 50, 51), sim_rain, "mm/h"),
                "Public Holiday": ("is_holiday", np.array([0, 1]), int(sim_holiday), "0 = no, 1 = yes"),
            }
            sweep_label = st.selectbox("Input to sweep", list(sweep_opts), key="sweep_input")
            sweep_arg, sweep_vals, sweep_now, sweep_unit = sweep_opts[sweep_label]
            sweep_column = {"lag_1": "lag_1", "temp_c": "temp_c_prev", "clouds": "clouds_prev",
                            "snow_1h": "snow_1h_prev", "rain_1h": "rain_1h_prev", "is_holiday": "is_holiday"}[sweep_arg]
            sweep_now = float(X_sim[sweep_column].iloc[0])  # exact input, including untouched unrounded values
            base_kw = {kk: vv for kk, vv in overrides.items() if kk != sweep_arg}
            X_sweep = pd.concat(
                [apply_what_if(row, weather_cats, history=traffic, timestamp=ts, **base_kw, **{sweep_arg: float(v)})
                 for v in sweep_vals],
                ignore_index=True,
            )
            fig_sw = go.Figure()
            for i, (k, info) in enumerate(models.items()):
                color = palette[i % len(palette)]
                ys = info["model"].predict(X_sweep)
                fig_sw.add_trace(go.Scatter(
                    x=sweep_vals, y=ys, mode="lines", name=info["display_name"],
                    line=dict(color=color, width=2.5, shape="hv" if sweep_arg == "is_holiday" else "linear"),
                ))
                fig_sw.add_trace(go.Scatter(
                    x=[sweep_now], y=[sim_preds[k]], mode="markers", showlegend=False,
                    marker=dict(size=11, symbol="diamond", color=color),
                    hovertemplate=f"current: %{{x}} → %{{y:,.0f}} veh/h<extra>{info['display_name']}</extra>",
                ))
            fig_sw.update_layout(
                xaxis_title=f"{sweep_label} ({sweep_unit})", yaxis_title="Forecast (veh/h)",
            )
            legend_below(fig_sw, plot_height=300)
            st.plotly_chart(fig_sw, width="stretch")

        # ---------------------------------------------------------- KPIs (filled above the controls)
        with kpi_area:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Actual Volume (T)", f"{actual_val:,.0f} veh/h")
            if selected_key and selected_key in model_preds:
                name = models[selected_key]["display_name"]
                p_orig = model_preds[selected_key]
                k2.metric(
                    f"{name} Forecast",
                    f"{p_orig:,.0f} veh/h",
                    delta=f"{p_orig - actual_val:+.0f} vs actual",
                    delta_color="off",
                )
                if simulating:
                    p_sim = sim_preds[selected_key]
                    k3.metric(
                        f"{name} What-If Forecast",
                        f"{p_sim:,.0f} veh/h",
                        delta=f"{p_sim - p_orig:+.0f} vs original",
                        delta_color="off",
                    )
                else:
                    k3.metric("Last Hour (lag_1)", f"{row['lag_1']:,.0f} veh/h")
            else:
                k2.metric("Selected Model Forecast", "N/A")
                k3.metric("Last Hour (lag_1)", f"{row['lag_1']:,.0f} veh/h")
            k4.metric("Same Hour Last Week (lag_168)", f"{row['lag_168']:,.0f} veh/h")

        # ---------------------------------------------------------- 48-hour context chart
        with chart_area:
            st.markdown("#### Preceding 48 Hours & Target Hour Forecast")
            st.caption(f"Target hour: {ts:%Y-%m-%d %H:00}")
            win = traffic.loc[ts - pd.Timedelta(hours=48): ts - pd.Timedelta(hours=1)]
            fig_ctx = go.Figure()
            fig_ctx.add_trace(
                go.Scatter(
                    x=win.index,
                    y=win.values,
                    mode="lines+markers",
                    name="Actual traffic",
                    line=dict(color="#1f77b4", width=2.5),
                    marker=dict(size=4),
                    connectgaps=False,  # missing hours break the line instead of being bridged
                )
            )
            fig_ctx.add_trace(
                go.Scatter(
                    x=[ts], y=[actual_val], mode="markers", name=f"Actual at T ({actual_val:,.0f})",
                    marker=dict(size=11, symbol="circle", color="#1f77b4", line=dict(color="white", width=1.5)),
                )
            )
            for i, (k, pred_v) in enumerate(model_preds.items()):
                color = palette[i % len(palette)]
                fig_ctx.add_trace(
                    go.Scatter(
                        x=[ts], y=[pred_v], mode="markers",
                        name=f"{models[k]['display_name']} ({pred_v:,.0f})",
                        marker=dict(size=12, symbol="diamond", color=color),
                    )
                )
                if simulating:
                    fig_ctx.add_trace(
                        go.Scatter(
                            x=[ts], y=[sim_preds[k]], mode="markers",
                            name=f"{models[k]['display_name']} what-if ({sim_preds[k]:,.0f})",
                            marker=dict(size=14, symbol="diamond-open", color=color, line=dict(width=2.5)),
                        )
                    )
            if "lag_1" in overrides:
                t1 = ts - pd.Timedelta(hours=1)
                fig_ctx.add_trace(
                    go.Scatter(
                        x=[t1, ts], y=[sim_lag1, sim_preds.get(selected_key, sim_lag1)], mode="lines+markers",
                        name=f"What-if lag_1 ({sim_lag1:,.0f})",
                        line=dict(color="#d62728", dash="dot", width=2), marker=dict(size=9, symbol="x"),
                    )
                )
            fig_ctx.add_vline(x=ts, line=dict(color="#999999", dash="dash", width=1))
            fig_ctx.update_layout(
                xaxis_title="Hour",
                xaxis=dict(nticks=5, tickformat="%d %b<br>%H:%M", automargin=True),
                yaxis_title="Traffic Volume (veh/h)",
            )
            legend_below(fig_ctx)
            st.plotly_chart(fig_ctx, width="stretch")
            n_missing = int(win.isna().sum())
            if n_missing:
                st.caption(f"Breaks in the line are {n_missing} hour(s) with no recorded traffic in the source data.")

# ------------------------------------------------------------------ Tab 2: Benchmarking
with tab_bench:
    st.subheader("Consolidated Model Benchmarking")
    if results_error:
        st.warning(results_error)
    if results_df.empty:
        st.info("No rows in `docs/assets/models/results.csv` yet.")
    else:
        bench_split = st.radio("Results Split", options=["test", "val"], index=0, horizontal=True, key="bench_split")
        sub = results_df[results_df["split"] == bench_split].copy().sort_values("MAE")
        sub["is_baseline"] = sub["model"].str.startswith("baseline_")
        sub["Estimator type"] = np.where(sub.is_baseline, "Baseline", "Trained model")
        sub["Model"] = sub["model"].map(display_model_name)

        cols_show = ["Model", "MAE", "RMSE", "R2", "MAPE_%"] + (["WAPE"] if "WAPE" in sub.columns else []) + ["n"]
        for opt in ["target_form", "fit_s", "predict_s"]:
            if opt in sub.columns:
                cols_show.append(opt)
        st.dataframe(
            sub[cols_show].style.format(
                {"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.4f}", "MAPE_%": "{:.2f}", "fit_s": "{:.2f}", "predict_s": "{:.4f}"},
                na_rep="—",
            ),
            width="stretch",
            hide_index=True,
        )

        metric_pick = st.selectbox("Chart Metric", options=METRIC_COLS + (["WAPE"] if "WAPE" in sub.columns else []), index=0)
        fig_bar = px.bar(
            sub,
            x=metric_pick,
            y="Model",
            orientation="h",
            color="Estimator type",
            color_discrete_map={"Trained model": "#2ca02c", "Baseline": "#7f7f7f"},
            title=f"{bench_split.upper()} {metric_pick} — Models vs Baselines",
            text_auto=".2f",
        )
        st.markdown(f"#### {bench_split.upper()} {metric_pick} · Models vs Baselines")
        fig_bar.update_layout(yaxis={"categoryorder": "array", "categoryarray": sub.Model.tolist()[::-1]})
        legend_below(fig_bar, plot_height=400)
        st.plotly_chart(fig_bar, width="stretch")

    if not results_df.empty:
        trained = sub.loc[~sub.is_baseline]
        baselines = sub.loc[sub.is_baseline]
        if not trained.empty and not baselines.empty:
            best, reference = trained.iloc[0], baselines.iloc[0]
            st.caption(f"{bench_split.upper()}: {best['Model']} has lowest trained-model MAE ({best.MAE:.2f} veh/h), "
                       f"{(1-best.MAE/reference.MAE)*100:.1f}% below {reference['Model']} ({reference.MAE:.2f} veh/h). "
                       "MAE measures absolute error; RMSE emphasizes large errors, R² explained variance, MAPE/WAPE percentage error.")
    with st.expander("Consolidated held-out test comparison"):
        final_path = ROOT / "docs/assets/models/final_results.csv"
        try:
            st.dataframe(pd.read_csv(final_path), hide_index=True, width="stretch")
        except (OSError, ValueError) as exc:
            st.warning(f"Final saved comparison unavailable: {exc}")

    st.markdown("### Recorded Model Efficiency · Held-out Test")
    efficiency = analysis_table("efficiency")
    if not efficiency.empty:
        columns = {"model": "Model", "test_MAE": "Test MAE (veh/h)", "controlled_fit_s": "Controlled fit (s)",
                   "single_row_median_ms": "Single request median (ms)", "batch_predict_s": "Test batch (s)", "size_MiB": "Artifact (MiB)"}
        shown = efficiency[list(columns)].rename(columns=columns)
        shown["Model"] = efficiency.model.map(display_model_name)
        st.dataframe(shown.style.format(precision=3, na_rep="Unavailable"), hide_index=True, width="stretch")
        best = efficiency.loc[efficiency.test_MAE.idxmin()]
        latency = efficiency.dropna(subset=["single_row_median_ms"])
        storage = efficiency.dropna(subset=["size_MiB"])
        if not latency.empty and not storage.empty:
            fast, small = latency.loc[latency.single_row_median_ms.idxmin()], storage.loc[storage.size_MiB.idxmin()]
            st.caption(f"Best accuracy: {display_model_name(best.model)} ({best.test_MAE:.2f} MAE). "
                       f"Lowest recorded request latency: {display_model_name(fast.model)} ({fast.single_row_median_ms:.3f} ms). "
                       f"Smallest saved artifact: {display_model_name(small.model)} ({small.size_MiB:.3f} MiB). "
                       "A smaller or faster estimator can be useful when its measured accuracy trade-off is acceptable.")
        st.caption("Previously recorded, machine-specific estimator measurements, not live application response times. "
                   "Inference excludes feature generation, loading, network and UI overhead. Artifact size is not RAM usage; compression affects it. "
                   "Gradient Boosting may use a different sklearn training runtime, as recorded below.")
        with st.expander("Timing provenance and saved efficiency figure"):
            provenance = [c for c in ["model", "historical_fit_s", "controlled_fit_s", "fit_timing_source", "fit_runtime", "inference_runtime", "cpu_thread_budget"] if c in efficiency]
            st.dataframe(efficiency[provenance].assign(model=lambda d: d.model.map(display_model_name)), hide_index=True, width="stretch")
            st.caption("Historical fit times may come from different machines and are separate from controlled final fits. Missing measurements remain unavailable.")
            show_asset("docs/assets/analysis/model_efficiency/efficiency_comparison.png", "Saved Analysis C comparison")

# ------------------------------------------------------------------ Tab 3: Patterns & Error Analysis
with tab_errors:
    st.subheader("Traffic Patterns & Cross-Model Error Analysis (Analyses B & E)")
    for issue in prediction_issues:
        st.warning(issue)
    if not preds_dict:
        st.info("No saved test prediction CSVs found under `docs/assets/models/predictions/`.")
    else:
        X_test, y_test, _ = get_split("test")

        # Weekly overlay explorer
        st.markdown("#### Test Set Weekly Actual vs Predicted Overlay")
        pred_models = st.multiselect(
            "Models to Overlay",
            options=list(preds_dict.keys()),
            default=[k for k in ["random_forest", "xgboost"] if k in preds_dict],
            format_func=display_model_name,
        )
        first_df = next(iter(preds_dict.values()))
        weeks = sorted(first_df.index.to_period("W-SUN").unique())
        picked_week = st.select_slider(
            "Select Week (2018 Test)",
            options=weeks,
            value=weeks[min(len(weeks) // 2, len(weeks) - 1)],
            format_func=lambda p: f"{p.start_time:%Y-%m-%d} → {p.end_time:%Y-%m-%d}",
        )
        week_index = pd.date_range(picked_week.start_time, picked_week.end_time.floor("h"), freq="h")
        weekly_actual = first_df.reindex(week_index)
        st.caption(f"{picked_week.start_time:%Y-%m-%d} through {picked_week.end_time:%Y-%m-%d}; missing hourly observations appear as gaps.")
        fig_wk = go.Figure()
        fig_wk.add_trace(
            go.Scatter(
                x=week_index,
                y=weekly_actual["actual"],
                connectgaps=False,
                mode="lines",
                name="Actual",
                line=dict(color="#888888", width=2.4),
            )
        )
        for mname in pred_models:
            df_m = preds_dict[mname]
            weekly_pred = df_m.reindex(week_index)
            fig_wk.add_trace(
                go.Scatter(
                    x=week_index,
                    y=weekly_pred["pred"],
                    connectgaps=False,
                    mode="lines",
                    name=display_model_name(mname),
                    line=dict(width=1.6),
                )
            )
        fig_wk.update_layout(
            xaxis_title="Date / Hour",
            xaxis=dict(nticks=5, tickformat="%d %b<br>%H:%M", automargin=True),
            yaxis_title="Traffic Volume (veh/h)",
            height=390,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        legend_below(fig_wk)
        st.plotly_chart(fig_wk, width="stretch")

        # Hourly MAE across models
        col_h, col_seg = st.columns([3, 2])
        with col_h:
            st.markdown("#### Test MAE by Hour of Day")
            by_hour = build_segment_comparison(X_test, preds_dict, by="hour")
            fig_hr = px.line(
                by_hour,
                markers=True,
                labels={"index": "Target Hour (0–23)", "value": "MAE (veh/h)", "variable": "Model"},
            )
            fig_hr.update_layout(xaxis=dict(dtick=4, range=[0, 23]))
            legend_below(fig_hr, plot_height=280)
            st.plotly_chart(fig_hr, width="stretch")

        with col_seg:
            st.markdown("#### Test MAE by Segment")
            seg_by = st.radio("Segment By", options=["period", "day_type"], horizontal=True)
            seg_tbl = build_segment_comparison(X_test, preds_dict, by=seg_by)
            st.dataframe(seg_tbl.round(1), width="stretch")
            st.caption("Peak = weekday non-holiday 06:00–09:00 and 15:00–18:00 (ADR-010).")

    with st.expander("Saved traffic patterns · one sensor"):
        figures = {
            "Weekday and weekend traffic": "docs/assets/eda/hourly_weekday_weekend.png",
            "Day of week × hour": "docs/assets/eda/heatmap_dow_hour.png",
            "Seasonal patterns": "docs/assets/eda/seasonal.png",
            "Representative held-out week": "docs/assets/analysis/traffic_visualization/actual_vs_predicted_week.png",
            "Hourly prediction profiles": "docs/assets/analysis/traffic_visualization/hourly_prediction_profiles.png",
            "All seven models": "docs/assets/analysis/traffic_visualization/all_models_weekly_comparison.png",
        }
        figure = st.selectbox("Traffic pattern figure", list(figures))
        show_asset(figures[figure], figure)
        st.caption("One I-94 traffic sensor; geographic comparisons are unavailable. Volume is not a direct measure of congestion or a verified incident label.")

    st.markdown("### Saved Weather and Sudden-Change Errors · Held-out Test")
    errors = analysis_table("segments")
    if not errors.empty:
        kind = st.radio("Saved error groups", ["weather", "sudden_change"], horizontal=True)
        error_models = st.multiselect("Models in saved error comparison", list(TRAINED_MODELS) + ["baseline_hour_dow_mean"],
                                     default=["random_forest", "xgboost"], format_func=display_model_name)
        subset = errors.loc[errors.segment_type.eq(kind) & errors.model.isin(error_models)].copy()
        subset["model"] = subset.model.map(display_model_name)
        st.dataframe(subset[["model", "segment", "n", "MAE", "RMSE", "mean_error"]].round(2), hide_index=True, width="stretch")
        st.caption("Saved held-out test diagnostics, independent of the sidebar replay period. Signed error = prediction minus actual. "
                   "Weather is the previous hour's condition; groups with fewer than 30 observations have limited support. "
                   "Sudden changes use a training-derived 90th-percentile threshold on valid observed hourly pairs. "
                   "Target-hour changes are diagnostic labels, not forecasting features; invalid or imputed previous-hour pairs are excluded.")
        with st.expander("Saved cross-model error figure"):
            show_asset(f"docs/assets/analysis/error_analysis/{'weather_mae' if kind == 'weather' else 'sudden_change_mae'}.png", f"Saved {kind.replace('_', ' ')} MAE")

# ------------------------------------------------------------------ Tab 4: Explainability
with tab_explain:
    st.subheader("Global Model Dependence & Local Prediction Explanation (Analysis F)")
    analysis_model = st.selectbox("Explainability model", list(TRAINED_MODELS),
                                  index=list(TRAINED_MODELS).index(selected_key) if selected_key in TRAINED_MODELS else 1,
                                  format_func=display_model_name)
    features = analysis_table("features")
    groups = analysis_table("groups")
    if not features.empty:
        selected = features.loc[features.model.eq(analysis_model)].sort_values("mae_increase_mean", ascending=False)
        fig_perm = px.bar(selected.head(15).iloc[::-1], x="mae_increase_mean", y="feature", color="feature_group", orientation="h",
                          error_x="mae_increase_std", labels={"mae_increase_mean": "Increase in MAE after permutation (veh/h)"},
                          title=f"{display_model_name(analysis_model)} · common permutation importance")
        fig_perm.update_layout(height=430, yaxis_title="", yaxis={"categoryorder": "array", "categoryarray": selected.head(15).feature.tolist()[::-1]})
        st.markdown(f"#### {display_model_name(analysis_model)} · common permutation importance")
        legend_below(fig_perm, plot_height=380)
        st.plotly_chart(fig_perm, width="stretch")
        st.caption(f"Saved held-out sample: {int(selected.sample_n.iloc[0])} observations, three repeats. "
                   "Positive values indicate increased error after shuffling; negative values are retained. "
                   "This is model dependence, not causality, native tree importance or signed local contributions. "
                   "For change-target models, lag_1 importance includes its role as the forecast anchor.")
        with st.expander("All original-feature permutation results"):
            st.dataframe(selected[["feature", "feature_group", "sample_n", "baseline_mae", "mae_increase_mean", "mae_increase_std"]], hide_index=True, width="stretch")
    if not groups.empty:
        comparison = groups.pivot(index="model", columns="feature_group", values="mae_increase_mean").reindex(TRAINED_MODELS)
        comparison.index = comparison.index.map(display_model_name)
        st.markdown("#### Joint feature-group permutation · all seven models")
        st.dataframe(comparison.rename(columns={"lags": "Traffic lags", "rolling": "Rolling statistics", "calendar": "Calendar", "weather": "Weather"}).round(2), width="stretch")
        st.caption("Columns in a group were shuffled jointly. Correlated features can substitute for one another, and permutation can create unrealistic combinations; this is not a complete feature-removal experiment.")
    with st.expander("Saved global comparison figures"):
        which = st.selectbox("Global comparison figure", ["Original features", "Feature groups"])
        show_asset("docs/assets/analysis/model_explainability/" + ("feature_importance_comparison.png" if which == "Original features" else "feature_group_importance.png"), which)

    if analysis_model not in models:
        st.info("The selected estimator is unavailable locally. Saved global analyses remain accessible above.")
    elif X_row is None:
        st.info("Select an available historical observation to inspect a local explanation.")
    else:
        chosen = models[analysis_model]
        inner = getattr(chosen["model"], "estimator_", chosen["model"])
        st.markdown(f"**Local model:** {chosen['display_name']} · Target form: `{chosen['meta'].get('target_form', 'change' if hasattr(chosen['model'], 'anchor') else 'level')}`")

        c_glob, c_loc = st.columns(2)
        with c_glob:
            st.markdown("#### Native Feature Importance (Top 15)")
            linear = linear_effective_weights(inner)
            if hasattr(inner, "feature_importances_"):
                importance, imp_title = inner.feature_importances_, ("XGBoost native importance (" + str(inner.importance_type or "gain") + ")" if analysis_model == "xgboost" else "Native tree impurity importance")
            elif linear is not None:
                # |weight x training std| = traffic change for a one-std move in the feature
                importance = np.abs(linear["weights"] * linear["scale"])
                imp_title = "Standardised Linear Effect (|veh/h| per 1 std of the feature)"
            else:
                importance = None
            if importance is not None:
                imp = pd.DataFrame(
                    {
                        "feature": list(X_split.columns),
                        "importance": importance,
                        "group": [group_of.get(c, "other") for c in X_split.columns],
                    }
                ).sort_values("importance", ascending=False).head(15)
                fig_imp = px.bar(
                    imp[::-1],
                    x="importance",
                    y="feature",
                    color="group",
                    orientation="h",
                    title=imp_title,
                )
                st.caption(imp_title)
                legend_below(fig_imp, plot_height=380)
                st.plotly_chart(fig_imp, width="stretch")
                if linear is not None and "pca" in getattr(inner, "named_steps", {}):
                    st.caption(
                        "PCA pipeline: the regression is fitted on principal components; the "
                        "weights shown are those components mapped back onto the original features."
                    )
            else:
                st.info("Native importance over original features is unavailable. Use the common permutation analysis above; polynomial coefficients are not original-feature contributions.")

        with c_loc:
            if st.checkbox("Show local explanation", value=False):
                st.markdown(f"#### Local Prediction Explanation · {ts:%Y-%m-%d %H:00}")
                explanation_inputs = st.radio("Explain inputs", ["Historical inputs", "What-if inputs"], horizontal=True)
                explanation_row = X_row if explanation_inputs == "Historical inputs" else X_sim
                st.caption(f"{explanation_inputs} for the selected timestamp and {chosen['display_name']}.")
                try:
                    with st.spinner("Computing SHAP values..."):
                        shap_df, base_val, is_change = get_cached_shap(analysis_model, split_name, str(ts), explanation_row, model_signature)
                    contribution_sum = float(shap_df["shap_value"].sum())
                    reconstructed = base_val + contribution_sum
                    predicted_target = float(inner.predict(explanation_row)[0])
                    if not np.isfinite(reconstructed) or not np.isclose(reconstructed, predicted_target, rtol=1e-4, atol=1e-3):
                        raise ValueError("Local contributions do not reconstruct the estimator output")
                except Exception as exc:
                    st.info(f"Local explanation unavailable: {exc}. Global feature importance remains available where supported.")
                else:
                    top_shap = shap_df.head(12).copy()
                    top_shap["label"] = top_shap.apply(lambda r: f"{r['feature']} = {r['value']:.2g}", axis=1)
                    fig_shap = px.bar(
                        top_shap[::-1], x="shap_value", y="label",
                        color=top_shap[::-1]["shap_value"] > 0,
                        color_discrete_map={True: "#d62728", False: "#1f77b4"}, orientation="h",
                        title="Local contributions to predicted change" if is_change else "Local contributions to traffic level",
                    )
                    st.caption("Local contributions to predicted change" if is_change else "Local contributions to traffic level")
                    fig_shap.update_layout(title=None, showlegend=False, height=460, xaxis_title="Contribution (veh/h)", margin=dict(t=20))
                    st.plotly_chart(fig_shap, width="stretch")
                    if is_change:
                        anchor = float(explanation_row[chosen["model"].anchor].iloc[0])
                        raw_forecast = anchor + reconstructed
                        final_forecast = max(0.0, raw_forecast)
                        st.caption(
                            f"SHAP explains the change: base `{base_val:+.1f}` + contribution sum `{contribution_sum:+.1f}` "
                            f"= `{reconstructed:+.1f}` veh/h. Anchor `{anchor:.1f}` + change = raw forecast `{raw_forecast:.1f}`; "
                            f"max(0, raw forecast) = `{final_forecast:.1f}` veh/h. "
                            f"Model prediction on this row: `{float(chosen['model'].predict(explanation_row)[0]):.1f}` veh/h."
                        )
                    else:
                        st.caption(
                            f"Base `{base_val:.1f}` + contribution sum `{contribution_sum:+.1f}` = reconstructed level "
                            f"`{reconstructed:.1f}` veh/h; model prediction `{predicted_target:.1f}` veh/h."
                            + (" Exact linear contributions relative to the training mean, including PCA back-transformation."
                               if linear is not None else "")
                        )
            else:
                st.caption("Enable a local explanation for this observation. Unsupported models retain their saved global results.")
