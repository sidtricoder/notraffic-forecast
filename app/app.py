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


@st.cache_resource
def get_models():
    return discover_models()


@st.cache_data
def get_split(split_name: str):
    return load_split(split_name)


@st.cache_data
def get_results():
    return load_results_table()


@st.cache_data
def get_predictions():
    return load_test_predictions()


@st.cache_data
def get_meta():
    return load_feature_groups(), load_weather_categories()


@st.cache_data
def get_traffic():
    return load_traffic_series()


@st.cache_data(show_spinner=False)
def get_features_used(model_key: str):
    return features_used(get_models()[model_key]["model"])


@st.cache_data(show_spinner=False)
def get_cached_shap(model_key: str, split: str, timestamp: str, _X_row: pd.DataFrame):
    return compute_single_shap(get_models()[model_key]["model"], _X_row)


models = get_models()
results_df = get_results()
preds_dict = get_predictions()
traffic = get_traffic()
feature_groups, weather_cats = get_meta()
group_of = {col: grp for grp, cols in feature_groups.items() for col in cols}

st.title("🚦 I-94 Westbound Traffic Volume Forecast")
st.caption(
    "Team NoTraffic · Next-hour traffic volume prediction (`veh/h`) on UCI Metro Interstate I-94 "
    "using leakage-safe lags, rolling windows, calendar features, and previous-hour weather."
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
            "No `.joblib` models found in `models/`. Run a training notebook "
            "(e.g. `notebooks/02_decision_tree.ipynb` or `03_random_forest.ipynb`) "
            "to enable live predictions."
        )

    split_name = st.radio("Evaluation Split", options=["test", "val"], index=0, horizontal=True)
    split_note = "2018 (Test)" if split_name == "test" else "2017 (Validation)"
    st.caption(f"Inspecting **{split_note}** hourly observations.")

    st.divider()
    st.subheader("Loaded Models")
    if models:
        for k, info in models.items():
            tf = info["meta"].get("target_form", "unknown")
            test_mae = info["meta"].get("metrics", {}).get("test (fit on train+val)", {}).get("MAE")
            mae_txt = f" · Test MAE `{test_mae:.1f}`" if isinstance(test_mae, (int, float)) else ""
            st.markdown(f"- **{info['display_name']}** (`{tf}`){mae_txt}")
    else:
        st.caption("None loaded yet.")

    st.divider()
    st.caption("Built with Streamlit · Shared protocol in `src/evaluate.py` (ADR-006 / ADR-010).")

X_split, y_split, meta_split = get_split(split_name)

tab_forecast, tab_bench, tab_errors, tab_explain = st.tabs(
    [
        "1. Live Forecast & What-If",
        "2. Model Benchmarking",
        "3. Patterns & Error Analysis",
        "4. Explainability (SHAP)",
    ]
)

# ------------------------------------------------------------------ Tab 1: Forecast & What-If
with tab_forecast:
    st.subheader("Next-Hour Forecast & What-If Simulator")

    dates = sorted(pd.Index(X_split.index.date).unique())
    c_date, c_hour, c_preset = st.columns([2, 1, 2])
    with c_preset:
        preset = st.selectbox(
            "Quick Preset",
            ["Custom selection", "Morning Rush (07:00)", "Evening Rush (16:00)", "Holiday Daytime", "Weekend Afternoon"],
        )

    default_date = dates[min(len(dates) // 2, len(dates) - 1)]
    default_hour = 7
    if preset == "Holiday Daytime":
        hol_idx = X_split.index[(X_split["is_holiday"] == 1) & (X_split["hour"].between(8, 17))]
        if len(hol_idx) > 0:
            default_date = hol_idx[0].date()
            default_hour = int(hol_idx[0].hour)
    elif preset == "Weekend Afternoon":
        wk_idx = X_split.index[(X_split["is_weekend"] == 1) & (X_split["hour"] == 14)]
        if len(wk_idx) > 0:
            default_date = wk_idx[0].date()
            default_hour = 14
    elif preset == "Evening Rush (16:00)":
        default_hour = 16

    with c_date:
        picked_date = st.date_input(
            "Target Date",
            value=default_date,
            min_value=dates[0],
            max_value=dates[-1],
        )
    day_mask = X_split.index.date == picked_date
    avail_hours = sorted(X_split.index[day_mask].hour.unique().tolist())
    if not avail_hours:
        st.warning("No valid rows on this date (likely inside a gap). Please pick another date.")
        st.stop()
    hour_idx = avail_hours.index(default_hour) if default_hour in avail_hours else 0
    with c_hour:
        picked_hour = st.selectbox("Target Hour (T)", options=avail_hours, index=hour_idx)

    ts = pd.Timestamp(f"{picked_date} {picked_hour:02d}:00:00")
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
        "the chart and the table below update with the simulated inputs."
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

    # Which of the changed inputs each model can respond to at all.
    input_cols = {
        "weather_main": ("Weather condition", [c for c in X_split.columns if c.startswith("wx_prev_")] + ["is_snow_prev"]),
        "is_holiday": ("Public holiday", ["is_holiday"]),
        "temp_c": ("Temperature", ["temp_c_prev"]),
        "clouds": ("Cloud cover", ["clouds_prev"]),
        "snow_1h": ("Snow", ["snow_1h_prev", "is_snow_prev"]),
        "rain_1h": ("Rain", ["rain_1h_prev"]),
        "lag_1": ("Previous hour volume", ["lag_1"]),
    }
    # Which changed inputs can move each model's forecast for *this* hour. A tree's forecast is
    # the value of the leaf the row lands in, so only features tested on the row's path matter.
    ignored_notes = []
    for k, info in models.items():
        on_path = features_on_path(info["model"], X_sim)
        used = on_path if on_path is not None else get_features_used(k)
        if used is None:
            continue
        ignored = [label for name, (label, cols) in input_cols.items() if name in overrides and not set(cols) & used]
        if ignored:
            scope = "for this hour" if on_path is not None else "at all"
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
                "Why a forecast did not change: a tree model's forecast comes from the leaf this hour falls "
                "into, and only the inputs tested on the way to that leaf can change it. With the other inputs "
                "as they are, the changed inputs below can take any value without effect:\n\n- "
                + "\n- ".join(ignored_notes) + "\n\n"
                "Changing an input that *is* on the path (for example the previous hour's volume) can move the "
                "hour to a different leaf, where weather may matter. Use the sensitivity chart below to see the "
                "full response. At a one-hour horizon weather and holidays add very little once recent traffic "
                "is known (Analysis F)."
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
            "their current (what-if) values. Flat lines mean the model ignores that input here; steps are tree splits."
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
            xaxis_title=f"{sweep_label} ({sweep_unit})", yaxis_title="Forecast (veh/h)", height=320,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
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
            title=f"Preceding 48 Hours & Target Hour Forecast ({ts:%Y-%m-%d %H:00})",
            xaxis_title="Hour",
            yaxis_title="Traffic Volume (veh/h)",
            height=400,
            margin=dict(l=20, r=20, t=50, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_ctx, width="stretch")
        n_missing = int(win.isna().sum())
        if n_missing:
            st.caption(f"Breaks in the line are {n_missing} hour(s) with no recorded traffic in the source data.")

# ------------------------------------------------------------------ Tab 2: Benchmarking
with tab_bench:
    st.subheader("Consolidated Model Benchmarking")
    if results_df.empty:
        st.info("No rows in `docs/assets/models/results.csv` yet.")
    else:
        bench_split = st.radio("Results Split", options=["test", "val"], index=0, horizontal=True, key="bench_split")
        sub = results_df[results_df["split"] == bench_split].copy().sort_values("MAE")
        sub["is_baseline"] = sub["model"].str.startswith("baseline_")
        sub["Model"] = sub["model"].map(display_model_name)

        cols_show = ["Model", "MAE", "RMSE", "R2", "MAPE_%", "n"]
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

        metric_pick = st.selectbox("Chart Metric", options=METRIC_COLS, index=0)
        fig_bar = px.bar(
            sub,
            x="Model",
            y=metric_pick,
            color="is_baseline",
            color_discrete_map={False: "#2ca02c", True: "#7f7f7f"},
            title=f"{bench_split.upper()} {metric_pick} — Models vs Baselines",
            text_auto=".2f",
        )
        fig_bar.update_layout(showlegend=True, height=400)
        st.plotly_chart(fig_bar, width="stretch")

    # Efficiency summary from *.json metadata
    eff_rows = []
    for k, info in models.items():
        eff = info["meta"].get("efficiency", {})
        if eff:
            eff_rows.append({"Model": info["display_name"], **eff})
    if eff_rows:
        st.markdown("### Model Efficiency (Training Time, Latency, Size)")
        st.dataframe(pd.DataFrame(eff_rows).round(4), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Tab 3: Patterns & Error Analysis
with tab_errors:
    st.subheader("Traffic Patterns & Cross-Model Error Analysis (Analyses B & E)")
    if not preds_dict:
        st.info("No saved test prediction CSVs found under `docs/assets/models/predictions/`.")
    else:
        X_test, y_test, _ = get_split("test")

        # Weekly overlay explorer
        st.markdown("#### Test Set Weekly Actual vs Predicted Overlay")
        pred_models = st.multiselect(
            "Models to Overlay",
            options=list(preds_dict.keys()),
            default=list(preds_dict.keys()),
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
        w_mask = (first_df.index >= picked_week.start_time) & (first_df.index <= picked_week.end_time)
        fig_wk = go.Figure()
        fig_wk.add_trace(
            go.Scatter(
                x=first_df.index[w_mask],
                y=first_df.loc[w_mask, "actual"],
                mode="lines",
                name="Actual",
                line=dict(color="#111111", width=2.4),
            )
        )
        for mname in pred_models:
            df_m = preds_dict[mname]
            m_mask = (df_m.index >= picked_week.start_time) & (df_m.index <= picked_week.end_time)
            fig_wk.add_trace(
                go.Scatter(
                    x=df_m.index[m_mask],
                    y=df_m.loc[m_mask, "pred"],
                    mode="lines",
                    name=display_model_name(mname),
                    line=dict(width=1.6),
                )
            )
        fig_wk.update_layout(
            xaxis_title="Date / Hour",
            yaxis_title="Traffic Volume (veh/h)",
            height=390,
            margin=dict(l=20, r=20, t=30, b=20),
        )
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
            fig_hr.update_layout(height=360, xaxis=dict(dtick=2))
            st.plotly_chart(fig_hr, width="stretch")

        with col_seg:
            st.markdown("#### Test MAE by Segment")
            seg_by = st.radio("Segment By", options=["period", "day_type"], horizontal=True)
            seg_tbl = build_segment_comparison(X_test, preds_dict, by=seg_by)
            st.dataframe(seg_tbl.round(1), width="stretch")
            st.caption("Peak = weekday non-holiday 06:00–09:00 and 15:00–18:00 (ADR-010).")

# ------------------------------------------------------------------ Tab 4: Explainability
with tab_explain:
    st.subheader("Model Interpretability & Local SHAP Explanation (Analysis F)")
    if not selected_key or selected_key not in models:
        st.info("Load a model in the sidebar to inspect global feature importance and local SHAP explanations.")
    else:
        chosen = models[selected_key]
        inner = getattr(chosen["model"], "estimator_", chosen["model"])
        st.markdown(f"**Selected Model:** {chosen['display_name']} · Target form: `{chosen['meta'].get('target_form', 'unknown')}`")

        c_glob, c_loc = st.columns(2)
        with c_glob:
            st.markdown("#### Global Feature Importance (Top 15)")
            linear = linear_effective_weights(inner)
            if hasattr(inner, "feature_importances_"):
                importance, imp_title = inner.feature_importances_, "Impurity-based Feature Importance"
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
                fig_imp.update_layout(height=460)
                st.plotly_chart(fig_imp, width="stretch")
                if linear is not None and "pca" in getattr(inner, "named_steps", {}):
                    st.caption(
                        "PCA + Linear Regression: the regression is fitted on principal components; the "
                        "weights shown are those components mapped back onto the original features."
                    )
            else:
                st.info("This estimator does not expose `feature_importances_`.")

        with c_loc:
            st.markdown(f"#### Local SHAP Drivers for `{ts:%Y-%m-%d %H:00}`")
            try:
                with st.spinner("Computing SHAP values..."):
                    shap_df, base_val, is_change = get_cached_shap(selected_key, split_name, str(ts), X_row)
                contribution_sum = float(shap_df["shap_value"].sum())
                reconstructed = base_val + contribution_sum
                predicted_target = float(inner.predict(X_row)[0])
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
                fig_shap.update_layout(showlegend=False, height=460, xaxis_title="Contribution (veh/h)")
                st.plotly_chart(fig_shap, width="stretch")
                if is_change:
                    anchor = float(X_row[chosen["model"].anchor].iloc[0])
                    raw_forecast = anchor + reconstructed
                    final_forecast = max(0.0, raw_forecast)
                    st.caption(
                        f"SHAP explains the change: base `{base_val:+.1f}` + contribution sum `{contribution_sum:+.1f}` "
                        f"= `{reconstructed:+.1f}` veh/h. Anchor `{anchor:.1f}` + change = raw forecast `{raw_forecast:.1f}`; "
                        f"max(0, raw forecast) = `{final_forecast:.1f}` veh/h. "
                        f"Model prediction on this row: `{float(chosen['model'].predict(X_row)[0]):.1f}` veh/h."
                    )
                else:
                    st.caption(
                        f"Base `{base_val:.1f}` + contribution sum `{contribution_sum:+.1f}` = reconstructed level "
                        f"`{reconstructed:.1f}` veh/h; model prediction `{predicted_target:.1f}` veh/h."
                        + (" Exact linear contributions relative to the training mean, including PCA back-transformation."
                           if linear is not None else "")
                    )
