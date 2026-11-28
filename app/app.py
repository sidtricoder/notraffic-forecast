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
    infer_weather_main,
    linear_effective_weights,
    load_results_table,
    load_test_predictions,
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


@st.cache_data(show_spinner=False)
def get_cached_shap(model_key: str, split: str, timestamp: str, _X_row: pd.DataFrame):
    return compute_single_shap(get_models()[model_key]["model"], _X_row)


models = get_models()
results_df = get_results()
preds_dict = get_predictions()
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

    # Predictions from all loaded models
    model_preds = {}
    for k, info in models.items():
        model_preds[k] = float(info["model"].predict(X_row)[0])

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Actual Volume (T)", f"{actual_val:,.0f} veh/h")
    if selected_key and selected_key in model_preds:
        p_sel = model_preds[selected_key]
        k2.metric(
            f"{models[selected_key]['display_name']} Forecast",
            f"{p_sel:,.0f} veh/h",
            delta=f"{p_sel - actual_val:+.0f} vs actual",
            delta_color="off",
        )
    else:
        k2.metric("Selected Model Forecast", "N/A")
    k3.metric("Last Hour (lag_1)", f"{row['lag_1']:,.0f} veh/h")
    k4.metric("Same Hour Last Week (lag_168)", f"{row['lag_168']:,.0f} veh/h")

    # 48-hour context plot
    win_start = ts - pd.Timedelta(hours=48)
    hist_y = y_split.loc[win_start:ts]
    fig_ctx = go.Figure()
    fig_ctx.add_trace(
        go.Scatter(
            x=hist_y.index,
            y=hist_y.values,
            mode="lines+markers",
            name="Actual Traffic",
            line=dict(color="#1f77b4", width=2.5),
            marker=dict(size=4),
        )
    )
    palette = px.colors.qualitative.Set1
    for i, (k, pred_v) in enumerate(model_preds.items()):
        fig_ctx.add_trace(
            go.Scatter(
                x=[ts],
                y=[pred_v],
                mode="markers",
                name=f"Pred: {models[k]['display_name']} ({pred_v:,.0f})",
                marker=dict(size=12, symbol="diamond", color=palette[i % len(palette)]),
            )
        )
    fig_ctx.update_layout(
        title=f"Preceding 48 Hours & Target Hour Forecast ({ts:%Y-%m-%d %H:00})",
        xaxis_title="Hour",
        yaxis_title="Traffic Volume (veh/h)",
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_ctx, width="stretch")

    # What-If Weather & Calendar Simulator
    st.markdown("### What-If Weather & Calendar Simulator")
    st.caption(
        "Adjust previous-hour weather (`T-1`), holiday status, or `lag_1` traffic to test how the pipeline responds."
    )
    cur_wx = infer_weather_main(row, weather_cats)
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        sim_wx = st.selectbox(
            "Weather Condition (T-1)",
            options=weather_cats,
            index=weather_cats.index(cur_wx) if cur_wx in weather_cats else 0,
        )
        sim_holiday = st.checkbox("Public Holiday", value=bool(int(row["is_holiday"])))
    with w2:
        default_temp = float(np.clip(round(row["temp_c_prev"], 1), -30.0, 40.0))
        default_clouds = int(np.clip(round(row["clouds_prev"]), 0, 100))
        sim_temp = st.slider("Temp (°C, T-1)", -30.0, 40.0, default_temp, 0.5)
        sim_clouds = st.slider("Cloud Cover (%)", 0, 100, default_clouds, 5)
    with w3:
        sim_snow = st.slider("Snow (mm/h, T-1)", 0.0, 15.0, float(round(row["snow_1h_prev"], 2)), 0.1)
        sim_rain = st.slider("Rain (mm/h, T-1)", 0.0, 50.0, float(round(row["rain_1h_prev"], 2)), 0.5)
    with w4:
        sim_lag1 = st.number_input(
            "Previous Hour Volume (lag_1)",
            min_value=0.0,
            max_value=8000.0,
            value=float(round(row["lag_1"], 0)),
            step=50.0,
        )

    X_sim = apply_what_if(
        row,
        weather_cats,
        temp_c=sim_temp,
        rain_1h=sim_rain,
        snow_1h=sim_snow,
        clouds=sim_clouds,
        weather_main=sim_wx,
        is_holiday=int(sim_holiday),
        lag_1=sim_lag1,
    )

    if models:
        sim_rows = []
        for k, info in models.items():
            orig_p = model_preds[k]
            sim_p = float(info["model"].predict(X_sim)[0])
            sim_rows.append(
                {
                    "Model": info["display_name"],
                    "Original Forecast": round(orig_p, 1),
                    "Simulated Forecast": round(sim_p, 1),
                    "Difference": round(sim_p - orig_p, 1),
                }
            )
        st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)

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
