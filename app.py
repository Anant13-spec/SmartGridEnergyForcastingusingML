from datetime import datetime, time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import predict
from predict import WEATHER_FIELDS, predict_all_zones, predict_demand
from scenarios import PRESETS
from morocco_hourly import (
    TARGETS,
    add_empirical_bands,
    fetch_open_meteo_hourly,
    forecast_next_24,
    load_hourly_inputs,
    load_live_forecasts,
    load_observed_actuals,
    record_live_forecast,
)

FORECAST_LOCATION = "Delhi, India"

st.set_page_config(
    page_title="SmartGrid Forecasting Console",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    color-scheme: dark;
    --bg-canvas: #0B0F17;
    --bg-surface: #131A26;
    --bg-subtle: #182232;
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --border-hairline: rgba(255, 255, 255, 0.08);
    --accent-primary: #3B82F6;
    --accent-hover: #2563EB;
    --shadow-subtle: 0 1px 2px rgba(0, 0, 0, 0.28), 0 4px 12px rgba(0, 0, 0, 0.22);
    --radius-outer: 12px;
    --radius-inner: 6px;
    --ease-tactile: 150ms cubic-bezier(0.2, 0, 0, 1);
}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"],
.stSlider label,
.stSelectbox label,
.stNumberInput label,
.stDateInput label {
    color: var(--text-primary) !important;
}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
.stDateInput input,
.stNumberInput input {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-hairline) !important;
    border-radius: var(--radius-inner) !important;
}

.block-container {
    max-width: 1280px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

h1, h2, h3, .display-heading {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
    letter-spacing: -0.03em;
    line-height: 1.1;
}

.mono-meta {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    letter-spacing: 0.02em;
    color: var(--text-secondary);
}

.app-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 24px;
    margin-bottom: 28px;
    border-bottom: 1px solid var(--border-hairline);
}

.app-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.25rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.08;
    margin: 0;
    color: var(--text-primary);
}

.app-subtitle {
    margin: 8px 0 0 0;
    font-size: 0.95rem;
    color: var(--text-secondary);
}

.section-header {
    margin-top: 8px;
    margin-bottom: 20px;
}

.section-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin: 0 0 6px 0;
    color: var(--text-primary);
}

.section-desc {
    font-size: 0.92rem;
    color: var(--text-secondary);
    margin: 0;
    line-height: 1.5;
}

.group-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin: 20px 0 8px 0;
}

.surface-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    padding: 20px;
    box-shadow: var(--shadow-subtle);
}

.empty-state {
    background: var(--bg-surface);
    border: 1px dashed rgba(255, 255, 255, 0.16);
    border-radius: var(--radius-outer);
    padding: 40px 28px;
    text-align: left;
}

.empty-state-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 6px 0;
}

.empty-state-body {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 0;
    line-height: 1.55;
}

.inline-note {
    font-size: 0.85rem;
    color: var(--text-primary);
    border-left: 3px solid var(--accent-primary);
    padding: 8px 14px;
    margin: 14px 0 18px 0;
    background: rgba(59, 130, 246, 0.08);
    border-radius: 0 var(--radius-inner) var(--radius-inner) 0;
}

[data-testid="stMetric"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    padding: 16px 18px;
    box-shadow: var(--shadow-subtle);
}

[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    font-size: 0.8rem !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.55rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}

[data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 24px;
    border-bottom: 1px solid var(--border-hairline);
    margin-top: 32px;
    margin-bottom: 24px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif;
    font-size: 0.9rem;
    font-weight: 500;
    color: var(--text-secondary) !important;
    padding: 10px 2px;
    background: transparent;
    transition: color var(--ease-tactile);
}

.stTabs [aria-selected="true"] {
    color: var(--accent-primary) !important;
    font-weight: 600;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--accent-primary) !important;
    height: 2px;
}

div.stButton > button, div.stDownloadButton > button {
    border-radius: var(--radius-inner);
    font-weight: 500;
    font-size: 0.9rem;
    padding: 0.55rem 1.15rem;
    transition: transform var(--ease-tactile), background-color var(--ease-tactile), border-color var(--ease-tactile);
}

div.stButton > button[kind="primary"] {
    background-color: var(--accent-primary) !important;
    border-color: var(--accent-primary) !important;
    color: #FFFFFF !important;
}

div.stButton > button[kind="primary"]:hover {
    background-color: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}

div.stButton > button[kind="secondary"],
div.stDownloadButton > button {
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-hairline) !important;
}

div.stButton > button:active, div.stDownloadButton > button:active {
    transform: scale(0.98);
}

div.stButton > button:focus-visible,
div.stDownloadButton > button:focus-visible,
[data-baseweb="select"] *:focus-visible,
input:focus-visible {
    outline: 2px solid var(--accent-primary) !important;
    outline-offset: 2px !important;
}

[data-testid="stDataFrame"] {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    border: 1px solid var(--border-hairline);
    border-radius: var(--radius-outer);
    overflow: hidden;
}

.app-footer {
    margin-top: 56px;
    padding-top: 20px;
    border-top: 1px solid var(--border-hairline);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    color: var(--text-secondary);
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_app_dataframe():
    hourly_df, _ = load_hourly_inputs()
    return hourly_df


@st.cache_resource(show_spinner=False)
def load_app_models():
    _, hourly_artifact = load_hourly_inputs()
    model_artifact = predict.load_model_artifact()
    return hourly_artifact, model_artifact


try:
    hourly_df = load_app_dataframe()
    hourly_artifact, model_artifact = load_app_models()
except Exception as exc:
    st.error(f"Could not load data or models: {exc}")
    st.info("Run `python src/preprocess.py` and `python src/train_models.py` first.")
    st.stop()

first_timestamp = hourly_df["Datetime"].min()
last_timestamp = hourly_df["Datetime"].max()
first_date = first_timestamp.date()
last_date = last_timestamp.date()

st.markdown(f"""
<div class="app-header">
  <div>
    <h1 class="app-title">SmartGrid Load Forecasting</h1>
    <p class="app-subtitle">{FORECAST_LOCATION} · 3-Zone &amp; Total System Demand</p>
  </div>
  <div class="mono-meta" style="text-align: right;">
    {first_date.year}–{last_date.year} · 393,152 RECORDS · 4 TARGETS
  </div>
</div>
""", unsafe_allow_html=True)

overview = st.columns(4)
overview[0].metric("Observations", "393,152", "5-min sampling")
overview[1].metric("Coverage", f"{first_date.year} – {last_date.year}", "48 months")
overview[2].metric("Total Demand R²", "0.9966", "Test MAE 27.95 MW")
overview[3].metric("Mean Grid Load", f"{hourly_df['Power demand'].mean():,.0f} MW", "Peak 8,632 MW")

tabs = st.tabs([
    "Scenario Prediction",
    "24-Hour Forecast",
    "Historical Analytics",
    "Model Benchmarks",
    "Actuals Tracking",
])


with tabs[0]:
    st.markdown("""
    <div class="section-header">
      <h2 class="section-title">Scenario &amp; Point-in-Time Prediction</h2>
      <p class="section-desc">
        Configure meteorological parameters and target timestamp. Historical continuity lags are retrieved
        from the recorded 5-minute dataset and passed directly to the trained models.
      </p>
    </div>
    """, unsafe_allow_html=True)

    ctrl_col, out_col = st.columns([1.05, 1.35], gap="large")

    with ctrl_col:
        st.markdown('<div class="group-label">Model &amp; Preset Configuration</div>', unsafe_allow_html=True)
        preset_choice = st.selectbox(
            "Weather Preset",
            ["Custom (Manual Inputs)", *list(PRESETS.keys())],
        )
        c_mod, c_tgt = st.columns(2)
        with c_mod:
            available_models = ["Best Model (Auto)", "Linear Regression (Ridge)", "HistGradientBoosting", "Random Forest", "XGBoost"]
            selected_model_option = st.selectbox("Model", available_models)
            model_name_param = None if selected_model_option == "Best Model (Auto)" else selected_model_option
        with c_tgt:
            target_options = ["All Zones + Total Demand", "Total Grid Demand", "Zone 1", "Zone 2", "Zone 3"]
            selected_target_ui = st.selectbox("Target", target_options)

        preset_vals = PRESETS[preset_choice] if preset_choice in PRESETS else PRESETS["Typical Day"]

        st.markdown('<div class="group-label">Meteorological Inputs</div>', unsafe_allow_html=True)
        w1, w2 = st.columns(2)
        with w1:
            temp_input = st.slider("Temperature (°C)", min_value=0.0, max_value=50.0, value=float(preset_vals["temp"]), step=0.5)
            rhum_input = st.slider("Relative Humidity (%)", min_value=5.0, max_value=100.0, value=float(preset_vals["rhum"]), step=1.0)
            pres_input = st.slider("Pressure (hPa)", min_value=980.0, max_value=1035.0, value=float(preset_vals["pres"]), step=1.0)
        with w2:
            dwpt_input = st.slider("Dew Point (°C)", min_value=-15.0, max_value=35.0, value=float(preset_vals["dwpt"]), step=0.5)
            wspd_input = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=80.0, value=float(preset_vals["wspd"]), step=1.0)
            wdir_input = st.slider("Wind Direction (°)", min_value=0.0, max_value=360.0, value=float(preset_vals["wdir"]), step=5.0)

        if dwpt_input > temp_input:
            st.warning(f"Dew point ({dwpt_input:.1f} °C) exceeds ambient temperature ({temp_input:.1f} °C).")

        st.markdown('<div class="group-label">Timestamp Alignment</div>', unsafe_allow_html=True)
        t1, t2, t3 = st.columns([1.4, 1, 1])
        with t1:
            forecast_date_input = st.date_input("Date", value=last_date)
        with t2:
            forecast_hour = st.number_input("Hour (0–23)", min_value=0, max_value=23, value=14, step=1)
        with t3:
            forecast_min = st.selectbox("Minute", [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], index=0)

        forecast_dt = datetime.combine(forecast_date_input, time(int(forecast_hour), int(forecast_min)))

        user_weather = {
            "temp": temp_input,
            "dwpt": dwpt_input,
            "rhum": rhum_input,
            "wdir": wdir_input,
            "wspd": wspd_input,
            "pres": pres_input,
        }

        st.write("")
        run_user_predict = st.button("Run Prediction", type="primary", width="stretch")

    if run_user_predict:
        try:
            with st.spinner("Running model inference..."):
                if selected_target_ui == "All Zones + Total Demand":
                    multi_res = predict_all_zones(forecast_dt, user_weather, model_name=model_name_param)
                    st.session_state["user_pred_result"] = ("multi", multi_res, forecast_dt)
                else:
                    t_map = {
                        "Total Grid Demand": "Power demand",
                        "Zone 1": "demand_zone_1_mw",
                        "Zone 2": "demand_zone_2_mw",
                        "Zone 3": "demand_zone_3_mw",
                    }
                    t_key = t_map[selected_target_ui]
                    single_res = predict_demand(forecast_dt, user_weather, target=t_key, model_name=model_name_param)
                    st.session_state["user_pred_result"] = ("single", single_res, forecast_dt)
        except Exception as exc:
            with out_col:
                st.error(f"Inference error: {exc}")

    with out_col:
        st.markdown('<div class="group-label">Inference Output</div>', unsafe_allow_html=True)
        if "user_pred_result" in st.session_state:
            kind, res, pred_dt = st.session_state["user_pred_result"]
            st.markdown(f'<div class="mono-meta" style="margin-bottom: 14px;">TIMESTAMP {pred_dt.strftime("%Y-%m-%d %H:%M")}</div>', unsafe_allow_html=True)

            if kind == "multi":
                z1 = res["demand_zone_1_mw"]
                z2 = res["demand_zone_2_mw"]
                z3 = res["demand_zone_3_mw"]
                total = res["Power demand"]

                r1c1, r1c2 = st.columns(2)
                r1c1.metric("Zone 1 Demand", f"{z1['prediction_mw']:,.1f} MW", f"{z1['delta_mw']:+,.1f} MW vs baseline")
                r1c2.metric("Zone 2 Demand", f"{z2['prediction_mw']:,.1f} MW", f"{z2['delta_mw']:+,.1f} MW vs baseline")

                r2c1, r2c2 = st.columns(2)
                r2c1.metric("Zone 3 Demand", f"{z3['prediction_mw']:,.1f} MW", f"{z3['delta_mw']:+,.1f} MW vs baseline")
                r2c2.metric("Total Grid Demand", f"{total['prediction_mw']:,.1f} MW", f"{total['delta_mw']:+,.1f} MW vs baseline")

                st.markdown(
                    f'<div class="inline-note">'
                    f'Combined zones sum: <strong>{res["Combined_Zones_Sum"]:,.1f} MW</strong> · '
                    f'Total power demand: <strong>{total["prediction_mw"]:,.1f} MW</strong> '
                    f'(variance: {res["Difference_Total_vs_Sum"]:+,.1f} MW). '
                    f'Each series is modeled independently.'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                chart_df = pd.DataFrame({
                    "Series": ["Zone 1", "Zone 2", "Zone 3", "Zones Sum", "Total Demand"],
                    "Predicted (MW)": [
                        z1["prediction_mw"],
                        z2["prediction_mw"],
                        z3["prediction_mw"],
                        res["Combined_Zones_Sum"],
                        total["prediction_mw"],
                    ],
                    "Baseline (MW)": [
                        z1["baseline_mw"],
                        z2["baseline_mw"],
                        z3["baseline_mw"],
                        round(z1["baseline_mw"] + z2["baseline_mw"] + z3["baseline_mw"], 1),
                        total["baseline_mw"],
                    ],
                }).set_index("Series")
                st.bar_chart(chart_df, width="stretch")
            else:
                s1, s2 = st.columns(2)
                s1.metric(f"Predicted {res['display_name']}", f"{res['prediction_mw']:,.1f} MW", f"{res['delta_mw']:+,.1f} MW vs baseline")
                s2.metric("Historical Baseline Lag", f"{res['baseline_mw']:,.1f} MW")
                pct_delta = (res["delta_mw"] / max(res["baseline_mw"], 1.0)) * 100.0
                st.markdown(
                    f'<div class="inline-note">'
                    f'Model: <strong>{res["model_used"]}</strong> · Weather delta: <strong>{pct_delta:+.2f}%</strong>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown("""
            <div class="empty-state">
              <p class="empty-state-title">No inference run yet</p>
              <p class="empty-state-body">
                Adjust meteorological sliders or select a scenario preset on the left, then click
                <strong>Run Prediction</strong> to compute demand estimates across Zone 1, Zone 2, Zone 3,
                and Total Grid Demand against the historical lag baseline.
              </p>
            </div>
            """, unsafe_allow_html=True)


with tabs[1]:
    st.markdown(f"""
    <div class="section-header">
      <h2 class="section-title">24-Hour Recursive Horizon Forecast</h2>
      <p class="section-desc">
        Sequential 24-hour load trajectory for {FORECAST_LOCATION} using Open-Meteo hourly weather
        forecasts and autoregressive lag feedback.
      </p>
    </div>
    """, unsafe_allow_html=True)

    run_24h = st.button("Generate 24-Hour Forecast", type="primary", key="run_24h_btn")

    if run_24h:
        try:
            with st.spinner("Fetching hourly weather and running 24-step recursive forecast..."):
                live = fetch_open_meteo_hourly("Delhi")
                f_df = forecast_next_24(hourly_df, live["weather"], hourly_artifact)
                f_df = add_empirical_bands(f_df)
                record_live_forecast(f_df, live["location"], live["timezone"])
                st.session_state["live_24h_forecast"] = {
                    "location": live["location"],
                    "timezone": live["timezone"],
                    "frame": f_df,
                }
        except Exception as exc:
            st.error(f"Could not generate 24-hour forecast: {exc}")

    saved_24h = st.session_state.get("live_24h_forecast")
    if saved_24h:
        frame = saved_24h["frame"]
        st.markdown(
            f'<div class="mono-meta" style="margin: 18px 0 16px 0;">'
            f'{saved_24h["location"].upper()} · {saved_24h["timezone"]} · '
            f'{frame["Datetime"].min()} TO {frame["Datetime"].max()}'
            f'</div>',
            unsafe_allow_html=True,
        )

        p_cols = st.columns(4)
        for col, target, label in zip(p_cols[:3], TARGETS, ["Zone 1 Peak", "Zone 2 Peak", "Zone 3 Peak"]):
            peak_row = frame.loc[frame[target].idxmax()]
            col.metric(label, f"{peak_row[target]:,.0f} MW", pd.Timestamp(peak_row["Datetime"]).strftime("%a %d %b · %H:%M"))

        if "Power demand" in frame:
            tot_peak = frame.loc[frame["Power demand"].idxmax()]
            p_cols[3].metric("Total Demand Peak", f"{tot_peak['Power demand']:,.0f} MW", pd.Timestamp(tot_peak["Datetime"]).strftime("%a %d %b · %H:%M"))

        st.write("")
        plot_cols = [*TARGETS, "Combined_Zones"]
        if "Power demand" in frame:
            plot_cols.append("Power demand")

        chart_data = frame.set_index("Datetime")[plot_cols].rename(columns={
            "demand_zone_1_mw": "Zone 1",
            "demand_zone_2_mw": "Zone 2",
            "demand_zone_3_mw": "Zone 3",
            "Combined_Zones": "Combined Zones Sum",
            "Power demand": "Total Power Demand",
        })
        st.line_chart(chart_data, width="stretch")

        frame_display = frame.copy()
        numeric_f = frame_display.select_dtypes(include=[np.number]).columns
        frame_display[numeric_f] = frame_display[numeric_f].round(2)
        st.dataframe(frame_display, width="stretch", hide_index=True)
        st.download_button(
            "Export CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="smart_grid_24h_forecast.csv",
            mime="text/csv",
        )
    else:
        st.markdown("""
        <div class="empty-state" style="margin-top: 16px;">
          <p class="empty-state-title">No 24-hour trajectory generated</p>
          <p class="empty-state-body">
            Click <strong>Generate 24-Hour Forecast</strong> to fetch upcoming hourly weather and roll forward
            recursive demand predictions across all 24 hours.
          </p>
        </div>
        """, unsafe_allow_html=True)


with tabs[2]:
    st.markdown("""
    <div class="section-header">
      <h2 class="section-title">Historical Grid Analytics (2021–2024)</h2>
      <p class="section-desc">
        Inspect continuous hourly demand series and meteorological distributions across the 4-year observation window.
      </p>
    </div>
    """, unsafe_allow_html=True)

    hist_date_range = st.date_input(
        "Date Range",
        value=(last_date - pd.Timedelta(days=30), last_date),
        min_value=first_date,
        max_value=last_date,
        key="hist_range_picker",
    )

    if isinstance(hist_date_range, (tuple, list)) and len(hist_date_range) == 2:
        h_start, h_end = hist_date_range
    else:
        h_start, h_end = first_date, last_date

    filtered_hist = hourly_df.loc[
        hourly_df["Datetime"].dt.date.between(h_start, h_end)
    ].copy()

    chart_hist = filtered_hist.set_index("Datetime")[[*TARGETS, "Power demand"]].rename(columns={
        "demand_zone_1_mw": "Zone 1 Demand",
        "demand_zone_2_mw": "Zone 2 Demand",
        "demand_zone_3_mw": "Zone 3 Demand",
        "Power demand": "Total Power Demand",
    })
    st.line_chart(chart_hist, width="stretch")

    with st.expander("Summary Statistics & Distribution Tables"):
        stats_col1, stats_col2 = st.columns(2)
        with stats_col1:
            st.markdown('<div class="group-label">Demand Distributions (MW)</div>', unsafe_allow_html=True)
            st.dataframe(filtered_hist[[*TARGETS, "Power demand"]].describe().T[["mean", "std", "min", "50%", "max"]].round(1), width="stretch")
        with stats_col2:
            st.markdown('<div class="group-label">Weather Distributions</div>', unsafe_allow_html=True)
            weather_col_list = list(WEATHER_FIELDS.keys())
            st.dataframe(filtered_hist[weather_col_list].describe().T[["mean", "std", "min", "50%", "max"]].round(1), width="stretch")


with tabs[3]:
    st.markdown("""
    <div class="section-header">
      <h2 class="section-title">Model Benchmarks &amp; Chronological Evaluation</h2>
      <p class="section-desc">
        Evaluated on a strict forward chronological test split (late 2024 holdout, 58,930 observations)
        with zero future data leakage.
      </p>
    </div>
    """, unsafe_allow_html=True)

    metrics_csv_path = ROOT / "reports" / "model_comparison.csv"
    if metrics_csv_path.exists():
        comp_df = pd.read_csv(metrics_csv_path)
        st.dataframe(
            comp_df[["Target", "Model", "Test_MAE", "Test_RMSE", "Test_R2", "Test_MAPE", "Is_Best"]].round(3),
            width="stretch",
            hide_index=True,
        )

    st.markdown('<div class="group-label" style="margin-top: 32px;">Held-Out Test Window Plots</div>', unsafe_allow_html=True)
    plot_c1, plot_c2 = st.columns(2, gap="large")
    with plot_c1:
        eval_plot_path = ROOT / "reports" / "actual_vs_predicted.png"
        if eval_plot_path.exists():
            st.image(str(eval_plot_path), caption="Total Power Demand: Actual vs Predicted (1-Week Test Window)", width="stretch")
    with plot_c2:
        zones_plot_path = ROOT / "reports" / "zone_comparison.png"
        if zones_plot_path.exists():
            st.image(str(zones_plot_path), caption="Three-Zone Breakdown: Actual vs Predicted Demand", width="stretch")


with tabs[4]:
    st.markdown("""
    <div class="section-header">
      <h2 class="section-title">Operational Actuals &amp; Forecast Log</h2>
      <p class="section-desc">
        Review recorded 24-hour forecast runs and observed post-forecast meter readings.
      </p>
    </div>
    """, unsafe_allow_html=True)

    live_records = load_live_forecasts()
    observed_actuals = load_observed_actuals()

    if not live_records.empty:
        st.markdown('<div class="group-label">Recent Live Forecasts</div>', unsafe_allow_html=True)
        numeric_cols = live_records.select_dtypes(include=[np.number]).columns
        display_live = live_records.tail(24).copy()
        display_live[numeric_cols] = display_live[numeric_cols].round(2)
        st.dataframe(display_live, width="stretch", hide_index=True)
    else:
        st.markdown("""
        <div class="empty-state">
          <p class="empty-state-title">No live forecast runs logged</p>
          <p class="empty-state-body">
            Run a 24-hour horizon forecast in the <strong>24-Hour Forecast</strong> tab to initialize
            timestamped operational records here.
          </p>
        </div>
        """, unsafe_allow_html=True)

    if not observed_actuals.empty:
        st.markdown('<div class="group-label">Recorded Observations</div>', unsafe_allow_html=True)
        numeric_act = observed_actuals.select_dtypes(include=[np.number]).columns
        display_act = observed_actuals.tail(24).copy()
        display_act[numeric_act] = display_act[numeric_act].round(2)
        st.dataframe(display_act, width="stretch", hide_index=True)

st.markdown("""
<div class="app-footer">
  <span>SMARTGRID FORECASTING CONSOLE</span>
  <span>CHRONOLOGICAL SPLIT · ZERO LEAKAGE · 5-MIN &amp; HOURLY PIPELINE</span>
</div>
""", unsafe_allow_html=True)
