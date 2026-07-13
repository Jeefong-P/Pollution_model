"""
PM2.5 Air Quality Analysis Dashboard
Built with Streamlit + Plotly

Pages:
  1. Overview        — live-style KPIs, AQI gauge, 30-day trend
  2. Historical      — full time-series, calendar heat-map, season/hour profiles
  3. ML Predictions  — actual vs predicted, scatter, feature importance
  4. Forecasting     — SARIMA 7-day ahead forecast
  5. Health Risk     — AQI distribution, exceedance analysis, WHO/EPA comparison
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR  = ROOT / "data"
MODEL_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PM2.5 Air Quality Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── AQI colour palette ───────────────────────────────────────────────────────
AQI_COLORS = {
    "Good":                           "#00E400",
    "Moderate":                       "#FFFF00",
    "Unhealthy for Sensitive Groups": "#FF7E00",
    "Unhealthy":                      "#FF0000",
    "Very Unhealthy":                 "#8F3F97",
    "Hazardous":                      "#7E0023",
}
AQI_CATEGORY_ORDER = list(AQI_COLORS.keys())


# ── Data loaders (cached) ─────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_main() -> pd.DataFrame:
    p = DATA_DIR / "pm25_with_aqi.csv"
    if not p.exists():
        st.error("Run `python run.py` first to generate data.")
        st.stop()
    df = pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")
    return df


@st.cache_data(ttl=300)
def load_daily() -> pd.DataFrame:
    p = DATA_DIR / "pm25_daily.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")


@st.cache_data(ttl=300)
def load_predictions() -> pd.DataFrame:
    p = DATA_DIR / "ml_predictions.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=["datetime"], index_col="datetime")


@st.cache_data(ttl=300)
def load_diurnal() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "diurnal_profile.csv")


@st.cache_data(ttl=300)
def load_seasonal() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "seasonal_profile.csv")


@st.cache_data(ttl=300)
def load_weekday() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "weekday_profile.csv")


@st.cache_data(ttl=300)
def load_exceedance() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "exceedance_summary.csv")


@st.cache_data(ttl=300)
def load_importance(name: str) -> pd.DataFrame:
    p = MODEL_DIR / f"{name}_importance.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, index_col=0)


@st.cache_data(ttl=600)
def run_forecast(steps: int = 168) -> pd.DataFrame:
    from src.forecaster import forecast
    df = load_main()
    return forecast(df["pm25"], steps=steps, use_daily=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def aqi_gauge(aqi: int) -> go.Figure:
    steps_colors = [
        {"range": [0, 50],   "color": "#00E400"},
        {"range": [50, 100], "color": "#FFFF00"},
        {"range": [100, 150],"color": "#FF7E00"},
        {"range": [150, 200],"color": "#FF0000"},
        {"range": [200, 300],"color": "#8F3F97"},
        {"range": [300, 500],"color": "#7E0023"},
    ]
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=aqi,
        title={"text": "Current AQI"},
        gauge={
            "axis":    {"range": [0, 500], "tickwidth": 1},
            "steps":   steps_colors,
            "threshold": {"line": {"color": "black", "width": 4}, "value": aqi},
        },
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def category_pie(df: pd.DataFrame) -> go.Figure:
    counts = df["aqi_cat"].value_counts().reindex(AQI_CATEGORY_ORDER).dropna()
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        marker_colors=[AQI_COLORS[c] for c in counts.index],
        hole=0.4,
    ))
    fig.update_layout(title="AQI Category Distribution", height=300, margin=dict(t=40, b=0))
    return fig


MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
DOW_NAMES   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]


# ── Sidebar ───────────────────────────────────────────────────────────────────
def sidebar(df: pd.DataFrame):
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/5a/Air_pollution_icon.svg/240px-Air_pollution_icon.svg.png", width=80)
    st.sidebar.title("PM2.5 Dashboard")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Historical Analysis", "ML Predictions", "Forecasting", "Health Risk"],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Date Range**")
    min_d = df.index.min().date()
    max_d = df.index.max().date()
    date_range = st.sidebar.date_input(
        "Select range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Data: Synthetic simulation (Bangkok-like climate)\n"
        "Model: AQI per 2024 EPA breakpoints\n"
        "Forecast: SARIMA with seasonal decomposition"
    )
    return page, date_range


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_overview(df: pd.DataFrame):
    st.title("🌫️ PM2.5 Air Quality — Overview")

    # Use 24-hour average for current AQI — EPA standard, avoids single-hour noise spikes
    last24h = df.loc[df.index >= df.index[-1] - pd.Timedelta(hours=24)]
    last7d  = df.loc[df.index >= df.index[-1] - pd.Timedelta(days=7)]
    pm25_24h_avg = last24h["pm25"].mean()

    from src.aqi_calculator import pm25_to_aqi as _p2a
    current = _p2a(pm25_24h_avg)
    current_aqi = current["aqi"]
    current_cat = current["category"]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("24h Avg PM2.5",  f"{pm25_24h_avg:.1f} ug/m3")
    col2.metric("Current AQI",    f"{current_aqi}")
    col3.metric("24h Peak",       f"{last24h['pm25'].max():.1f} ug/m3")
    col4.metric("7-Day Peak",     f"{last7d['pm25'].max():.1f} ug/m3")
    col5.metric("AQI Category",   current_cat)

    col_gauge, col_pie = st.columns([1, 1])
    with col_gauge:
        st.plotly_chart(aqi_gauge(current_aqi), use_container_width=True)
        health = {
            "Good":                           "Air is clean. Enjoy outdoor activities!",
            "Moderate":                       "Air quality is acceptable. Sensitive people should be cautious.",
            "Unhealthy for Sensitive Groups": "Sensitive groups should limit prolonged outdoor exertion.",
            "Unhealthy":                      "Everyone may start to experience health effects.",
            "Very Unhealthy":                 "Health alert: avoid outdoor activities.",
            "Hazardous":                      "Emergency conditions. Stay indoors.",
        }
        cat = current_cat
        color = AQI_COLORS.get(cat, "#888")
        st.markdown(
            f"<div style='background:{color}22;border-left:5px solid {color};padding:10px;border-radius:6px'>"
            f"<b>{cat}</b><br>{health.get(cat,'')}</div>",
            unsafe_allow_html=True,
        )
    with col_pie:
        st.plotly_chart(category_pie(df), use_container_width=True)

    st.markdown("### 30-Day PM2.5 Trend")
    daily = load_daily()
    last30 = daily.loc[daily.index >= daily.index[-1] - pd.Timedelta(days=30)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=last30.index, y=last30["daily_mean"], name="Daily Mean", line=dict(color="#4DA6FF")))
    fig.add_trace(go.Scatter(x=last30.index, y=last30["rolling_7d"],  name="7-Day Rolling", line=dict(color="#FF6B35", dash="dash")))
    fig.add_hline(y=15, line_dash="dot", line_color="#FFD700", annotation_text="WHO 15 μg/m³")
    fig.add_hline(y=35, line_dash="dot", line_color="#FF4444", annotation_text="EPA 35 μg/m³")
    fig.update_layout(yaxis_title="PM2.5 (μg/m³)", height=300, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def page_historical(df: pd.DataFrame, date_range):
    st.title("📈 Historical PM2.5 Analysis")

    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df_f = df.loc[start:end]
    daily = load_daily().loc[start:end]

    tab1, tab2, tab3, tab4 = st.tabs(["Time Series", "Diurnal & Seasonal", "Calendar Heatmap", "Correlations"])

    with tab1:
        resample_opt = st.selectbox("Resample", ["Hourly", "Daily", "Weekly"], index=1)
        freq_map = {"Hourly": "h", "Daily": "D", "Weekly": "W"}
        series = df_f["pm25"].resample(freq_map[resample_opt]).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name="PM2.5", fill="tozeroy", line=dict(color="#4DA6FF", width=1)))
        if resample_opt == "Daily" and not daily.empty:
            fig.add_trace(go.Scatter(x=daily.index, y=daily["rolling_30d"], name="30-Day MA", line=dict(color="#FF6B35", width=2)))
        fig.add_hrect(y0=0, y1=9,   fillcolor="#00E400", opacity=0.06, line_width=0)
        fig.add_hrect(y0=9, y1=35,  fillcolor="#FFFF00", opacity=0.06, line_width=0)
        fig.add_hrect(y0=35, y1=55, fillcolor="#FF7E00", opacity=0.06, line_width=0)
        fig.add_hrect(y0=55, y1=200,fillcolor="#FF0000", opacity=0.06, line_width=0)
        fig.update_layout(yaxis_title="PM2.5 (μg/m³)", height=400)
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Descriptive Statistics")
            from src.statistical_analysis import descriptive_stats
            s = descriptive_stats(df_f["pm25"])
            stats_df = pd.DataFrame([
                ("Count",    f"{s['count']:,}"),
                ("Mean",     f"{s['mean']:.2f} μg/m³"),
                ("Median",   f"{s['median']:.2f} μg/m³"),
                ("Std Dev",  f"{s['std']:.2f} μg/m³"),
                ("Min",      f"{s['min']:.2f} μg/m³"),
                ("P25",      f"{s['p25']:.2f} μg/m³"),
                ("P75",      f"{s['p75']:.2f} μg/m³"),
                ("P95",      f"{s['p95']:.2f} μg/m³"),
                ("Max",      f"{s['max']:.2f} μg/m³"),
                ("Skewness", f"{s['skewness']:.3f}"),
                ("Kurtosis", f"{s['kurtosis']:.3f}"),
                ("WHO Exceed", f"{s['who_exceedance_pct']:.1f}%"),
                ("EPA Exceed", f"{s['epa_exceedance_pct']:.1f}%"),
            ], columns=["Statistic", "Value"])
            st.dataframe(stats_df, hide_index=True, use_container_width=True)

        with col_b:
            st.subheader("AQI Category Breakdown")
            cat_counts = df_f["aqi_cat"].value_counts().reindex(AQI_CATEGORY_ORDER).dropna()
            cat_pct    = (cat_counts / len(df_f) * 100).round(1)
            cat_table  = pd.DataFrame({"Hours": cat_counts, "Percentage (%)": cat_pct})
            st.dataframe(cat_table, use_container_width=True)

    with tab2:
        col_left, col_right = st.columns(2)
        diurnal  = load_diurnal()
        seasonal = load_seasonal()
        weekday  = load_weekday()

        with col_left:
            st.subheader("Diurnal Profile (by Hour)")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=diurnal["hour"], y=diurnal["mean"],   name="Mean",   line=dict(color="#4DA6FF", width=2)))
            fig.add_trace(go.Scatter(x=diurnal["hour"], y=diurnal["median"], name="Median", line=dict(color="#FF6B35", dash="dash")))
            fig.add_trace(go.Scatter(
                x=list(diurnal["hour"]) + list(diurnal["hour"])[::-1],
                y=list(diurnal["p75"]) + list(diurnal["p25"])[::-1],
                fill="toself", fillcolor="rgba(77,166,255,0.15)", line=dict(width=0), name="IQR",
            ))
            fig.update_layout(xaxis_title="Hour of Day", yaxis_title="PM2.5 (μg/m³)", height=300)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Day-of-Week Profile")
            fig2 = go.Figure(go.Bar(
                x=DOW_NAMES,
                y=weekday["mean"],
                error_y=dict(type="data", array=weekday["std"]),
                marker_color="#4DA6FF",
            ))
            fig2.update_layout(yaxis_title="PM2.5 (μg/m³)", height=280)
            st.plotly_chart(fig2, use_container_width=True)

        with col_right:
            st.subheader("Seasonal Profile (by Month)")
            seasonal["month_name"] = seasonal["month"].apply(lambda m: MONTH_NAMES[m - 1])
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=seasonal["month_name"], y=seasonal["mean"],
                error_y=dict(type="data", array=seasonal["std"]),
                marker_color=px.colors.sequential.RdBu[::-1][:12],
                name="Mean",
            ))
            fig.update_layout(yaxis_title="PM2.5 (μg/m³)", height=300)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Monthly Max PM2.5")
            fig3 = go.Figure(go.Bar(
                x=seasonal["month_name"], y=seasonal["max"],
                marker_color="#FF4444",
            ))
            fig3.update_layout(yaxis_title="PM2.5 (μg/m³)", height=280)
            st.plotly_chart(fig3, use_container_width=True)

    with tab3:
        st.subheader("Calendar Heatmap — Daily Average PM2.5")
        daily_cal = df_f["pm25"].resample("D").mean()
        if len(daily_cal) > 0:
            cal_df = daily_cal.reset_index()
            cal_df.columns = ["date", "pm25"]
            cal_df["week"]    = cal_df["date"].dt.isocalendar().week.astype(int)
            cal_df["weekday"] = cal_df["date"].dt.weekday
            cal_df["year"]    = cal_df["date"].dt.year
            cal_df["month"]   = cal_df["date"].dt.month

            years = cal_df["year"].unique()
            for yr in sorted(years):
                sub = cal_df[cal_df["year"] == yr]
                pivot = sub.pivot_table(index="weekday", columns="week", values="pm25")
                fig = go.Figure(go.Heatmap(
                    z=pivot.values,
                    x=pivot.columns,
                    y=DOW_NAMES,
                    colorscale="RdYlGn_r",
                    zmin=0, zmax=120,
                    colorbar=dict(title="μg/m³"),
                ))
                fig.update_layout(title=f"Calendar Heatmap {yr}", height=220, margin=dict(t=40, b=20))
                st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.subheader("Correlation of PM2.5 with Meteorological Variables")
        from src.statistical_analysis import correlation_matrix
        pearson, spearman = correlation_matrix(df_f)
        col_p, col_s = st.columns(2)
        with col_p:
            st.markdown("**Pearson Correlation**")
            fig = px.imshow(pearson, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, height=350)
            st.plotly_chart(fig, use_container_width=True)
        with col_s:
            st.markdown("**Spearman Correlation**")
            fig2 = px.imshow(spearman, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, height=350)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Scatter — PM2.5 vs Wind Speed")
        sample = df_f.sample(min(2000, len(df_f)), random_state=1)
        fig3 = px.scatter(
            sample, x="wind_speed", y="pm25", color="aqi_cat",
            color_discrete_map=AQI_COLORS, opacity=0.5,
            labels={"wind_speed": "Wind Speed (m/s)", "pm25": "PM2.5 (μg/m³)"},
            height=350,
        )
        st.plotly_chart(fig3, use_container_width=True)


def page_ml(df: pd.DataFrame):
    st.title("🤖 ML Model — PM2.5 Prediction")

    pred_df = load_predictions()
    if pred_df.empty:
        st.warning("No ML predictions found. Run `python run.py` first.")
        return

    rf_imp  = load_importance("rf")
    xgb_imp = load_importance("xgb")

    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Residuals", "Feature Importance"])

    with tab1:
        model_choice = st.selectbox("Model", [c.replace("_pred","").upper() for c in pred_df.columns if "_pred" in c])
        pred_col = model_choice.lower() + "_pred"

        sample = pred_df.loc[pred_df.index >= pred_df.index[-1] - pd.Timedelta(days=30)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sample.index, y=sample["actual"],  name="Actual",    line=dict(color="#4DA6FF")))
        fig.add_trace(go.Scatter(x=sample.index, y=sample[pred_col], name="Predicted", line=dict(color="#FF6B35", dash="dash")))
        fig.update_layout(title="Actual vs Predicted PM2.5 (Last 30 Days)", yaxis_title="PM2.5 (μg/m³)", height=380)
        st.plotly_chart(fig, use_container_width=True)

        # Metrics
        from src.ml_model import compute_metrics
        metrics = compute_metrics(pred_df["actual"].values, pred_df[pred_col].values)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RMSE",  f"{metrics['RMSE']:.2f} μg/m³")
        c2.metric("MAE",   f"{metrics['MAE']:.2f} μg/m³")
        c3.metric("R²",    f"{metrics['R2']:.4f}")
        c4.metric("MAPE",  f"{metrics['MAPE']:.1f}%")

        st.subheader("Predicted vs Actual Scatter")
        samp2 = pred_df.sample(min(3000, len(pred_df)), random_state=42)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=samp2["actual"], y=samp2[pred_col], mode="markers",
                                  marker=dict(color="#4DA6FF", opacity=0.4, size=4), name="Points"))
        max_val = max(samp2["actual"].max(), samp2[pred_col].max())
        fig2.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines",
                                  line=dict(color="red", dash="dash"), name="Perfect fit"))
        fig2.update_layout(xaxis_title="Actual PM2.5", yaxis_title="Predicted PM2.5", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        pred_col = (model_choice.lower() + "_pred") if 'model_choice' in dir() else "rf_pred"
        residuals = pred_df["actual"] - pred_df[pred_col]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=pred_df.index[-2000:], y=residuals.values[-2000:],
                                 mode="markers", marker=dict(size=2, color="#4DA6FF", opacity=0.5), name="Residual"))
        fig.add_hline(y=0, line_color="red", line_dash="dash")
        fig.update_layout(title="Residuals Over Time", yaxis_title="Residual (μg/m³)", height=350)
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.histogram(residuals, nbins=80, title="Residual Distribution",
                            labels={"value":"Residual (μg/m³)"}, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        col_l, col_r = st.columns(2)
        with col_l:
            if not rf_imp.empty:
                st.subheader("Random Forest — Feature Importance (Top 15)")
                top15 = rf_imp.head(15)
                fig = px.bar(top15, x="importance", y=top15.index, orientation="h",
                             color="importance", color_continuous_scale="Blues", height=400)
                fig.update_layout(yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)
        with col_r:
            if not xgb_imp.empty:
                st.subheader("XGBoost — Feature Importance (Top 15)")
                top15x = xgb_imp.head(15)
                fig2 = px.bar(top15x, x="importance", y=top15x.index, orientation="h",
                              color="importance", color_continuous_scale="Oranges", height=400)
                fig2.update_layout(yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig2, use_container_width=True)


def page_forecast(df: pd.DataFrame):
    st.title("🔮 PM2.5 Forecasting (7-Day Ahead)")

    st.info("SARIMA model fitted on 24-hour aggregated daily data with weekly seasonality (s=7). Bands show 90% confidence interval.")

    with st.spinner("Running SARIMA forecast..."):
        fc_df = run_forecast(steps=168)

    history = df["pm25"].loc[df.index >= df.index[-1] - pd.Timedelta(days=14)].resample("D").mean()
    fc_daily = fc_df["forecast"].resample("D").mean()
    lo_daily = fc_df["lower_ci"].resample("D").mean()
    hi_daily = fc_df["upper_ci"].resample("D").mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, name="Historical (14d)",
                             line=dict(color="#4DA6FF", width=2)))
    fig.add_trace(go.Scatter(x=fc_daily.index, y=fc_daily.values, name="Forecast",
                             line=dict(color="#FF6B35", width=2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=list(fc_daily.index) + list(fc_daily.index)[::-1],
        y=list(hi_daily.values) + list(lo_daily.values)[::-1],
        fill="toself", fillcolor="rgba(255,107,53,0.15)", line=dict(width=0), name="90% CI",
    ))
    fig.add_hline(y=15, line_dash="dot", line_color="#FFD700", annotation_text="WHO")
    fig.add_hline(y=35, line_dash="dot", line_color="#FF4444", annotation_text="EPA")
    fig.update_layout(yaxis_title="PM2.5 (μg/m³)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Table")
    fc_table = pd.DataFrame({
        "Date":           fc_daily.index.date,
        "Forecast (μg/m³)": fc_daily.values.round(1),
        "Lower CI":         lo_daily.values.round(1),
        "Upper CI":         hi_daily.values.round(1),
    })

    from src.aqi_calculator import pm25_to_aqi
    fc_table["Forecast AQI"] = fc_table["Forecast (μg/m³)"].apply(lambda x: pm25_to_aqi(x)["aqi"])
    fc_table["AQI Category"] = fc_table["Forecast (μg/m³)"].apply(lambda x: pm25_to_aqi(x)["category"])
    st.dataframe(fc_table, hide_index=True, use_container_width=True)


def page_health(df: pd.DataFrame, date_range):
    st.title("🏥 Health Risk Analysis")

    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df_f = df.loc[start:end]
    exceed = load_exceedance()

    WHO_THR, EPA_THR = 15.0, 35.0

    col1, col2, col3 = st.columns(3)
    who_exceed = (df_f["pm25"] > WHO_THR).mean() * 100
    epa_exceed = (df_f["pm25"] > EPA_THR).mean() * 100
    mean_pm25  = df_f["pm25"].mean()
    col1.metric("Mean PM2.5",       f"{mean_pm25:.1f} μg/m³",  delta=f"{mean_pm25 - WHO_THR:.1f} above WHO")
    col2.metric("WHO Exceedance",   f"{who_exceed:.1f}%",       delta_color="inverse")
    col3.metric("EPA Exceedance",   f"{epa_exceed:.1f}%",       delta_color="inverse")

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["AQI Distribution", "Annual Exceedance", "Risk Guidelines"])

    with tab1:
        st.subheader("PM2.5 Concentration Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df_f["pm25"], nbinsx=80, name="PM2.5",
                                   marker_color="#4DA6FF", opacity=0.75))
        for threshold, label, color in [(WHO_THR, "WHO", "#FFD700"), (EPA_THR, "EPA", "#FF4444")]:
            fig.add_vline(x=threshold, line_dash="dash", line_color=color,
                          annotation_text=f"{label} {threshold}μg/m³")
        fig.update_layout(xaxis_title="PM2.5 (μg/m³)", yaxis_title="Count", height=350)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("AQI Category Hours Distribution")
        cat_counts = df_f["aqi_cat"].value_counts().reindex(AQI_CATEGORY_ORDER).dropna()
        fig2 = go.Figure(go.Bar(
            x=cat_counts.index,
            y=cat_counts.values,
            marker_color=[AQI_COLORS[c] for c in cat_counts.index],
        ))
        fig2.update_layout(xaxis_title="AQI Category", yaxis_title="Hours", height=320)
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        if not exceed.empty:
            st.subheader("Annual Threshold Exceedance")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=exceed["year"].astype(str), y=exceed["who_exceed_pct"],
                                 name="WHO Exceedance %", marker_color="#FFD700"))
            fig.add_trace(go.Bar(x=exceed["year"].astype(str), y=exceed["epa_exceed_pct"],
                                 name="EPA Exceedance %", marker_color="#FF4444"))
            fig.update_layout(barmode="group", yaxis_title="% Days Exceeding", height=320)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(exceed, hide_index=True, use_container_width=True)

    with tab3:
        st.subheader("AQI Health Guidelines Reference")
        guidelines = [
            ("0–50",   "Good",                           "#00E400", "None",
             "Air quality is satisfactory. No risk."),
            ("51–100", "Moderate",                       "#CCCC00", "Unusually sensitive people",
             "Unusually sensitive people should consider limiting prolonged outdoor exertion."),
            ("101–150","Unhealthy for Sensitive Groups", "#FF7E00", "Elderly, children, asthma patients",
             "Sensitive groups should limit prolonged outdoor exertion."),
            ("151–200","Unhealthy",                      "#FF0000", "Everyone",
             "Everyone may begin to experience health effects. Limit outdoor activity."),
            ("201–300","Very Unhealthy",                 "#8F3F97", "Everyone",
             "Health alert: everyone may experience more serious health effects. Avoid outdoor activity."),
            ("301–500","Hazardous",                      "#7E0023", "Everyone",
             "Emergency conditions. Everyone should avoid all outdoor exertion."),
        ]
        for aqi_range, cat, color, who, msg in guidelines:
            st.markdown(
                f"<div style='background:{color}22;border-left:6px solid {color};"
                f"padding:10px 16px;border-radius:6px;margin:6px 0'>"
                f"<b>AQI {aqi_range} — {cat}</b><br>"
                f"<small>At risk: {who}</small><br>{msg}</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.caption(
            "Sources: EPA Air Quality Index (AQI) Basics (2024 revised breakpoints); "
            "WHO Global Air Quality Guidelines (2021); "
            "EPA NAAQS PM2.5 annual standard: 9 μg/m³, 24-hr standard: 35 μg/m³."
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Auto-refresh every 60 seconds on the Overview page so AQI stays current
    st_autorefresh(interval=60_000, key="dashboard_refresh")

    df = load_main()
    page, date_range = sidebar(df)

    if len(date_range) < 2:
        st.warning("Please select both start and end dates in the sidebar.")
        return

    if   page == "Overview":           page_overview(df)
    elif page == "Historical Analysis": page_historical(df, date_range)
    elif page == "ML Predictions":      page_ml(df)
    elif page == "Forecasting":         page_forecast(df)
    elif page == "Health Risk":         page_health(df, date_range)


if __name__ == "__main__":
    main()
