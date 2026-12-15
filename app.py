"""HK WeatherCast — live 14-day, six-variable weather forecasting app."""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib.ticker import MaxNLocator

from app_config import (
    APP_DIR,
    ARTIFACT_DIR,
    CITY,
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    HORIZON_HOURS,
    HORIZON_OPTIONS,
    LIVE_SNAPSHOT,
    LOOKBACK_HOURS,
    MODEL_FEATURES,
    MODEL_FILENAME,
    TIME_FEATURES,
    VARIABLE_LABELS,
    VARIABLE_UNITS,
    VARIABLES,
    LOWER_BOUNDS,
    UPPER_BOUNDS,
)
from live_data import fetch_live, load_snapshot, save_snapshot
from model_multi import MultiVariableLSTM

st.set_page_config(
    page_title="HK WeatherCast",
    page_icon="⛅",
    layout="wide",
)

CSS = """
<style>
:root {
  --ink: #10303c;
  --muted: #607982;
  --cyan: #087f8c;
  --deep: #0b2f3e;
  --line: rgba(12, 47, 63, 0.10);
}
.stApp {
  background:
    radial-gradient(1000px 480px at 86% -15%, rgba(139, 219, 213, 0.30), transparent 62%),
    radial-gradient(800px 450px at -10% 25%, rgba(255, 213, 170, 0.16), transparent 55%),
    #f4fafb;
}
.block-container {
  padding: 1.8rem clamp(1.25rem, 3vw, 3rem) 3rem clamp(1.25rem, 3vw, 3rem);
  max-width: 100%;
}
.hero {
  display: flex;
  justify-content: space-between;
  gap: 28px;
  padding: 30px 34px;
  border-radius: 22px;
  background: linear-gradient(120deg, #0b2f3e 0%, #0d5668 56%, #0a7b88 100%);
  color: #f6fdff;
  box-shadow: 0 18px 50px rgba(9, 53, 69, 0.18);
  margin-bottom: 18px;
}
.hero .eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.15em;
  text-transform: uppercase;
  color: #b7e4e5;
  font-weight: 700;
  margin-bottom: 8px;
}
.hero h1 { margin: 0; font-size: 2.55rem; letter-spacing: -0.03em; line-height: 1.02; }
.hero p { margin: 12px 0 0 0; color: #d4f0f2; font-size: 1.0rem; max-width: 720px; }
.hero-right { min-width: 190px; text-align: right; align-self: center; }
.now-icon { font-size: 2.4rem; line-height: 1; margin-bottom: 4px; }
.now-temp { font-size: 3.2rem; font-weight: 700; letter-spacing: -0.04em; line-height: 1.0; }
.now-desc { font-size: 1.0rem; color: #d4f0f2; margin-top: 4px; }
.now-meta { font-size: 0.8rem; color: #b7e4e5; margin-top: 6px; }
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.14);
  color: #e7fbfb;
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.02em;
}
div[data-testid="stMetric"] {
  background: rgba(255, 255, 255, 0.84);
  border: 1px solid var(--line);
  border-radius: 15px;
  padding: 12px 15px;
  box-shadow: 0 6px 22px rgba(14, 61, 74, 0.055);
}
div[data-testid="stMetricLabel"] { color: #66808a; }
div[data-testid="stMetricValue"] { color: #10313d; }
.left-panel-marker { display: none; }
div[data-testid="stColumn"]:has(.left-panel-marker) {
  background: rgba(255, 255, 255, 0.76);
  border: 1px solid rgba(12, 47, 63, 0.08);
  border-radius: 20px;
  padding: 18px 16px 10px 16px;
  box-shadow: 0 10px 30px rgba(14, 61, 74, 0.06);
}
.small-label { color: #78909a; text-transform: uppercase; font-size: 0.72rem; letter-spacing: 0.12em; font-weight: 700; }
.callout {
  padding: 14px 18px;
  border-radius: 14px;
  background: rgba(255,255,255,0.78);
  border-left: 4px solid #0b8794;
  color: #23434e;
  margin: 8px 0 14px 0;
  box-shadow: 0 5px 20px rgba(14,61,74,0.05);
}
.fine-print { color: #7d949c; font-size: 0.78rem; line-height: 1.55; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu { visibility: hidden; height: 0; }
@media (max-width: 900px) {
  .hero { flex-direction: column; }
  .hero-right { text-align: left; }
}
</style>
"""

VARIABLE_COLORS = {
    "temperature_2m": "#e76f51",
    "relative_humidity_2m": "#2a9d8f",
    "pressure_msl": "#6a4c93",
    "wind_speed_10m": "#26777a",
    "precipitation": "#3a86ff",
    "cloud_cover": "#7c8b91",
}
DISPLAY_DECIMALS = {
    "temperature_2m": 1,
    "relative_humidity_2m": 0,
    "pressure_msl": 1,
    "wind_speed_10m": 1,
    "precipitation": 2,
    "cloud_cover": 0,
}


def _read_model_url() -> str | None:
    env_url = os.environ.get("WEATHERCAST_MODEL_URL")
    if env_url:
        return env_url.strip()
    link_file = APP_DIR / "model_link.txt"
    if not link_file.exists():
        return None
    for raw_line in link_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("model_url="):
            line = line.split("=", 1)[1].strip()
        if line.startswith("http://") or line.startswith("https://"):
            return line
    return None


@st.cache_resource
def load_model() -> tuple[MultiVariableLSTM, str]:
    candidates = [
        Path(os.environ.get("WEATHERCAST_MODEL_PATH", "")).expanduser() if os.environ.get("WEATHERCAST_MODEL_PATH") else None,
        APP_DIR / "weights" / MODEL_FILENAME,
        APP_DIR / MODEL_FILENAME,
        APP_DIR.parent / "models" / MODEL_FILENAME,
    ]
    path = next((Path(candidate) for candidate in candidates if candidate is not None and Path(candidate).exists()), None)
    if path is None:
        url = _read_model_url()
        if not url:
            raise FileNotFoundError(
                f"No model found. Put {MODEL_FILENAME} in application/weights/, set WEATHERCAST_MODEL_PATH, "
                "or set a public URL in application/model_link.txt."
            )
        path = APP_DIR / ".cache" / MODEL_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with st.spinner("Downloading model weights..."):
                urllib.request.urlretrieve(url, path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MultiVariableLSTM(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, str(path)


@st.cache_data
def load_artifacts() -> tuple[dict, dict, dict]:
    scaler = dict(np.load(ARTIFACT_DIR / "scaler.npz", allow_pickle=True))
    metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text(encoding="utf-8"))
    quantiles = dict(np.load(ARTIFACT_DIR / "residual_quantiles.npz", allow_pickle=True))
    return scaler, metrics, quantiles


@st.cache_data(ttl=600, show_spinner="Loading live weather data...")
def get_weather() -> dict:
    try:
        return {"data": fetch_live(), "error": None}
    except Exception as live_error:  # noqa: BLE001
        if LIVE_SNAPSHOT.exists():
            return {"data": load_snapshot(), "error": str(live_error)}
        return {"data": None, "error": str(live_error)}


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    hour = frame["time"].dt.hour
    day_of_year = frame["time"].dt.dayofyear
    frame = frame.copy()
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return frame


def condition(cloud: float, precipitation: float) -> tuple[str, str]:
    if precipitation >= 0.5:
        return "Rain", "🌧️"
    if cloud >= 80:
        return "Overcast", "☁️"
    if cloud >= 40:
        return "Partly cloudy", "⛅"
    return "Mostly clear", "☀️"


def predict(model: MultiVariableLSTM, live: dict, scaler: dict, quantiles: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    frame = add_time_features(live["hourly"])
    raw_features = frame[MODEL_FEATURES].to_numpy(dtype=np.float32)
    feature_mean = scaler["feature_mean"]
    feature_scale = scaler["feature_scale"]
    target_mean = scaler["target_mean"]
    target_scale = scaler["target_scale"]
    x = (raw_features[-LOOKBACK_HOURS:] - feature_mean[None, :]) / feature_scale[None, :]
    with torch.inference_mode():
        normalized = model(torch.from_numpy(x.astype(np.float32))[None, :, :]).numpy()[0]
    predictions = normalized * target_scale[None, :] + target_mean[None, :]
    lower = predictions + quantiles["q10"]
    upper = predictions + quantiles["q90"]
    lower_bounds = np.array([LOWER_BOUNDS[column] for column in FEATURE_COLUMNS])
    upper_bounds = np.array([UPPER_BOUNDS[column] for column in FEATURE_COLUMNS])
    predictions = np.clip(predictions, lower_bounds[None, :], upper_bounds[None, :])
    lower = np.clip(lower, lower_bounds[None, :], upper_bounds[None, :])
    upper = np.clip(upper, lower_bounds[None, :], upper_bounds[None, :])
    start = pd.Timestamp(live["hourly"]["time"].iloc[-1]) + pd.Timedelta(hours=1)
    times = pd.date_range(start=start, periods=HORIZON_HOURS, freq="h")
    return predictions, lower, upper, times


def time_axis(ax: plt.Axes, hours: int) -> None:
    if hours <= 24:
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    elif hours <= 168:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))


def forecast_figure(live: dict, times: pd.DatetimeIndex, predictions: np.ndarray, lower: np.ndarray, upper: np.ndarray, variable: str, hours: int, show_band: bool, show_history: bool, selected_time: pd.Timestamp | None = None) -> plt.Figure:
    variable_index = FEATURE_COLUMNS.index(variable)
    label = VARIABLE_LABELS[variable]
    unit = VARIABLE_UNITS[variable]
    history_times = live["hourly"]["time"]
    history_values = live["hourly"][variable].to_numpy(dtype=np.float32)
    future_times = times[:hours]
    future_values = predictions[:hours, variable_index]
    fig, ax = plt.subplots(figsize=(11.6, 4.4))
    if show_history:
        ax.plot(history_times, history_values, color="#173f4d", lw=2.0, label="Previous 72 hours")
        ax.axvspan(history_times.iloc[0], history_times.iloc[-1] + pd.Timedelta(hours=1), color="#e6f2f3", alpha=0.55, zorder=0)
    if show_band:
        ax.fill_between(future_times, lower[:hours, variable_index], upper[:hours, variable_index], color="#8ad4d8", alpha=0.32, linewidth=0, label="80% prediction interval")
    ax.plot(future_times, future_values, color=VARIABLE_COLORS[variable], lw=2.4, label="Forecast")
    ax.axvline(future_times[0], color="#6f8791", lw=1.1, ls="--", alpha=0.85)
    if selected_time is not None and selected_time in future_times:
        selected_index = int(future_times.get_loc(selected_time))
        ax.axvline(selected_time, color="#9d4d32", lw=1.0, ls=":", alpha=0.9)
        ax.scatter([selected_time], [future_values[selected_index]], color="#9d4d32", s=46, zorder=6)
    ax.set_title(f"{label}: next {hours // 24} day{'s' if hours > 24 else ''}", loc="left", fontweight="bold")
    ax.set_ylabel(f"{label} ({unit})")
    ax.set_xlabel("Hong Kong local time (UTC+8)")
    time_axis(ax, hours)
    ax.grid(axis="y", color="#c6dce1", alpha=0.55, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adc3ca")
    ax.legend(loc="upper left", frameon=False, ncol=4, fontsize=9)
    ax.margins(x=0.012)
    fig.tight_layout()
    return fig


def all_variables_figure(times: pd.DatetimeIndex, predictions: np.ndarray, hours: int) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.3))
    for ax, (variable, label, unit), index in zip(axes.flat, VARIABLES, range(len(VARIABLES))):
        values = predictions[:hours, index]
        ax.plot(times[:hours], values, color=VARIABLE_COLORS[variable], lw=1.8)
        ax.set_title(f"{label} ({unit})", loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel(unit, fontsize=8.5)
        time_axis(ax, hours)
        ax.grid(axis="y", color="#c6dce1", alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#adc3ca")
        ax.tick_params(labelsize=8)
        if variable in ("relative_humidity_2m", "cloud_cover"):
            ax.set_ylim(0, 100)
        if variable == "precipitation":
            ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


def value_range(values: np.ndarray, variable: str, unit: str) -> str:
    if variable == "precipitation":
        return f"{values.sum():.1f} mm total"
    if variable == "wind_speed_10m":
        return f"{values.max():.1f} km/h max"
    if variable == "cloud_cover":
        return f"{values.mean():.0f}% avg."
    return f"{values.min():.1f}–{values.max():.1f} {unit}"


def daily_table(times: pd.DatetimeIndex, predictions: np.ndarray, variable: str, hours: int) -> pd.DataFrame:
    index = FEATURE_COLUMNS.index(variable)
    values = predictions[:hours, index]
    frame = pd.DataFrame({"time": times[:hours], "value": values})
    frame["day"] = frame["time"].dt.date
    rows = []
    for day, group in frame.groupby("day", sort=True):
        if variable == "precipitation":
            rows.append({"Day": day.strftime("%a %d %b"), "Total (mm)": f"{group['value'].sum():.1f}", "Max (mm)": f"{group['value'].max():.1f}"})
        elif variable == "wind_speed_10m":
            rows.append({"Day": day.strftime("%a %d %b"), "Max (km/h)": f"{group['value'].max():.1f}", "Mean (km/h)": f"{group['value'].mean():.1f}"})
        else:
            unit = VARIABLE_UNITS[variable]
            rows.append(
                {
                    "Day": day.strftime("%a %d %b"),
                    f"Min ({unit})": f"{group['value'].min():.1f}",
                    f"Max ({unit})": f"{group['value'].max():.1f}",
                    f"Mean ({unit})": f"{group['value'].mean():.1f}",
                }
            )
    return pd.DataFrame(rows)


def summary_table(live: dict, predictions: np.ndarray, hours: int) -> pd.DataFrame:
    rows = []
    for index, (variable, label, unit) in enumerate(VARIABLES):
        current = live["current"][variable]
        next24 = predictions[:24, index]
        horizon = predictions[:hours, index]
        if variable == "precipitation":
            now = f"{current:.1f} mm"
            next24_text = f"{next24.sum():.1f} mm total"
            horizon_text = f"{horizon.sum():.1f} mm total"
        elif variable == "wind_speed_10m":
            now = f"{current:.1f} km/h"
            next24_text = f"{next24.max():.1f} km/h max"
            horizon_text = f"{horizon.max():.1f} km/h max"
        elif variable == "cloud_cover":
            now = f"{current:.0f}%"
            next24_text = f"{next24.mean():.0f}% avg."
            horizon_text = f"{horizon.mean():.0f}% avg."
        else:
            now = f"{current:.1f} {unit}"
            next24_text = f"{next24.min():.1f}–{next24.max():.1f} {unit}"
            horizon_text = f"{horizon.min():.1f}–{horizon.max():.1f} {unit}"
        rows.append(
            {
                "Variable": label,
                "Now": now,
                "Next 24 h": next24_text,
                f"Next {hours // 24} day{'s' if hours > 24 else ''}": horizon_text,
            }
        )
    return pd.DataFrame(rows)


st.markdown(CSS, unsafe_allow_html=True)

try:
    scaler, metrics, quantiles = load_artifacts()
    model, model_path = load_model()
except Exception as exc:  # noqa: BLE001
    st.markdown('<div class="hero"><div><div class="eyebrow">HK WEATHERCAST</div><h1>HK WeatherCast</h1><p>Live 14-day Hong Kong weather forecasting.</p></div></div>', unsafe_allow_html=True)
    st.error(f"Application could not load its model or inference artifacts: {exc}")
    st.info("For local use, put the checkpoint in application/weights/ or set a public URL in application/model_link.txt.")
    st.stop()

weather_result = get_weather()
live = weather_result["data"]
live_error = weather_result["error"]
if live is None:
    st.error(f"No live weather data and no cached snapshot are available: {live_error}")
    st.stop()

if live["source"] == "live":
    badge = "LIVE DATA"
else:
    badge = "OFFLINE SNAPSHOT"

predictions, lower, upper, forecast_times = predict(model, live, scaler, quantiles)
forecast_start = forecast_times[0]
current_time = live["current_time"]
current_condition, current_icon = condition(live["current"]["cloud_cover"], live["current"]["precipitation"])
next24_condition, _ = condition(
    float(np.mean(predictions[:24, FEATURE_COLUMNS.index("cloud_cover")])),
    float(np.sum(predictions[:24, FEATURE_COLUMNS.index("precipitation")])),
)

left_col, main_col = st.columns([0.22, 0.78], gap="medium")

with left_col:
    st.markdown('<div class="left-panel-marker"></div>', unsafe_allow_html=True)
    st.markdown('<div class="small-label">Forecast options</div>', unsafe_allow_html=True)
    forecast_label = st.selectbox("Forecast length", list(HORIZON_OPTIONS.keys()), index=3)
    hours = HORIZON_OPTIONS[forecast_label]
    variable = st.selectbox(
        "Variable",
        [item[0] for item in VARIABLES],
        index=0,
        format_func=lambda key: f"{VARIABLE_LABELS[key]} ({VARIABLE_UNITS[key]})",
    )
    show_band = st.toggle("80% prediction band", value=True)
    show_history = st.toggle("Previous 72 hours", value=False)
    if st.button("Refresh live data", use_container_width=True):
        get_weather.clear()
        st.rerun()
    st.divider()
    st.markdown('<div class="small-label">Future time</div>', unsafe_allow_html=True)
    available_times = forecast_times[:hours]
    default_index = min(23, len(available_times) - 1)
    selected_dt = st.datetime_input(
        "Choose a date and hour (HKT)",
        value=available_times[default_index].to_pydatetime(),
        min_value=available_times[0].to_pydatetime(),
        max_value=available_times[-1].to_pydatetime(),
        step=timedelta(hours=1),
        format="YYYY/MM/DD",
        key=f"selected_future_time_{hours}",
    )
    selected_time = pd.Timestamp(selected_dt) if selected_dt is not None else available_times[default_index]
    if selected_time not in available_times:
        selected_time = available_times[int(np.argmin(np.abs(available_times - selected_time)))]
    selected_index = int(np.where(available_times == selected_time)[0][0])
    st.caption("The point forecast in the main panel follows this hour.")
    st.divider()
    st.markdown('<div class="small-label">Location</div>', unsafe_allow_html=True)
    st.write(f"**{CITY}**")
    st.caption(f"{live['latitude']:.3f}°N, {live['longitude']:.3f}°E · UTC+8")
    st.caption(f"Forecast starts {forecast_start:%d %b %Y, %H:00} HKT")
    st.divider()
    st.markdown('<div class="small-label">Model</div>', unsafe_allow_html=True)
    st.write("**2-layer LSTM**")
    st.caption("72-hour input · 336-hour output · 6 variables")
    st.caption("Trained from scratch · 2021–2024 train / 2025 validation / 2026 test")
    st.divider()
    st.markdown('<div class="small-label">Data</div>', unsafe_allow_html=True)
    st.caption("Live inputs: Open-Meteo Forecast API")
    st.caption("Training history: Open-Meteo Archive API")
    st.caption(f"Model: {Path(model_path).name}")

with main_col:
    st.markdown(
        f"""
        <div class="hero">
          <div>
            <div class="eyebrow">LIVE FORECAST · HONG KONG · 14-DAY HORIZON</div>
            <h1>HK WeatherCast</h1>
            <p>Six weather variables, one compact LSTM. A live 14-day outlook for Hong Kong, with uncertainty bands and a full model card.</p>
            <div style="margin-top:14px;"><span class="badge">{badge}</span> <span class="badge">Updated {current_time:%d %b %Y, %H:%M} HKT</span></div>
          </div>
          <div class="hero-right">
            <div class="now-icon">{current_icon}</div>
            <div class="now-temp">{live['current']['temperature_2m']:.1f}°C</div>
            <div class="now-desc">{current_condition}</div>
            <div class="now-meta">Humidity {live['current']['relative_humidity_2m']:.0f}% · Wind {live['current']['wind_speed_10m']:.1f} km/h</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if live["source"] == "snapshot":
        st.warning(
            f"The live Open-Meteo request failed, so the app is showing an offline snapshot from "
            f"{current_time:%d %b %Y, %H:%M} HKT. Use Refresh after connectivity returns."
        )


    st.markdown('<div class="small-label">Current conditions</div>', unsafe_allow_html=True)
    current = live["current"]
    current_cards = [
        (current["temperature_2m"], "Temperature", "°C", 1),
        (current["relative_humidity_2m"], "Humidity", "%", 0),
        (current["pressure_msl"], "Pressure", "hPa", 1),
        (current["wind_speed_10m"], "Wind", "km/h", 1),
        (current["precipitation"], "Rain", "mm", 1),
        (current["cloud_cover"], "Cloud", "%", 0),
    ]
    for row in (current_cards[:3], current_cards[3:]):
        columns = st.columns(3)
        for column, (value, label, unit, decimals) in zip(columns, row):
            column.metric(label, f"{value:.{decimals}f} {unit}")

    next24_temp = predictions[:24, FEATURE_COLUMNS.index("temperature_2m")]
    next24_rain = float(np.sum(predictions[:24, FEATURE_COLUMNS.index("precipitation")]))
    next24_wind = float(np.max(predictions[:24, FEATURE_COLUMNS.index("wind_speed_10m")]))
    if next24_rain >= 0.5:
        weather_phrase = f"rain expected ({next24_rain:.1f} mm total)"
    else:
        weather_phrase = f"{next24_condition.lower()} · rain {next24_rain:.1f} mm"
    st.markdown(
        f'<div class="callout"><b>Next 24 hours:</b> {next24_temp.min():.1f}–{next24_temp.max():.1f}°C · '
        f'{weather_phrase} · peak wind {next24_wind:.1f} km/h. '
        f'Forecast issued from the latest 72-hour window ending {live["hourly"]["time"].iloc[-1]:%d %b, %H:00} HKT.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(f"**Predicted at {selected_time:%a %d %b %Y, %H:00} HKT**")
        selected_rows = []
        for index, (key, label, unit) in enumerate(VARIABLES):
            digits = DISPLAY_DECIMALS[key]
            selected_rows.append(
                {
                    "Variable": label,
                    "Prediction": f"{predictions[selected_index, index]:.{digits}f} {unit}",
                    "80% interval": f"{lower[selected_index, index]:.{digits}f} – {upper[selected_index, index]:.{digits}f} {unit}",
                }
            )
        st.dataframe(pd.DataFrame(selected_rows), hide_index=True)
        st.caption("Point forecast and 80% prediction interval for every variable at the selected hour.")

    tab_forecast, tab_all, tab_accuracy = st.tabs(["Forecast", "All variables", "Accuracy & data"])

    with tab_forecast:
        fig = forecast_figure(live, forecast_times, predictions, lower, upper, variable, hours, show_band, show_history, selected_time)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption(
            "Model forecast from the previous 72 hours of weather data. "
            "The band is an 80% prediction interval calibrated from 2025 validation residuals."
        )

        left, right = st.columns([1.15, 0.85])
        with left:
            st.markdown("**All six variables at a glance**")
            st.dataframe(summary_table(live, predictions, hours), hide_index=True)
        with right:
            st.markdown("**How to read this**")
            st.write(
                "Daily and multi-day forecasts are generated by the same LSTM. "
                "The forecast starts at the next hour after the latest available input and runs for up to 14 days. "
                "Precipitation and cloud cover are harder to predict than temperature; treat them as scenario guidance, not guarantees."
            )

        st.markdown("**Daily summary**")
        st.dataframe(daily_table(forecast_times, predictions, variable, hours), hide_index=True)

        with st.expander("Hourly detail for the selected variable"):
            index = FEATURE_COLUMNS.index(variable)
            detail = pd.DataFrame(
                {
                    "Time (HKT)": forecast_times[:hours].strftime("%Y-%m-%d %H:00"),
                    f"Forecast ({VARIABLE_UNITS[variable]})": np.round(predictions[:hours, index], 2),
                    f"80% interval ({VARIABLE_UNITS[variable]})": [
                        f"{lo:.1f} – {hi:.1f}" for lo, hi in zip(lower[:hours, index], upper[:hours, index])
                    ],
                }
            )
            st.dataframe(detail, hide_index=True)

        export = pd.DataFrame({"time": forecast_times[:hours]})
        for index, (key, label, unit) in enumerate(VARIABLES):
            export[key] = np.round(predictions[:hours, index], 2)
        st.download_button(
            "Download forecast CSV",
            export.to_csv(index=False).encode("utf-8"),
            file_name=f"hk_weathercast_{forecast_label.replace(' ', '_')}.csv",
            mime="text/csv",
        )

    with tab_all:
        st.markdown("**Six-variable outlook for the selected horizon**")
        all_figure = all_variables_figure(forecast_times, predictions, hours)
        st.pyplot(all_figure, width="stretch")
        plt.close(all_figure)
        st.caption("Every panel uses the same 72-hour input window and the same trained model.")

    with tab_accuracy:
        st.markdown("**Test-set accuracy**")
        st.caption(
            f"2026 test period: {metrics['test']['start'][:10]} to {metrics['test']['end'][:10]} · "
            f"{metrics['test']['samples']:,} forecast windows. The model produces all 14 days directly."
        )
        coverage = metrics["prediction_interval"]
        st.metric("80% interval test coverage", f"{coverage['overall_test_coverage']:.1%}")
        rows = []
        for key, label, unit in VARIABLES:
            item = metrics["test"]["per_variable"][key]
            rows.append(
                {
                    "Variable": label,
                    "24 h MAE": f"{item['mae_24h']:.2f} {unit}",
                    "7 d MAE": f"{item['mae_7d']:.2f} {unit}",
                    "14 d MAE": f"{item['mae_14d']:.2f} {unit}",
                    "Seasonal naive 14 d": f"{item['seasonal_naive_mae']:.2f} {unit}",
                    "Improvement vs seasonal": f"{item['improvement_vs_seasonal_naive_pct']:.1f}%",
                    "Interval coverage": f"{coverage['coverage_by_variable'][key]:.1%}",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.markdown("**Model and pipeline**")
        st.write(
            "The model is a two-layer LSTM trained from scratch on 2021–2024 hourly data. It consumes 72 hours of six "
            "weather variables plus four cyclical time features and directly outputs 336 hours for all six variables. "
            "The model was selected on 2025 validation error, with 2026 held out for testing. Forecasts are clipped to "
            "physical ranges before display."
        )
        st.write(
            "This is a single-location, statistical forecasting demonstration for Hong Kong. It does not model "
            "typhoon intensity, nowcasting, official warnings, or air quality. Multi-day precipitation and cloud forecasts "
            "are particularly uncertain. Use the app as an exploratory tool rather than a source of official advice."
        )
        st.caption("Data: Open-Meteo Historical Weather API and Open-Meteo Forecast API. Built with PyTorch and Streamlit.")
        st.caption("HK WeatherCast · IERG4320/IEMS5726A · 2026-27 Term 1")

    st.markdown(
        '<div class="fine-print" style="margin-top:2rem;border-top:1px solid rgba(12,47,63,0.1);padding-top:1rem;">'
        'Live inputs and current conditions are from Open-Meteo. Future weather is produced by the submitted LSTM. '
        'Statistical forecasts can be wrong; this is not an official warning service.</div>',
        unsafe_allow_html=True,
    )
