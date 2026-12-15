"""Constants shared by the live application."""

from __future__ import annotations

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "artifacts"
MODEL_FILENAME = "hk_weathercast_multivar_14d.pt"
MODEL_URL_FILE = APP_DIR / "model_link.txt"

CITY = "Hong Kong"
LATITUDE = 22.3193
LONGITUDE = 114.1694
TIMEZONE = "Asia/Hong_Kong"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
LIVE_SNAPSHOT = ARTIFACT_DIR / "live_snapshot.json"

LOOKBACK_HOURS = 72
HORIZON_HOURS = 336
HORIZON_DAYS = 14

FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
]
TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MODEL_FEATURES = FEATURE_COLUMNS + TIME_FEATURES

VARIABLES = [
    ("temperature_2m", "Temperature", "°C"),
    ("relative_humidity_2m", "Relative humidity", "%"),
    ("pressure_msl", "Sea-level pressure", "hPa"),
    ("wind_speed_10m", "Wind speed", "km/h"),
    ("precipitation", "Precipitation", "mm"),
    ("cloud_cover", "Cloud cover", "%"),
]
VARIABLE_LABELS = {key: label for key, label, _ in VARIABLES}
VARIABLE_UNITS = {key: unit for key, _, unit in VARIABLES}

LOWER_BOUNDS = {
    "temperature_2m": 0.0,
    "relative_humidity_2m": 0.0,
    "pressure_msl": 950.0,
    "wind_speed_10m": 0.0,
    "precipitation": 0.0,
    "cloud_cover": 0.0,
}
UPPER_BOUNDS = {
    "temperature_2m": 50.0,
    "relative_humidity_2m": 100.0,
    "pressure_msl": 1050.0,
    "wind_speed_10m": 200.0,
    "precipitation": 200.0,
    "cloud_cover": 100.0,
}

HORIZON_OPTIONS = {
    "1 day": 24,
    "3 days": 72,
    "7 days": 168,
    "14 days": 336,
}

DATA_CREDIT = "Open-Meteo Historical Weather API (training) and Forecast API (live inputs)"
