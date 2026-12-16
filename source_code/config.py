"""Shared configuration for HK WeatherCast."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
FIGURE_DIR = ARTIFACT_DIR / "figures"
MULTI_ARTIFACT_DIR = ARTIFACT_DIR / "multi"
MULTI_FIGURE_DIR = ARTIFACT_DIR / "figures_multi"
REPORT_ASSET_DIR = PROJECT_ROOT / "report" / "assets"

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------
APP_NAME = "HK WeatherCast"
CITY = "Hong Kong"
LATITUDE = 22.3193
LONGITUDE = 114.1694
TIMEZONE = "Asia/Hong_Kong"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

DATA_START = "2021-01-01"
DATA_END = "2026-12-14"

FEATURE_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "precipitation",
    "cloud_cover",
]
TARGET_COLUMN = "temperature_2m"

# Time features appended after the six weather features.
TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MODEL_FEATURES = FEATURE_COLUMNS + TIME_FEATURES

LOOKBACK_HOURS = 72
HORIZON_HOURS = 24
MULTI_HORIZON_HOURS = 336
TARGET_COLUMNS = FEATURE_COLUMNS
MULTI_MODEL_FILENAME = "hk_weathercast_multivar_14d.pt"
MULTI_PROCESSED_DIR = DATA_DIR / "processed_multi"

TRAIN_END = "2024-12-31 23:00"
VAL_START = "2025-01-01 00:00"
VAL_END = "2025-12-31 23:00"
TEST_START = "2026-01-01 00:00"
TEST_END = "2026-12-14 23:00"

# ---------------------------------------------------------------------------
# Model / training defaults
# ---------------------------------------------------------------------------
SEED = 42
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.20
BATCH_SIZE = 256
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 6
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MODEL_FILENAME = "hk_weathercast_lstm.pt"

# Short labels used in the UI and report.
FEATURE_LABELS = {
    "temperature_2m": "Temperature (°C)",
    "relative_humidity_2m": "Relative humidity (%)",
    "pressure_msl": "Sea-level pressure (hPa)",
    "wind_speed_10m": "Wind speed (km/h)",
    "precipitation": "Precipitation (mm)",
    "cloud_cover": "Cloud cover (%)",
}


def ensure_dirs() -> None:
    """Create runtime directories if they do not exist."""
    for path in (RAW_DIR, PROCESSED_DIR, MULTI_PROCESSED_DIR, MULTI_ARTIFACT_DIR, MODEL_DIR, FIGURE_DIR, MULTI_FIGURE_DIR, REPORT_ASSET_DIR):
        path.mkdir(parents=True, exist_ok=True)
