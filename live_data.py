"""Load current/recent weather for Hong Kong from Open-Meteo."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from app_config import (
    CITY,
    FEATURE_COLUMNS,
    FORECAST_URL,
    LATITUDE,
    LIVE_SNAPSHOT,
    LONGITUDE,
    TIMEZONE,
)

REQUEST_TIMEOUT = 30


def _normalise_payload(payload: dict, fetched_at: str, source: str) -> dict:
    hourly = pd.DataFrame(payload["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly = hourly.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    for column in FEATURE_COLUMNS:
        if column not in hourly:
            raise ValueError(f"Missing live column: {column}")
        hourly[column] = pd.to_numeric(hourly[column], errors="coerce")
        hourly[column] = hourly[column].interpolate(limit_direction="both")

    current = payload.get("current", {})
    current_time_raw = current.get("time") or str(hourly["time"].max())
    current_time = pd.Timestamp(current_time_raw)
    current_hour = current_time.floor("h")
    window = hourly[hourly["time"] <= current_hour].tail(72).reset_index(drop=True)
    if len(window) < 72:
        raise ValueError(f"Only {len(window)} recent hourly rows are available.")

    current_values = {}
    for column in FEATURE_COLUMNS:
        value = current.get(column)
        if value is None:
            value = window[column].iloc[-1]
        current_values[column] = float(value)

    return {
        "hourly": window,
        "current": current_values,
        "current_time": current_time,
        "source": source,
        "fetched_at": fetched_at,
        "latitude": payload.get("latitude", LATITUDE),
        "longitude": payload.get("longitude", LONGITUDE),
        "elevation": payload.get("elevation"),
        "timezone": payload.get("timezone", TIMEZONE),
        "units": payload.get("hourly_units", {}),
        "city": CITY,
    }


def fetch_live() -> dict:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(FEATURE_COLUMNS),
        "current": ",".join(FEATURE_COLUMNS),
        "past_days": 3,
        "forecast_days": 1,
        "timezone": TIMEZONE,
    }
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = requests.get(FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
            fetched_at = pd.Timestamp.now(tz=TIMEZONE).isoformat()
            return _normalise_payload(payload, fetched_at=fetched_at, source="live")
        except Exception as exc:  # noqa: BLE001 - fall back to a cached snapshot
            last_error = exc
    raise RuntimeError(f"Could not fetch live data: {last_error}")


def load_snapshot() -> dict:
    if not LIVE_SNAPSHOT.exists():
        raise FileNotFoundError("No live snapshot is available.")
    payload = json.loads(LIVE_SNAPSHOT.read_text(encoding="utf-8"))
    # The snapshot stores rows instead of column lists.
    hourly_rows = payload["hourly"]
    hourly_payload = {
        "time": [row["time"] for row in hourly_rows],
        **{column: [row[column] for row in hourly_rows] for column in FEATURE_COLUMNS},
    }
    normalised = _normalise_payload(
        {
            "hourly": hourly_payload,
            "current": payload["current"],
            "latitude": payload.get("latitude"),
            "longitude": payload.get("longitude"),
            "elevation": payload.get("elevation"),
            "timezone": payload.get("timezone", TIMEZONE),
            "hourly_units": payload.get("units", {}),
        },
        fetched_at=payload.get("fetched_at", ""),
        source="snapshot",
    )
    normalised["snapshot_time"] = payload.get("snapshot_time")
    return normalised


def save_snapshot(data: dict) -> Path:
    payload = {
        "snapshot_time": data["current_time"].isoformat(),
        "fetched_at": data["fetched_at"],
        "latitude": data["latitude"],
        "longitude": data["longitude"],
        "elevation": data["elevation"],
        "timezone": data["timezone"],
        "units": data["units"],
        "current": {"time": data["current_time"].isoformat(), **data["current"]},
        "hourly": [
            {"time": row["time"].isoformat(), **{column: float(row[column]) for column in FEATURE_COLUMNS}}
            for _, row in data["hourly"].iterrows()
        ],
    }
    LIVE_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    LIVE_SNAPSHOT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return LIVE_SNAPSHOT
