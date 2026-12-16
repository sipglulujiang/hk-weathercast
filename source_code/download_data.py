"""Download historical hourly weather data for Hong Kong from Open-Meteo.

Usage:
    python source_code/download_data.py

The script requests one calendar year at a time to stay well within the public
API limits, then concatenates the chunks into ``data/raw/hong_kong_hourly.csv``.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from config import (
    ARCHIVE_URL,
    DATA_END,
    DATA_START,
    FEATURE_COLUMNS,
    LATITUDE,
    LONGITUDE,
    RAW_DIR,
    TIMEZONE,
    ensure_dirs,
)

REQUEST_TIMEOUT = 90
MAX_RETRIES = 3
CHUNK_CSV_DIR = RAW_DIR / "chunks"


def _year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    chunks: list[tuple[str, str]] = []
    for year in range(start_date.year, end_date.year + 1):
        chunk_start = max(start_date, date(year, 1, 1))
        chunk_end = min(end_date, date(year, 12, 31))
        chunks.append((chunk_start.isoformat(), chunk_end.isoformat()))
    return chunks


def fetch_chunk(start: str, end: str, session: requests.Session) -> tuple[pd.DataFrame, dict]:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(FEATURE_COLUMNS),
        "timezone": TIMEZONE,
    }
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
            if "hourly" not in payload:
                raise RuntimeError(f"Unexpected API response: {payload}")
            frame = pd.DataFrame(payload["hourly"])
            frame["time"] = pd.to_datetime(frame["time"])
            return frame, {k: payload.get(k) for k in ("latitude", "longitude", "timezone", "elevation", "hourly_units")}
        except Exception as exc:  # noqa: BLE001 - retried for transient network failures
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {start}..{end}: {last_error}")


def main() -> None:
    ensure_dirs()
    CHUNK_CSV_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "HK-WeatherCast-course-project/1.0"})

    frames: list[pd.DataFrame] = []
    metadata: dict = {}
    for start, end in _year_chunks(DATA_START, DATA_END):
        cache = CHUNK_CSV_DIR / f"hong_kong_{start[:4]}.csv"
        if cache.exists() and cache.stat().st_size > 0:
            frame = pd.read_csv(cache, parse_dates=["time"])
            print(f"Using cached chunk {cache.name} ({len(frame)} rows)")
        else:
            frame, metadata = fetch_chunk(start, end, session)
            frame.to_csv(cache, index=False)
            print(f"Downloaded {start}..{end}: {len(frame)} rows")
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    data = data[["time", *FEATURE_COLUMNS]]

    out_path = RAW_DIR / "hong_kong_hourly.csv"
    data.to_csv(out_path, index=False)

    metadata = {
        **metadata,
        "city": "Hong Kong",
        "source": "Open-Meteo Historical Weather API",
        "api_url": ARCHIVE_URL,
        "requested_start": DATA_START,
        "requested_end": DATA_END,
        "downloaded_at": pd.Timestamp.now(tz="Asia/Hong_Kong").isoformat(),
        "rows": int(len(data)),
        "columns": list(data.columns),
        "first_timestamp": str(data["time"].min()),
        "last_timestamp": str(data["time"].max()),
    }
    (RAW_DIR / "hong_kong_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nWrote {out_path}")
    print(f"Rows: {len(data):,} | {data['time'].min()} -> {data['time'].max()}")
    print("Missing values per column:")
    print(data.isna().sum().to_string())


if __name__ == "__main__":
    main()
