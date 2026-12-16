"""Build supervised windows for 14-day, six-variable forecasting."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURE_COLUMNS,
    LOOKBACK_HOURS,
    MODEL_FEATURES,
    MULTI_HORIZON_HOURS,
    MULTI_PROCESSED_DIR,
    RAW_DIR,
    TARGET_COLUMNS,
    TEST_END,
    TEST_START,
    TIME_FEATURES,
    TRAIN_END,
    VAL_END,
    VAL_START,
    ensure_dirs,
)

SPLIT_RANGES = {
    "train": (None, TRAIN_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    hour = frame["time"].dt.hour
    day_of_year = frame["time"].dt.dayofyear
    frame = frame.copy()
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    frame["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return frame


def build_windows(
    frame: pd.DataFrame,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    target_mean: np.ndarray,
    target_scale: np.ndarray,
) -> dict[str, np.ndarray]:
    values = frame[MODEL_FEATURES].to_numpy(dtype=np.float32)
    targets = frame[TARGET_COLUMNS].to_numpy(dtype=np.float32)
    timestamps = frame["time"].to_numpy(dtype="datetime64[s]")

    x_list, y_list, target_start_list = [], [], []
    first_end = LOOKBACK_HOURS - 1
    last_end = len(frame) - MULTI_HORIZON_HOURS
    for end in range(first_end, last_end):
        input_raw = values[end - LOOKBACK_HOURS + 1 : end + 1]
        target_raw = targets[end + 1 : end + MULTI_HORIZON_HOURS + 1]
        x_list.append((input_raw - feature_mean) / feature_scale)
        y_list.append((target_raw - target_mean) / target_scale)
        target_start_list.append(timestamps[end + 1])

    return {
        "x": np.stack(x_list).astype(np.float32),
        "y": np.stack(y_list).astype(np.float32),
        "target_start": np.asarray(target_start_list, dtype="datetime64[s]"),
    }


def main() -> None:
    ensure_dirs()
    raw = pd.read_csv(RAW_DIR / "hong_kong_hourly.csv", parse_dates=["time"]).sort_values("time").reset_index(drop=True)
    if raw["time"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")
    if raw[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing weather values found.")

    frame = add_time_features(raw)
    train_frame = frame[frame["time"] <= pd.Timestamp(TRAIN_END)].copy()
    val_frame = frame[(frame["time"] >= pd.Timestamp(VAL_START)) & (frame["time"] <= pd.Timestamp(VAL_END))].copy()
    test_frame = frame[(frame["time"] >= pd.Timestamp(TEST_START)) & (frame["time"] <= pd.Timestamp(TEST_END))].copy()

    feature_scaler = StandardScaler().fit(train_frame[MODEL_FEATURES].to_numpy(dtype=np.float32))
    target_scaler = StandardScaler().fit(train_frame[TARGET_COLUMNS].to_numpy(dtype=np.float32))
    feature_mean = feature_scaler.mean_.astype(np.float32)
    feature_scale = feature_scaler.scale_.astype(np.float32)
    target_mean = target_scaler.mean_.astype(np.float32)
    target_scale = target_scaler.scale_.astype(np.float32)

    split_info: dict[str, Any] = {}
    for split_name, (start, end) in SPLIT_RANGES.items():
        if start is None:
            part = train_frame
        else:
            part = val_frame if split_name == "val" else test_frame
        arrays = build_windows(part, feature_mean, feature_scale, target_mean, target_scale)
        np.savez_compressed(MULTI_PROCESSED_DIR / f"{split_name}.npz", **arrays)
        split_info[split_name] = {
            "raw_start": str(part["time"].min()),
            "raw_end": str(part["time"].max()),
            "samples": int(len(arrays["x"])),
            "forecast_start_min": str(pd.to_datetime(arrays["target_start"]).min()),
            "forecast_start_max": str(pd.to_datetime(arrays["target_start"]).max()),
            "input_hours": LOOKBACK_HOURS,
            "horizon_hours": MULTI_HORIZON_HOURS,
            "targets": TARGET_COLUMNS,
        }
        print(f"{split_name:5s}: {len(arrays['x']):,} samples | shape {arrays['x'].shape} -> {arrays['y'].shape}")

    np.savez(
        MULTI_PROCESSED_DIR / "scaler.npz",
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        feature_names=np.array(MODEL_FEATURES),
        target_names=np.array(TARGET_COLUMNS),
    )
    metadata = {
        "city": "Hong Kong",
        "timezone": "Asia/Hong_Kong",
        "raw_rows": int(len(raw)),
        "feature_columns": FEATURE_COLUMNS,
        "time_features": TIME_FEATURES,
        "target_columns": TARGET_COLUMNS,
        "lookback_hours": LOOKBACK_HOURS,
        "horizon_hours": MULTI_HORIZON_HOURS,
        "train_end": TRAIN_END,
        "val_start": VAL_START,
        "val_end": VAL_END,
        "test_start": TEST_START,
        "test_end": TEST_END,
        "target_mean": target_mean.tolist(),
        "target_scale": target_scale.tolist(),
        "splits": split_info,
    }
    (MULTI_PROCESSED_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved multi-variable processed data to {MULTI_PROCESSED_DIR}")


if __name__ == "__main__":
    main()
