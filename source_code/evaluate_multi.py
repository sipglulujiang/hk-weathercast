"""Evaluate the 14-day, six-variable forecaster and create artifacts for the app."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from config import (
    ARTIFACT_DIR,
    FEATURE_COLUMNS,
    MODEL_DIR,
    MULTI_ARTIFACT_DIR,
    MULTI_HORIZON_HOURS,
    MULTI_MODEL_FILENAME,
    MULTI_PROCESSED_DIR,
    TARGET_COLUMNS,
    ensure_dirs,
)
from model_multi import MultiVariableLSTM

# Physical bounds used when converting predictions back to weather units.
LOWER_BOUNDS = np.array([-5.0, 0.0, 950.0, 0.0, 0.0, 0.0], dtype=np.float32)
UPPER_BOUNDS = np.array([50.0, 100.0, 1050.0, 200.0, 200.0, 100.0], dtype=np.float32)


def predict(model: torch.nn.Module, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size])
            chunks.append(model(batch).numpy())
    return np.concatenate(chunks, axis=0)


def mae_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    error = y_true - y_pred
    return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error**2)))


def clip_physical(values: np.ndarray) -> np.ndarray:
    return np.clip(values, LOWER_BOUNDS[None, None, :], UPPER_BOUNDS[None, None, :])


def main() -> None:
    ensure_dirs()
    checkpoint = torch.load(MODEL_DIR / MULTI_MODEL_FILENAME, map_location="cpu", weights_only=False)
    model = MultiVariableLSTM(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    scaler = np.load(MULTI_PROCESSED_DIR / "scaler.npz")
    feature_mean = scaler["feature_mean"]
    feature_scale = scaler["feature_scale"]
    target_mean = scaler["target_mean"]
    target_scale = scaler["target_scale"]

    val = np.load(MULTI_PROCESSED_DIR / "val.npz")
    test = np.load(MULTI_PROCESSED_DIR / "test.npz")

    val_pred_norm = predict(model, val["x"])
    test_pred_norm = predict(model, test["x"])
    y_val = val["y"] * target_scale[None, None, :] + target_mean[None, None, :]
    y_test = test["y"] * target_scale[None, None, :] + target_mean[None, None, :]
    val_pred = clip_physical(val_pred_norm * target_scale[None, None, :] + target_mean[None, None, :])
    test_pred = clip_physical(test_pred_norm * target_scale[None, None, :] + target_mean[None, None, :])

    # Baselines: persistence and seasonal naive (last 24h repeated for 14 days).
    x_raw_test = test["x"] * feature_scale[None, None, :] + feature_mean[None, None, :]
    x_raw_val = val["x"] * feature_scale[None, None, :] + feature_mean[None, None, :]
    last_test = x_raw_test[:, -1, :6]
    last_val = x_raw_val[:, -1, :6]
    last24_test = x_raw_test[:, -24:, :6]
    last24_val = x_raw_val[:, -24:, :6]
    persistence_test = np.repeat(last_test[:, None, :], MULTI_HORIZON_HOURS, axis=1)
    persistence_val = np.repeat(last_val[:, None, :], MULTI_HORIZON_HOURS, axis=1)
    seasonal_test = np.tile(last24_test, (1, MULTI_HORIZON_HOURS // 24, 1))
    seasonal_val = np.tile(last24_val, (1, MULTI_HORIZON_HOURS // 24, 1))

    per_variable = {}
    horizon_frames = []
    for j, name in enumerate(TARGET_COLUMNS):
        yt = y_test[:, :, j]
        yp = test_pred[:, :, j]
        yv = y_val[:, :, j]
        vp = val_pred[:, :, j]
        model_mae, model_rmse = mae_rmse(yt, yp)
        persistence_mae, persistence_rmse = mae_rmse(yt, persistence_test[:, :, j])
        seasonal_mae, seasonal_rmse = mae_rmse(yt, seasonal_test[:, :, j])
        per_variable[name] = {
            "model_mae": model_mae,
            "model_rmse": model_rmse,
            "persistence_mae": persistence_mae,
            "persistence_rmse": persistence_rmse,
            "seasonal_naive_mae": seasonal_mae,
            "seasonal_naive_rmse": seasonal_rmse,
            "improvement_vs_persistence_pct": (persistence_mae - model_mae) / persistence_mae * 100,
            "improvement_vs_seasonal_naive_pct": (seasonal_mae - model_mae) / seasonal_mae * 100,
            "mae_24h": mae_rmse(yt[:, :24], yp[:, :24])[0],
            "mae_7d": mae_rmse(yt[:, :168], yp[:, :168])[0],
            "mae_14d": mae_rmse(yt, yp)[0],
            "validation_mae": mae_rmse(yv, vp)[0],
        }
        for h in range(MULTI_HORIZON_HOURS):
            horizon_frames.append(
                {
                    "variable": name,
                    "horizon_hour": h + 1,
                    "model_mae": float(np.mean(np.abs(yt[:, h] - yp[:, h]))),
                    "persistence_mae": float(np.mean(np.abs(yt[:, h] - persistence_test[:, h, j]))),
                    "seasonal_naive_mae": float(np.mean(np.abs(yt[:, h] - seasonal_test[:, h, j]))),
                }
            )
    horizon_frame = pd.DataFrame(horizon_frames)
    horizon_frame.to_csv(MULTI_ARTIFACT_DIR / "metrics_by_horizon.csv", index=False)

    # 80% prediction intervals: 10th/90th percentiles of validation residuals by horizon.
    residual_val = y_val - val_pred
    q10 = np.quantile(residual_val, 0.10, axis=0).astype(np.float32)
    q90 = np.quantile(residual_val, 0.90, axis=0).astype(np.float32)
    lower = clip_physical(test_pred + q10[None, :, :])
    upper = clip_physical(test_pred + q90[None, :, :])
    coverage_by_variable = {
        name: float(np.mean((y_test[:, :, j] >= lower[:, :, j]) & (y_test[:, :, j] <= upper[:, :, j])))
        for j, name in enumerate(TARGET_COLUMNS)
    }
    coverage = float(np.mean((y_test >= lower) & (y_test <= upper)))

    # Representative test cases.
    temp_index = TARGET_COLUMNS.index("temperature_2m")
    precip_index = TARGET_COLUMNS.index("precipitation")
    temp_error = np.mean(np.abs(y_test[:, :, temp_index] - test_pred[:, :, temp_index]), axis=1)
    mean_temp = np.mean(y_test[:, :, temp_index], axis=1)
    total_precip = np.sum(y_test[:, :, precip_index], axis=1)
    candidate_indices = [
        len(y_test) - 1,
        int(np.argmax(mean_temp)),
        int(np.argmin(mean_temp)),
        int(np.argmax(total_precip)),
        int(np.argmax(temp_error)),
    ]
    candidate_labels = [
        "Latest test case",
        "Hottest 14-day case",
        "Coolest 14-day case",
        "Wettest 14-day case",
        "Largest temperature error",
    ]
    selected_indices, selected_labels = [], []
    for index, label in zip(candidate_indices, candidate_labels):
        if index not in selected_indices:
            selected_indices.append(index)
            selected_labels.append(label + f" — {pd.Timestamp(test['target_start'][index]).date()}")

    np.savez_compressed(
        MULTI_ARTIFACT_DIR / "residual_quantiles.npz",
        q10=q10,
        q90=q90,
        variables=np.array(TARGET_COLUMNS),
    )
    np.savez_compressed(
        MULTI_ARTIFACT_DIR / "test_cases.npz",
        raw_context=x_raw_test[selected_indices].astype(np.float32),
        y_true=y_test[selected_indices].astype(np.float32),
        y_pred=test_pred[selected_indices].astype(np.float32),
        interval_lower=lower[selected_indices].astype(np.float32),
        interval_upper=upper[selected_indices].astype(np.float32),
        persistence=persistence_test[selected_indices].astype(np.float32),
        seasonal_naive=seasonal_test[selected_indices].astype(np.float32),
        target_start=test["target_start"][selected_indices],
        case_indices=np.asarray(selected_indices, dtype=np.int32),
        labels=np.asarray(selected_labels),
    )

    result = {
        "horizon_hours": MULTI_HORIZON_HOURS,
        "horizon_days": MULTI_HORIZON_HOURS // 24,
        "target_variables": TARGET_COLUMNS,
        "test": {
            "samples": int(len(y_test)),
            "start": str(pd.Timestamp(test["target_start"].min())),
            "end": str(pd.Timestamp(test["target_start"].max()) + pd.Timedelta(hours=MULTI_HORIZON_HOURS - 1)),
            "per_variable": per_variable,
        },
        "validation": {
            "samples": int(len(y_val)),
            "per_variable": {
                name: {
                    "model_mae": mae_rmse(y_val[:, :, j], val_pred[:, :, j])[0],
                    "persistence_mae": mae_rmse(y_val[:, :, j], persistence_val[:, :, j])[0],
                    "seasonal_naive_mae": mae_rmse(y_val[:, :, j], seasonal_val[:, :, j])[0],
                }
                for j, name in enumerate(TARGET_COLUMNS)
            },
            "best_epoch": checkpoint["best_epoch"],
        },
        "prediction_interval": {
            "nominal_coverage": 0.80,
            "method": "10th and 90th percentiles of validation residuals by variable and horizon",
            "overall_test_coverage": coverage,
            "coverage_by_variable": coverage_by_variable,
        },
    }
    (MULTI_ARTIFACT_DIR / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["test"]["per_variable"], indent=2))
    print(f"Overall interval coverage: {coverage:.3f}")
    print(f"Test windows: {len(y_test):,}, selected cases: {selected_labels}")


if __name__ == "__main__":
    main()
