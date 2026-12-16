"""Copy 14-day multivariate inference artifacts into the application folder."""

from __future__ import annotations

import json
import shutil
import sys

from config import (
    DROPOUT,
    HIDDEN_SIZE,
    MULTI_HORIZON_HOURS,
    LOOKBACK_HOURS,
    MODEL_FEATURES,
    MULTI_ARTIFACT_DIR,
    MULTI_MODEL_FILENAME,
    MULTI_PROCESSED_DIR,
    NUM_LAYERS,
    PROJECT_ROOT,
    TARGET_COLUMNS,
    ensure_dirs,
)


def main() -> None:
    ensure_dirs()
    target = PROJECT_ROOT / "application" / "artifacts"
    target.mkdir(parents=True, exist_ok=True)
    files = {
        MULTI_ARTIFACT_DIR / "metrics.json": target / "metrics.json",
        MULTI_ARTIFACT_DIR / "residual_quantiles.npz": target / "residual_quantiles.npz",
        MULTI_ARTIFACT_DIR / "test_cases.npz": target / "test_cases.npz",
        MULTI_ARTIFACT_DIR / "metrics_by_horizon.csv": target / "metrics_by_horizon.csv",
        MULTI_PROCESSED_DIR / "scaler.npz": target / "scaler.npz",
    }
    for source, destination in files.items():
        if not source.exists():
            raise FileNotFoundError(f"Run preprocessing, training and evaluation first: missing {source}")
        shutil.copyfile(source, destination)
        print(f"copied {source.name} -> {destination}")

    model_config = {
        "input_dim": len(MODEL_FEATURES),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "horizon": MULTI_HORIZON_HOURS,
        "num_targets": len(TARGET_COLUMNS),
        "dropout": DROPOUT,
        "lookback_hours": LOOKBACK_HOURS,
        "feature_names": MODEL_FEATURES,
        "target_names": TARGET_COLUMNS,
        "model_filename": MULTI_MODEL_FILENAME,
    }
    (target / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    print(f"wrote {target / 'model_config.json'}")

    # Also save a live snapshot so the app remains usable if the live API is
    # temporarily unavailable during the demo.
    sys.path.insert(0, str(PROJECT_ROOT / "application"))
    from live_data import fetch_live, save_snapshot

    data = fetch_live()
    snapshot_path = save_snapshot(data)
    print(f"wrote {snapshot_path}")


if __name__ == "__main__":
    main()
