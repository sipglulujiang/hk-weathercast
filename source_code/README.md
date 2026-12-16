# HK WeatherCast — source pipeline

This folder contains the complete data-science pipeline for the live 14-day, six-variable version.

## Pipeline

1. `download_data.py` — downloads hourly historical weather for Hong Kong (22.3193°N, 114.1694°E) from the Open-Meteo Historical Weather API.
2. `preprocess_multi.py` — builds 72-hour input → 336-hour target windows for all six variables, with 2021–2024 train, 2025 validation, and 2026 test.
3. `train_multi.py` — trains the `MultiVariableLSTM` from scratch to predict 336 × 6 values per window.
4. `evaluate_multi.py` — evaluates each variable against persistence and seasonal-naive baselines, computes 80% intervals, and creates representative test cases.
5. `make_figures_multi.py` — regenerates the model, results, architecture, system, and app figures used in the report.
6. `make_app_artifacts_multi.py` — copies inference artifacts into `application/artifacts/` and saves a recent live snapshot.

The previous 24-hour, temperature-only pipeline is preserved under `archive/legacy_24h/`.

## Reproduce

From the project root:

```powershell
python source_code/download_data.py
python source_code/preprocess_multi.py
python source_code/train_multi.py
python source_code/evaluate_multi.py
python source_code/make_figures_multi.py
python source_code/make_app_artifacts_multi.py
```

Requirements are listed in `requirements.txt`. The pipeline was run with PyTorch 2.7.1 (CPU), NumPy 2.3, pandas 2.2, scikit-learn 1.9, matplotlib 3.10, and Python 3.13.

## Outputs

- `data/raw/hong_kong_hourly.csv` — raw hourly history
- `data/processed_multi/*.npz` — normalized 14-day train/validation/test windows
- `models/hk_weathercast_multivar_14d.pt` — selected model checkpoint
- `artifacts/multi/metrics.json` — per-variable test metrics
- `artifacts/multi/residual_quantiles.npz` — 80% interval quantiles
- `artifacts/figures_multi/` — report figures
- `application/artifacts/` — scaler, metrics, intervals, model config, live snapshot

The trained checkpoint is intentionally not placed in the final submission ZIP. It must be uploaded to a public location and linked from `application/model_link.txt` and the report.
