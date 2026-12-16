# HK WeatherCast — live 14-day, six-variable app

The current app is a live weather-forecast interface for Hong Kong. It fetches the latest 72 hours of weather data and the current conditions from Open-Meteo, then uses the submitted LSTM to predict the next 336 hours (14 days) for:

- temperature
- relative humidity
- sea-level pressure
- wind speed
- precipitation
- cloud cover

## User features

- Live current conditions from Open-Meteo.
- Forecast length options: 1, 3, 7, or 14 days.
- Variable selector for all six predicted variables.
- A Future time picker that shows all six predicted values and 80% intervals for a chosen date and hour.
- 80% prediction intervals.
- "All variables" tab with six forecast charts.
- Daily summary and hourly detail tables.
- CSV export.
- Accuracy & data tab with 2026 test metrics and limitations.
- Refresh button; a saved recent window is used only if the API is unavailable.
- Controls live in a left-hand panel inside the page; there is no collapsible sidebar.

## Run locally

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run application\app.py
```

or double-click `start_app.bat` in the project root.

The local model checkpoint is expected at `models/hk_weathercast_multivar_14d.pt`, at `application/weights/hk_weathercast_multivar_14d.pt`, or at the path in `WEATHERCAST_MODEL_PATH`.

## Model download for deployment

The submission ZIP must not contain the trained model. The checkpoint is hosted publicly:

```text
https://huggingface.co/SIPGLU/hk-weathercast-model/resolve/main/hk_weathercast_multivar_14d.pt
```

`application/model_link.txt` already contains this direct URL. The app downloads the checkpoint automatically when no local file is available. The model link must remain public.

## Files

- `app.py` — Streamlit dashboard and live inference
- `model_multi.py` — 14-day, six-variable LSTM definition
- `app_config.py` — variables, units, bounds, and paths
- `live_data.py` — Open-Meteo live fetch and offline-snapshot loader
- `artifacts/` — scaler, metrics, interval quantiles, model config, recent snapshot
- `model_link.txt` — public model URL
- `deployment_link.txt` — public Streamlit URL
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — theme

## Deployment

The app is small enough to run on CPU. It is deployed at **https://hk-weathercast.streamlit.app/**. The same URL is stored in `deployment_link.txt`. The deployed environment needs outbound network access for live Open-Meteo data. If the live request fails, the app falls back to the bundled snapshot and labels it as an offline snapshot.
