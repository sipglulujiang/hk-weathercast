# HK WeatherCast

A live 14-day, six-variable Hong Kong weather forecaster built with Streamlit and a compact PyTorch LSTM.

- Input: latest 72 hours from Open-Meteo plus current conditions.
- Output: temperature, relative humidity, sea-level pressure, wind speed, precipitation, and cloud cover for up to 336 hours.
- Model checkpoint: https://huggingface.co/SIPGLU/hk-weathercast-model/resolve/main/hk_weathercast_multivar_14d.pt
- The model file is not stored in this repository.
- The app has a left-hand control panel, forecast-length and variable selectors, 80% bands, an all-variable view, accuracy information, and a future-time picker.

Run locally with `streamlit run app.py`.
