# HK WeatherCast

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hk-weathercast.streamlit.app/)

A live 14-day, six-variable Hong Kong weather forecaster built with Streamlit and a compact PyTorch LSTM.

- **Live app:** https://hk-weathercast.streamlit.app/
- **Model checkpoint:** https://huggingface.co/SIPGLU/hk-weathercast-model/resolve/main/hk_weathercast_multivar_14d.pt
- Input: latest 72 hours from Open-Meteo plus current conditions.
- Output: temperature, relative humidity, sea-level pressure, wind speed, precipitation, and cloud cover for up to 336 hours.
- The model file is not stored in this repository; the app downloads it from the public link above.
- The app has a left-hand control panel, forecast-length and variable selectors, 80% bands, an all-variable view, accuracy information, and a future-time picker.

Run locally with `streamlit run app.py`.
## Training pipeline

The `source_code/` folder contains the reproducible data-science pipeline: download, preprocessing, the LSTM definition, training, evaluation, figure generation, and app-artifact preparation. See `source_code/README.md` for the commands. The trained checkpoint is not stored in this repository; the app downloads it from the public Hugging Face link.

## Repository layout note

The repository root is the Streamlit Community Cloud deployment directory, so the application entrypoint and its inference files are at the root. The official course submission ZIP uses the required top-level `source_code/` and `application/` structure; this root directory corresponds to the `application/` folder in that archive.
