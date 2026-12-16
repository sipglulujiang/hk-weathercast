"""Generate report figures for the live 14-day, six-variable model."""

from __future__ import annotations

import json
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import (
    ARTIFACT_DIR,
    FEATURE_COLUMNS,
    FIGURE_DIR,
    MODEL_DIR,
    MULTI_ARTIFACT_DIR,
    MULTI_FIGURE_DIR,
    PROJECT_ROOT,
    ensure_dirs,
)

INK = "#12313d"
MUTED = "#647d86"
CYAN = "#0b8794"
ORANGE = "#e9875c"
SLATE = "#8ba5ae"
GRID = "#c6dce1"
COLORS = ["#e76f51", "#2a9d8f", "#6a4c93", "#26777a", "#3a86ff", "#7c8b91"]
LABELS = ["Temperature", "Humidity", "Pressure", "Wind", "Precipitation", "Cloud"]
UNITS = ["°C", "%", "hPa", "km/h", "mm", "%"]


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, alpha=0.55, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#adc3ca")
    ax.tick_params(colors=INK)


def save(fig: plt.Figure, name: str) -> None:
    path = MULTI_FIGURE_DIR / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def copy_data_figures() -> None:
    for name in ("fig_data_overview.png", "fig_feature_correlation.png"):
        shutil.copyfile(FIGURE_DIR / name, MULTI_FIGURE_DIR / name)
        print(f"copied {name}")


def model_architecture() -> None:
    fig, ax = plt.subplots(figsize=(15.0, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    ax.text(2, 56, "MultiVariableLSTM: 72-hour input → 14-day, six-variable direct forecast", fontsize=16, fontweight="bold", color=INK)
    boxes = [
        ("Input window\n(B, 72, 10)\n6 weather + 4 time features"),
        ("LSTM layer 1\n64 hidden units\nreturn sequences"),
        ("LSTM layer 2\n64 hidden units\ndropout = 0.2"),
        ("Final hidden state\n(B, 64)\nlast time step"),
        ("LayerNorm\nLinear 64 → ReLU\nDropout 0.1"),
        ("Linear 64 → 2,016\nreshape (B, 336, 6)\nTemperature … Cloud"),
    ]
    widths = [14.2, 14.0, 14.0, 14.0, 14.2, 14.0]
    x = 2.5
    y, h = 23.0, 20.0
    for i, (label, width) in enumerate(zip(boxes, widths)):
        fill = "#f8fcfc" if i not in (1, 2) else "#e7f5f5"
        edge = CYAN if i != 5 else ORANGE
        patch = FancyBboxPatch((x, y), width, h, boxstyle="round,pad=0.25,rounding_size=1.2", linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=2)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + h / 2, label, ha="center", va="center", fontsize=9.2, color=INK, zorder=3, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + width + 0.35, y + h / 2), (x + width + 1.65, y + h / 2), arrowstyle="-|>", mutation_scale=14, color="#4f6b75", lw=1.6))
        x += width + 2.0
    ax.text(2, 15, "One forward pass produces all 336 hourly forecasts for all six variables (2,016 values).", color=MUTED, fontsize=10)
    ax.text(2, 10, "Training target: standardized values for temperature, humidity, pressure, wind, precipitation, and cloud.", color=MUTED, fontsize=10)
    ax.text(2, 5, "Inputs are standardized with statistics fitted on the training split only.", color=MUTED, fontsize=10)
    fig.tight_layout()
    save(fig, "fig_model_architecture_multi.png")


def training_curves() -> None:
    data = json.loads((MODEL_DIR / "training_history_multi.json").read_text(encoding="utf-8"))
    frame = pd.DataFrame(data["history"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ax = axes[0]
    ax.plot(frame["epoch"], frame["train_mse"], color=INK, lw=1.8, marker="o", ms=3, label="Training MSE")
    ax.plot(frame["epoch"], frame["val_mse"], color=CYAN, lw=1.8, marker="o", ms=3, label="Validation MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Standardized MSE")
    ax.set_title("Optimization curves", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    style_axis(ax)

    ax = axes[1]
    ax.plot(frame["epoch"], frame["val_mae_normalized"], color=ORANGE, lw=2.0, marker="o", ms=4, label="Validation MAE")
    best = frame.loc[frame["val_mae_normalized"].idxmin()]
    ax.scatter([best["epoch"]], [best["val_mae_normalized"]], color=INK, s=55, zorder=5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (standardized units)")
    ax.set_title("Validation error", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save(fig, "fig_training_curves_multi.png")


def skill_by_horizon() -> None:
    frame = pd.read_csv(MULTI_ARTIFACT_DIR / "metrics_by_horizon.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 6.5))
    for ax, variable, label, color, unit in zip(axes.flat, FEATURE_COLUMNS, LABELS, COLORS, UNITS):
        part = frame[frame["variable"] == variable]
        days = part["horizon_hour"] / 24.0
        ax.plot(days, part["model_mae"], color=color, lw=1.8, label="LSTM")
        ax.plot(days, part["seasonal_naive_mae"], color=ORANGE, lw=1.3, label="Seasonal naive")
        ax.plot(days, part["persistence_mae"], color=SLATE, lw=1.2, ls="--", label="Persistence")
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel(unit, fontsize=8.5)
        ax.set_xlabel("Horizon (days)", fontsize=8.5)
        ax.set_xticks([1, 4, 7, 10, 14])
        ax.tick_params(labelsize=8)
        style_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_multivar_by_horizon.png")


def forecast_example() -> None:
    cases = np.load(MULTI_ARTIFACT_DIR / "test_cases.npz", allow_pickle=True)
    labels = [str(label) for label in cases["labels"]]
    index = 0  # Latest test case
    target_start = pd.Timestamp(cases["target_start"][index])
    times = pd.date_range(start=target_start, periods=336, freq="h")
    input_times = pd.date_range(end=target_start - pd.Timedelta(hours=1), periods=72, freq="h")
    context = cases["raw_context"][index]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.0))
    for ax, variable_index, title, unit, color in [
        (axes[0], FEATURE_COLUMNS.index("temperature_2m"), "Temperature", "°C", CYAN),
        (axes[1], FEATURE_COLUMNS.index("precipitation"), "Precipitation", "mm", COLORS[4]),
    ]:
        ax.plot(input_times, context[:, variable_index], color="#173f4d", lw=1.6, label="Previous 72 hours")
        ax.plot(times, cases["y_pred"][index, :, variable_index], color=color, lw=1.8, label="Forecast")
        ax.fill_between(times, cases["interval_lower"][index, :, variable_index], cases["interval_upper"][index, :, variable_index], color="#8ad4d8", alpha=0.32, linewidth=0, label="80% prediction interval")
        ax.plot(times, cases["y_true"][index, :, variable_index], color=ORANGE, lw=1.5, label="Held-out actual")
        ax.axvline(target_start, color="#6f8791", lw=1.0, ls="--")
        ax.set_title(f"{title} — 14-day forecast starting {target_start:%Y-%m-%d %H:00} HKT", loc="left", fontweight="bold", fontsize=11)
        ax.set_ylabel(f"{title} ({unit})")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.margins(x=0.01)
        style_axis(ax)
        ax.legend(loc="upper left", frameon=False, ncol=4, fontsize=8.5)
    axes[1].set_xlabel("Hong Kong local time (UTC+8)")
    fig.tight_layout()
    save(fig, "fig_multivar_forecast_example.png")


def box(ax, x, y, w, h, text, fill="#eef8f9", edge=CYAN, fontsize=9.5):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=2)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=INK, zorder=3, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#4f6b75", lw=1.5, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=color, lw=lw, zorder=1, shrinkA=2, shrinkB=2))


def system_architecture() -> None:
    fig, ax = plt.subplots(figsize=(16.0, 9.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.5, 55), 97, 42, boxstyle="round,pad=0.5,rounding_size=1.5", facecolor="#f2fafb", edgecolor="#c5e0e3", lw=1.2, linestyle="--", zorder=0))
    ax.add_patch(FancyBboxPatch((1.5, 5), 97, 43, boxstyle="round,pad=0.5,rounding_size=1.5", facecolor="#fffaf6", edgecolor="#f2d4c4", lw=1.2, linestyle="--", zorder=0))
    ax.text(4, 94, "Offline training pipeline", fontsize=15, fontweight="bold", color=INK)
    ax.text(4, 89.5, "Open-Meteo Archive API · 2021–2024 train / 2025 validation / 2026 test", fontsize=10, color=MUTED)
    ax.text(4, 46, "Online live forecasting", fontsize=15, fontweight="bold", color=INK)
    ax.text(4, 41.5, "The app fetches recent/current conditions, runs the LSTM, and renders a 1/3/7/14-day outlook", fontsize=10, color=MUTED)

    offline = [
        "Open-Meteo\nArchive API\n52,176 hours",
        "Download + QA\nhourly continuity\nno missing values",
        "Feature engineering\n10 inputs\n72h lookback",
        "Train/test windows\n72h → 336h\n6 targets",
        "Train 2-layer LSTM\nMSE · AdamW\nearly stopping",
        "Artifacts\ncheckpoint · scaler\ninterval quantiles",
    ]
    widths = [13.2, 13.2, 13.7, 13.7, 13.7, 13.2]
    x = 3.5
    y, h = 64.0, 17.0
    for i, (label, width) in enumerate(zip(offline, widths)):
        box(ax, x, y, width, h, label, fill="#ffffff" if i != 5 else "#e6f5f4", edge=CYAN, fontsize=8.9)
        if i < len(offline) - 1:
            arrow(ax, x + width + 0.35, y + h / 2, x + width + 1.95, y + h / 2)
        x += width + 2.3

    online = [
        "Open-Meteo\nForecast API\nlast 72h + current",
        "Live feature build\ncyclical time features\nsame scaler",
        "MultiVariableLSTM\n2 layers · 64 hidden\nin-process CPU",
        "Forecast\n336h × 6 variables\n80% intervals",
        "Streamlit app\ncurrent cards · charts\nvariable/horizon options",
    ]
    widths = [13.5, 15.5, 16.0, 14.5, 16.0]
    x = 4.0
    y, h = 14.0, 17.0
    for i, (label, width) in enumerate(zip(online, widths)):
        box(ax, x, y, width, h, label, fill="#ffffff" if i != 4 else "#fff0e7", edge=ORANGE if i == 4 else CYAN, fontsize=9)
        if i < len(online) - 1:
            arrow(ax, x + width + 0.35, y + h / 2, x + width + 2.65, y + h / 2, lw=1.7)
        x += width + 3.0

    # Artifact hand-off.
    arrow(ax, 84.5, 64.0, 49.5, 31.5, color=CYAN, lw=1.8)
    ax.text(71.0, 49.5, "public model link\n+ scaler / intervals", fontsize=8.6, color="#0a6370", ha="center")

    # Snapshot fallback.
    box(ax, 73.0, 5.5, 20.0, 8.5, "Offline snapshot\ncached recent window\nfallback only", fill="#f7fbfb", edge="#9bbbc2", fontsize=8.2)
    arrow(ax, 73.0, 10.0, 22.0, 14.0, color="#9bbbc2", lw=1.0, style="-")

    ax.text(4, 1.8, "Model weights are not included in the source ZIP. The app downloads the checkpoint from the public link in application/model_link.txt when no local file is present.", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_system_architecture_multi.png")


def copy_ui_screenshots() -> None:
    for source_name, target_name in [
        ("ui_v4_forecast.png", "fig_ui_forecast_multi.png"),
        ("ui_v4_all.png", "fig_ui_all_multi.png"),
        ("ui_v4_accuracy.png", "fig_ui_accuracy_multi.png"),
    ]:
        source = PROJECT_ROOT / "artifacts" / source_name
        if source.exists():
            shutil.copyfile(source, MULTI_FIGURE_DIR / target_name)
            print(f"copied {source_name}")


def main() -> None:
    ensure_dirs()
    copy_data_figures()
    model_architecture()
    training_curves()
    skill_by_horizon()
    forecast_example()
    system_architecture()
    copy_ui_screenshots()


if __name__ == "__main__":
    main()
