"""Speed of the models in one figure: RTFx on the Kaggle T4 (left) and 2 s chunk latency on the laptop RTX 3050 (right).

Reads the existing result tables (nothing is measured or typed in by hand):
    output/results/comparison/model_comparison.csv   column rtfx, inference_hardware (full test, Tesla T4)
    output/results/latency/latency_<gpu>.csv         median_ms for device cuda, chunk_sec 2: baseline, Wav2Vec2,
                                                     Whisper (src.latency_benchmark, main study)
    output/results/latency_extension/latency_<gpu>.csv  the same for E1 noise aug and E2 SpecAugment (measured later,
                                                     same laptop and settings; it also re-measures the baseline)

Writes:
    output/plots/comparison/speed_rtfx_latency.png

Usage:
    python -m src.plot_speed [--config PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import GRID, PLOT_STYLE, TEXT, model_color, save_figure  # noqa: E402
from src.plot_all_models import LABELS, OUT_NAME, SOURCES  # noqa: E402
from src.utils import ensure_dir, get_logger, load_config, project_path, results_path  # noqa: E402

log = get_logger("plot_speed")
LATENCY_FILE = "latency_nvidia-geforce-rtx-3050-laptop-gpu.csv"
# (folder, model), in the order of the WER plot
LATENCY_SOURCES = [("output/results/latency", "custom_cnn_bilstm_ctc"),
                   ("output/results/latency_extension", "custom_cnn_bilstm_ctc_aug"),
                   ("output/results/latency_extension", "custom_cnn_bilstm_ctc_specaug"),
                   ("output/results/latency", "wav2vec2"), ("output/results/latency", "whisper")]
LATENCY_MODELS = ["custom_cnn_bilstm_ctc", "wav2vec2", "whisper"]
CHUNK_SEC = 2
OUT_FILE = "speed_rtfx_latency.png"


def load_rtfx(cfg: dict) -> pd.DataFrame:
    """RTFx of the five models, in the order of the WER plot."""
    table = pd.read_csv(results_path(cfg, OUT_NAME) / "model_comparison.csv").set_index("model")
    models = [m for _, m in SOURCES]
    missing = [m for m in models if m not in table.index or pd.isna(table.loc[m, "rtfx"])]
    if missing:
        raise ValueError(f"model_comparison.csv has no rtfx for: {missing}")
    out = table.loc[models, ["rtfx", "inference_hardware"]].reset_index()
    return out


def load_latency(path: Path, models: list[str] = LATENCY_MODELS, chunk_sec: int = CHUNK_SEC) -> pd.DataFrame:
    """Median latency of one chunk of `chunk_sec` seconds on the GPU, one row per model."""
    table = pd.read_csv(path)
    rows = table[(table["device"] == "cuda") & (table["chunk_sec"] == chunk_sec) & (table["status"] == "ok")]
    rows = rows.set_index("model")
    missing = [m for m in models if m not in rows.index]
    if missing:
        raise ValueError(f"{path.name} has no {chunk_sec} s cuda latency for: {missing}")
    return rows.loc[models, ["median_ms", "device_name", "dtype"]].reset_index()


def load_all_latency() -> pd.DataFrame:
    """One row per model of LATENCY_SOURCES; all rows must come from the same GPU."""
    parts = [load_latency(project_path(folder) / LATENCY_FILE, [model]) for folder, model in LATENCY_SOURCES]
    out = pd.concat(parts, ignore_index=True)
    if out["device_name"].nunique() != 1:
        raise ValueError(f"latency rows come from different GPUs: {sorted(out['device_name'].unique())}")
    return out


def bar_panel(ax, labels: list[str], values: list[float], colors: list[str], fmt: str, ylabel: str, title: str):
    x = range(len(values))
    ax.bar(x, values, 0.7, color=colors)
    ax.set_yscale("log")
    for i, v in zip(x, values):
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    color=TEXT, fontsize=9)
    ax.set_xticks(list(x), labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color=GRID, which="major")
    ax.set_axisbelow(True)
    ax.set_ylim(top=max(values) * 3)  # room for the value labels on a log axis


def plot_speed(rtfx: pd.DataFrame, latency: pd.DataFrame):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    t4 = rtfx["inference_hardware"].iloc[0]
    bar_panel(left, [LABELS[m] for m in rtfx["model"]], rtfx["rtfx"].tolist(),
              [model_color(m) for m in rtfx["model"]], "{:,.0f}",
              "RTFx (seconds of audio per second, log scale)",
              f"Throughput on {t4}, full test set (higher is faster)")
    gpu = latency["device_name"].iloc[0].replace("NVIDIA GeForce ", "").replace(" Laptop GPU", " Laptop")
    bar_panel(right, [LABELS[m] for m in latency["model"]], latency["median_ms"].tolist(),
              [model_color(m) for m in latency["model"]], "{:,.0f} ms",
              "Median latency per chunk (ms, log scale)",
              f"Latency of one {CHUNK_SEC} s chunk on {gpu} (lower is faster)")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rtfx = load_rtfx(cfg)
    latency = load_all_latency()
    out = ensure_dir(project_path(cfg["paths"]["plots_dir"]) / OUT_NAME) / OUT_FILE
    with plt.rc_context(PLOT_STYLE):
        save_figure(plot_speed(rtfx, latency), out)
    log.info("Wrote %s", out)
    print(rtfx.round(2).to_string(index=False))
    print(latency.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
