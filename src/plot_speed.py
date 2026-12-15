"""Speed of the models: RTFx on the full test set as a bar chart on a linear axis.

Reads the existing result tables (nothing is measured or typed in by hand), columns model, rtfx, gpu:
    output/results/test/rtfx.csv           baseline CNN-BiLSTM-CTC, Wav2Vec2, Whisper
    output/results/test_aug/rtfx.csv       CNN-BiLSTM-CTC + noise aug (E1)
    output/results/test_specaug/rtfx.csv   CNN-BiLSTM-CTC + SpecAugment (E2)
    output/results/test_whisper_small/rtfx.csv   Whisper-small (the app's Whisper)
All six must come from the same GPU (Tesla T4 on Kaggle).

and the median latency of one 2 s chunk on the laptop GPU (device cuda, status ok, column median_ms):
    output/results/latency/latency_<gpu>.csv            baseline, Wav2Vec2, Whisper (src.latency_benchmark)
    output/results/latency_extension/latency_<gpu>.csv  E1 noise aug and E2 SpecAugment (measured later, same
                                                        laptop and settings)
    output/results/latency_whisper_small/latency_<gpu>.csv  Whisper-small (measured later, same laptop and
                                                        settings)

Writes (both on a linear axis):
    output/plots/comparison/rtfx_linear.png
    output/plots/comparison/latency_linear.png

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
OUT_FILE = "rtfx_linear.png"
LATENCY_OUT_FILE = "latency_linear.png"
LATENCY_FILE = "latency_nvidia-geforce-rtx-3050-laptop-gpu.csv"
# (folder, model), in the order of the WER plot
LATENCY_SOURCES = [("output/results/latency", "custom_cnn_bilstm_ctc"),
                   ("output/results/latency_extension", "custom_cnn_bilstm_ctc_aug"),
                   ("output/results/latency_extension", "custom_cnn_bilstm_ctc_specaug"),
                   ("output/results/latency", "wav2vec2"), ("output/results/latency", "whisper"),
                   ("output/results/latency_whisper_small", "whisper_small")]
CHUNK_SEC = 2


def load_test_rtfx(path: Path) -> pd.DataFrame:
    """RTFx rows of the final test run (output/results/test/rtfx.csv), in the file's order, values unchanged."""
    table = pd.read_csv(path)
    missing = [c for c in ("model", "rtfx", "gpu") if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name} has no column(s): {missing}")
    if table["rtfx"].isna().any():
        raise ValueError(f"{path.name} has empty rtfx for: {table.loc[table['rtfx'].isna(), 'model'].tolist()}")
    return table[["model", "rtfx", "gpu"]].reset_index(drop=True)


def load_all_rtfx(cfg: dict, sources: list[tuple[str, str]] = SOURCES) -> pd.DataFrame:
    """One row per (tag, model) of `sources`, in that order (the order of the WER plot); one GPU only."""
    rows = []
    for tag, model in sources:
        path = results_path(cfg, tag) / "rtfx.csv"
        table = load_test_rtfx(path)
        match = table[table["model"] == model]
        if match.empty:
            raise ValueError(f"{path} has no rtfx row for: {model}")
        rows.append(match.iloc[[0]])
    out = pd.concat(rows, ignore_index=True)
    if out["gpu"].nunique() != 1:
        raise ValueError(f"rtfx rows come from different GPUs: {sorted(out['gpu'].unique())}")
    return out


def load_latency(path: Path, models: list[str], chunk_sec: int = CHUNK_SEC) -> pd.DataFrame:
    """Median latency of one chunk of `chunk_sec` seconds on the GPU, one row per model."""
    table = pd.read_csv(path)
    rows = table[(table["device"] == "cuda") & (table["chunk_sec"] == chunk_sec) & (table["status"] == "ok")]
    rows = rows.set_index("model")
    missing = [m for m in models if m not in rows.index]
    if missing:
        raise ValueError(f"{path.name} has no {chunk_sec} s cuda latency for: {missing}")
    return rows.loc[models, ["median_ms", "device_name"]].reset_index()


def load_all_latency(sources: list[tuple[str, str]] = LATENCY_SOURCES) -> pd.DataFrame:
    """One row per (folder, model) of `sources`, in that order; all rows must come from the same GPU."""
    parts = [load_latency(project_path(folder) / LATENCY_FILE, [model]) for folder, model in sources]
    out = pd.concat(parts, ignore_index=True)
    if out["device_name"].nunique() != 1:
        raise ValueError(f"latency rows come from different GPUs: {sorted(out['device_name'].unique())}")
    return out


ZOOM_RATIO = 5  # the zoom panel drops the values that are more than 5x the next smaller value


def zoom_models(models: list[str], values: list[float], ratio: float = ZOOM_RATIO) -> list[str]:
    """Models on the small side of the biggest jump between sorted values (empty if no jump exceeds `ratio`)."""
    ordered = sorted(values)
    jumps = [(b / a, a) for a, b in zip(ordered, ordered[1:]) if a > 0]
    if not jumps or max(jumps)[0] <= ratio:
        return []
    limit = max(jumps)[1]
    return [m for m, v in zip(models, values) if v <= limit]


def bar_panel(ax, models: list[str], values: list[float], fmt: str, ylabel: str, title: str):
    """Bars on a linear axis (bar height is proportional to the value), value written above each bar."""
    x = range(len(values))
    ax.bar(x, values, 0.7, color=[model_color(m) for m in models])
    for i, v in zip(x, values):
        ax.annotate(fmt.format(v), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    color=TEXT, fontsize=9)
    ax.set_xticks(list(x), [LABELS[m] for m in models], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(values) * 1.12)  # room for the value labels above the tallest bar


def linear_bars(models: list[str], values: list[float], fmt: str, ylabel: str, title: str):
    """Left: all models on one linear axis. Right: the same values without the far larger ones, so the small
    bars are readable. Both panels are linear and start at 0; nothing is cut."""
    zoom = zoom_models(models, values)
    if not zoom:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        bar_panel(ax, models, values, fmt, ylabel, title)
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [len(models),
                                                                                          max(len(zoom), 2.5)]})
        bar_panel(left, models, values, fmt, ylabel, "All models")
        bar_panel(right, zoom, [v for m, v in zip(models, values) if m in zoom], fmt, ylabel, "")
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_rtfx_linear(rtfx: pd.DataFrame):
    return linear_bars(rtfx["model"].tolist(), rtfx["rtfx"].tolist(), "{:,.1f}",
                       "RTFx (seconds of audio per second)",
                       f"Throughput on {rtfx['gpu'].iloc[0]}, full test set (higher is faster)")


def plot_latency_linear(latency: pd.DataFrame):
    gpu = latency["device_name"].iloc[0].replace("NVIDIA GeForce ", "").replace(" Laptop GPU", " Laptop")
    return linear_bars(latency["model"].tolist(), latency["median_ms"].tolist(), "{:,.1f} ms",
                       "Median latency per chunk (ms)",
                       f"Latency of one {CHUNK_SEC} s chunk on {gpu} (lower is faster)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rtfx = load_all_rtfx(cfg)
    latency = load_all_latency()
    out_dir = ensure_dir(project_path(cfg["paths"]["plots_dir"]) / OUT_NAME)
    with plt.rc_context(PLOT_STYLE):
        save_figure(plot_rtfx_linear(rtfx), out_dir / OUT_FILE)
        save_figure(plot_latency_linear(latency), out_dir / LATENCY_OUT_FILE)
    log.info("Wrote %s and %s", out_dir / OUT_FILE, out_dir / LATENCY_OUT_FILE)
    print(rtfx.to_string(index=False))
    print(latency.to_string(index=False))


if __name__ == "__main__":
    main()
