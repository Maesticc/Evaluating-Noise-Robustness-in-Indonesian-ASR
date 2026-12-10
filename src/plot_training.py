"""Plot the training curves of the custom model from its history.csv.

loss.png:    train CTC loss (log scale), plus val_loss and train_eval_loss when the history has them.
metrics.png: val WER and CER in %, plus train_eval WER/CER when present.
Both mark the best epoch (lowest val CER, the checkpoint selection metric). The titles name the model; the label
comes from the history folder name (see RUN_LABELS) unless --label is given.

Usage:
    python -m src.plot_training [--history CSV] [--out DIR] [--label TEXT]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluate import MODEL_COLORS, PLOT_STYLE, TEXT_SOFT, save_figure
from src.utils import ensure_dir, get_logger, project_path

log = get_logger("plot_training")
DEFAULT_HISTORY = "output/training/custom_cnn_bilstm_ctc/history.csv"
DEFAULT_OUT = "output/plots/training/custom_cnn_bilstm_ctc"
TRAIN_COLOR = MODEL_COLORS["custom_cnn_bilstm_ctc"]  # train curves: the model's colour
VAL_COLOR = MODEL_COLORS["wav2vec2"]                 # held-out curves: contrasting colour
TRAIN_EVAL_COLOR = MODEL_COLORS["whisper"]
RUN_LABELS = {"custom_cnn_bilstm_ctc": "CNN-BiLSTM-CTC (baseline)",
              "custom_cnn_bilstm_ctc_aug": "CNN-BiLSTM-CTC + noise aug (E1)",
              "custom_cnn_bilstm_ctc_specaug": "CNN-BiLSTM-CTC + SpecAugment (E2)"}


def run_label(history_path) -> str:
    """Plot label of a training run, from the name of the folder that holds its history.csv."""
    folder = Path(history_path).parent.name
    return RUN_LABELS.get(folder, folder)


def best_epoch(history: pd.DataFrame) -> int:
    """Epoch with the lowest val CER (first one on ties), as used for checkpoint selection."""
    return int(history.loc[history["val_cer"].idxmin(), "epoch"])


def _mark_best(ax, epoch: int) -> None:
    ax.axvline(epoch, color=TEXT_SOFT, linestyle="--", linewidth=1)
    ax.annotate(f"best epoch {epoch}", xy=(epoch, 1), xycoords=("data", "axes fraction"), xytext=(-4, -4),
                textcoords="offset points", ha="right", va="top", color=TEXT_SOFT, fontsize=9)


def plot_loss(history: pd.DataFrame, best: int, label: str = "CNN-BiLSTM-CTC"):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], color=TRAIN_COLOR, label="Train loss (training batches)")
    if "train_eval_loss" in history:
        ax.plot(history["epoch"], history["train_eval_loss"], color=TRAIN_EVAL_COLOR, linestyle=":",
                label="Train-eval loss (eval mode)")
    if "val_loss" in history:
        ax.plot(history["epoch"], history["val_loss"], color=VAL_COLOR, label="Val loss")
    ax.set_yscale("log")
    ax.set(xlabel="Epoch", ylabel="CTC loss (log scale)", title=f"{label} training loss")
    _mark_best(ax, best)
    ax.legend()
    return fig


def plot_metrics(history: pd.DataFrame, best: int, label: str = "CNN-BiLSTM-CTC"):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["val_wer"] * 100, color=VAL_COLOR, label="Val WER")
    ax.plot(history["epoch"], history["val_cer"] * 100, color=VAL_COLOR, linestyle="--", label="Val CER")
    if "train_eval_wer" in history:
        ax.plot(history["epoch"], history["train_eval_wer"] * 100, color=TRAIN_EVAL_COLOR, label="Train-eval WER")
    if "train_eval_cer" in history:
        ax.plot(history["epoch"], history["train_eval_cer"] * 100, color=TRAIN_EVAL_COLOR, linestyle="--",
                label="Train-eval CER")
    ax.set_yscale("log")
    ax.set(xlabel="Epoch", ylabel="Error rate (%, log scale)", title=f"{label} validation WER and CER")
    _mark_best(ax, best)
    ax.legend()
    return fig


def plot_training(history_path, out_dir, label: str | None = None) -> int:
    """Write loss.png and metrics.png; returns the best epoch."""
    history = pd.read_csv(history_path)
    label = label or run_label(history_path)
    best = best_epoch(history)
    out = ensure_dir(project_path(out_dir))
    with plt.rc_context(PLOT_STYLE):
        save_figure(plot_loss(history, best, label), out / "loss.png")
        save_figure(plot_metrics(history, best, label), out / "metrics.png")
    log.info("Best epoch %d (val WER %.2f %%, CER %.2f %%); plots in %s", best,
             *(history.loc[history["epoch"] == best, ["val_wer", "val_cer"]].iloc[0] * 100), out)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", default=DEFAULT_HISTORY)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--label", default=None, help="model name in the titles (default: from the history folder)")
    args = parser.parse_args()
    plot_training(project_path(args.history), args.out, args.label)


if __name__ == "__main__":
    main()
