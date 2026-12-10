"""Per-epoch training tables of every trained CNN-BiLSTM-CTC model, for the DL report.

Reads every output/training/<model>/history.csv (baseline, noise augmentation, SpecAugment, ... as
they appear; nothing is hard-coded) and writes:
    output/training/per_epoch_full.csv     one row per epoch per model
    output/training/per_epoch_summary.csv  epochs 1, 5, 10, ..., the last and the best epoch, with is_best

WER and CER are in %, rounded to 2 decimals; losses are rounded to 4. A cell is empty when that run did
not record the value (the baseline run has no val_loss and no train-eval columns). The best epoch is the
one with the lowest val_cer, the checkpoint selection metric.

Usage:
    python -m src.epoch_tables
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import get_logger, project_path

log = get_logger("epoch_tables")
TRAINING_DIR = "output/training"
COLUMNS = ["model", "epoch", "train_loss", "val_loss", "train_eval_wer_pct", "train_eval_cer_pct",
           "val_wer_pct", "val_cer_pct", "epoch_sec"]
RATES = {"train_eval_wer": "train_eval_wer_pct", "train_eval_cer": "train_eval_cer_pct",
         "val_wer": "val_wer_pct", "val_cer": "val_cer_pct"}  # fractions in history.csv -> % here


def model_table(model: str, history: pd.DataFrame) -> pd.DataFrame:
    """One model's history in the report layout, plus is_best (found on the unrounded val_cer)."""
    table = pd.DataFrame({"model": model, "epoch": history["epoch"].astype(int)})
    for col in ("train_loss", "val_loss"):
        table[col] = history[col].round(4) if col in history else None
    for src, dst in RATES.items():
        table[dst] = (history[src] * 100).round(2) if src in history else None
    table["epoch_sec"] = history["epoch_sec"]
    table["is_best"] = history.index == history["val_cer"].idxmin()
    return table[COLUMNS + ["is_best"]]


def full_table(training_dir: Path) -> pd.DataFrame:
    """Every history.csv under training_dir, one folder per model, in folder-name order (with is_best)."""
    frames = [model_table(path.parent.name, pd.read_csv(path))
              for path in sorted(Path(training_dir).glob("*/history.csv"))]
    if not frames:
        raise FileNotFoundError(f"No */history.csv in {training_dir}")
    return pd.concat(frames, ignore_index=True)


def summary_table(full: pd.DataFrame, step: int = 5) -> pd.DataFrame:
    """Epochs 1, step, 2*step, ..., the last epoch and the best (lowest val CER) epoch of each model."""
    last = full.groupby("model")["epoch"].transform("max")
    keep = (full["epoch"] == 1) | (full["epoch"] % step == 0) | (full["epoch"] == last) | full["is_best"]
    return full[keep].reset_index(drop=True)


def main() -> None:
    training_dir = project_path(TRAINING_DIR)
    full = full_table(training_dir)
    summary = summary_table(full)
    full.drop(columns="is_best").to_csv(training_dir / "per_epoch_full.csv", index=False)
    summary.to_csv(training_dir / "per_epoch_summary.csv", index=False)
    log.info("Per-epoch tables (%s) in %s:\n%s", ", ".join(full["model"].unique()), training_dir,
             summary.to_string(index=False))


if __name__ == "__main__":
    main()
