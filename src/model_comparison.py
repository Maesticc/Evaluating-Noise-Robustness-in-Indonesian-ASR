"""One table comparing the models: size, training cost, accuracy and inference speed.

Every input is read only: the custom checkpoints, the local Hugging Face cache at the pinned revisions
(never downloads), and the final tables in output/results/test/. An extension model (e.g. the
noise-augmented CNN-BiLSTM-CTC) gets a row when its results exist in output/results/<its tag>/;
its training time, epochs and best epoch come from output/training/<model>/history.csv.

Usage:
    python -m src.model_comparison [--out DIR]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from src.custom_cnn_bilstm_ctc import load_checkpoint
from src.model_loader import MODEL_NAMES
from src.utils import ensure_dir, get_logger, load_config, project_path, results_path

log = get_logger("model_comparison")
DEFAULT_OUT = "output/results/comparison"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".h5", ".msgpack")
# Training record of the baseline run (output/training/custom_cnn_bilstm_ctc/): Kaggle, 48 epochs.
CUSTOM_TRAINING = {"training_time_h": 7.1, "training_hardware": "Tesla T4 (Kaggle)",
                   "training_note": "trained from scratch in this study (48 epochs, best epoch 43)"}
PRETRAINED_TRAINING = {"training_time_h": None, "training_hardware": None,
                       "training_note": "pretrained, not trained in this study"}
MODEL_CLASSES = {"wav2vec2": "Wav2Vec2ForCTC", "whisper": "WhisperForConditionalGeneration",
                 "whisper_small": "WhisperForConditionalGeneration"}
# extension models: results tag and what differs from the baseline training
EXTENSION_MODELS = {"custom_cnn_bilstm_ctc_aug": ("test_aug", "with noise augmentation"),
                    "custom_cnn_bilstm_ctc_specaug": ("test_specaug", "with SpecAugment")}
TRAINING_DIR = "output/training"


def hf_snapshot(repo_id: str, revision: str) -> Path | None:
    """Local snapshot folder of a pinned Hugging Face revision, or None when it is not cached."""
    from huggingface_hub import constants

    folder = Path(constants.HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    return folder if folder.is_dir() else None


def weights_size_mb(folder: Path) -> float | None:
    """Summed size (MB = 10^6 bytes) of the weight files in a snapshot folder."""
    files = [p for p in folder.iterdir() if p.suffix in WEIGHT_SUFFIXES]
    return sum(os.path.getsize(p) for p in files) / 1e6 if files else None


def count_pretrained_params(repo_id: str, revision: str, class_name: str) -> int:
    """Parameter count from the cached config, built on the meta device (no weights loaded, no download)."""
    import transformers

    config = transformers.AutoConfig.from_pretrained(repo_id, revision=revision, local_files_only=True)
    with torch.device("meta"):
        model = getattr(transformers, class_name)(config)
    return sum(p.numel() for p in model.parameters())  # shared (tied) parameters counted once


def size_and_params(cfg: dict, name: str) -> dict:
    mcfg = cfg["models"][name]
    if name.startswith("custom_cnn_bilstm_ctc"):
        ckpt = project_path(mcfg["checkpoint"])
        model = load_checkpoint(ckpt, "cpu")
        return {"n_params": sum(p.numel() for p in model.parameters()),
                "checkpoint_size_mb": os.path.getsize(ckpt) / 1e6, "size_note": "best.pt"}
    repo, rev = mcfg["checkpoint"], mcfg["revision"]
    folder = hf_snapshot(repo, rev)
    if folder is None:
        return {"n_params": None, "checkpoint_size_mb": None,
                "size_note": f"{repo}@{rev[:7]} not in the local Hugging Face cache"}
    try:
        n_params = count_pretrained_params(repo, rev, MODEL_CLASSES[name])
    except OSError as err:  # config missing locally
        log.warning("Cannot count parameters of %s: %s", repo, err)
        n_params = None
    files = sorted(p.name for p in folder.iterdir() if p.suffix in WEIGHT_SUFFIXES)
    return {"n_params": n_params, "checkpoint_size_mb": weights_size_mb(folder),
            "size_note": f"{'+'.join(files)} at revision {rev[:7]}"}


def training_from_history(history: pd.DataFrame, note: str) -> dict:
    """Training time (sum of epoch_sec), epochs run and best epoch (lowest val_cer) of a training record."""
    best = int(history.loc[history["val_cer"].idxmin(), "epoch"])
    return {"training_time_h": round(history["epoch_sec"].sum() / 3600, 1), "training_hardware": "Tesla T4 (Kaggle)",
            "training_note": f"trained from scratch in this study {note} ({len(history)} epochs, best epoch {best})"}


def results_row(name: str, res_dir: Path) -> dict:
    """WER/CER clean and 0 dB, RTFx, inference time and memory of `name` from a results folder."""
    summary = pd.read_csv(res_dir / "summary_by_model_condition.csv").set_index(["model", "condition"])
    r = pd.read_csv(res_dir / "rtfx.csv").set_index("model").loc[name]
    row = {}
    for cond, suffix in (("clean", "clean"), ("snr_0dB", "0dB")):
        row[f"wer_{suffix}"] = summary.loc[(name, cond), "wer"]
        row[f"cer_{suffix}"] = summary.loc[(name, cond), "cer"]
    row.update({"rtfx": r["rtfx"], "inference_sec_total": r["inference_sec"],
                "peak_gpu_memory_gb": r["peak_gpu_memory_gb"], "inference_hardware": r["gpu"],
                "inference_batch_size": r["batch_size"],
                "inference_dtype": r["dtype"] if isinstance(r["dtype"], str) else "torch.float32"})
    return row


def build_table(cfg: dict) -> pd.DataFrame:
    rows = []
    for name in MODEL_NAMES:
        rows.append({"model": name, **size_and_params(cfg, name),
                     **(CUSTOM_TRAINING if name == "custom_cnn_bilstm_ctc" else PRETRAINED_TRAINING),
                     **results_row(name, results_path(cfg, "test"))})
    for name, (tag, note) in EXTENSION_MODELS.items():
        res_dir = results_path(cfg, tag)
        history = project_path(TRAINING_DIR) / name / "history.csv"
        if not (res_dir / "rtfx.csv").exists() or not history.exists():
            log.info("No results for %s yet (%s): row skipped", name, res_dir)
            continue
        rows.append({"model": name, **size_and_params(cfg, name),
                     **training_from_history(pd.read_csv(history), note), **results_row(name, res_dir)})
    cols = ["model", "n_params", "checkpoint_size_mb", "training_time_h", "training_hardware", "training_note",
            "wer_clean", "wer_0dB", "cer_clean", "cer_0dB", "rtfx", "inference_sec_total", "peak_gpu_memory_gb",
            "inference_hardware", "inference_batch_size", "inference_dtype", "size_note"]
    return pd.DataFrame(rows)[cols]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download
    table = build_table(load_config(args.config))
    out = ensure_dir(project_path(args.out)) / "model_comparison.csv"
    table.to_csv(out, index=False)
    log.info("Model comparison:\n%s\nSaved %s", table.drop(columns=["training_note", "size_note"]).to_string(index=False),
             out)


if __name__ == "__main__":
    main()
