"""Generalization-gap check of the trained custom model (no training).

Scores a trained CNN-BiLSTM-CTC best.pt (read only; default: the baseline) on clean audio of
  - train_eval: the fixed 2,000-utterance training subset also used for per-epoch logging, and
  - val:        the fixed 2,000-utterance val subset used for checkpoint selection during training,
with the evaluation used during training (greedy decoding, eval mode, CTC loss with blank=0,
zero_infinity=True). Reported per set: WER, CER (%) and the mean CTC loss per utterance
(CTC / target length, as in `train_custom_model.evaluate`). The test split is not used.
The noise-augmented (E1) and SpecAugment (E2) runs used the baseline training config, so the
subsets are the same for all three models.

Usage:
    python -m src.generalization_gap [--model NAME] [--checkpoint PATH] [--out CSV]
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from torch.utils.data import DataLoader

from src.custom_cnn_bilstm_ctc import load_checkpoint
from src.train_custom_model import (BASELINE_MODEL, SpeechDataset, collate, evaluate, train_eval_subset,
                                    training_frames)
from src.utils import ensure_dir, get_logger, load_config, project_path, relative_to_project, resolve_device

log = get_logger("generalization_gap")


def default_out(model: str = BASELINE_MODEL) -> str:
    """Gap table next to the model's training record."""
    return f"output/training/{model}/generalization_gap.csv"


def gap_table(rows: list[dict]) -> pd.DataFrame:
    """One row per set plus a `gap_val_minus_train` row (percentage points / loss difference)."""
    table = pd.DataFrame(rows)
    tr, val = table.set_index("set").loc["train_eval"], table.set_index("set").loc["val"]
    gap = {"set": "gap_val_minus_train", "n": None,
           **{k: val[k] - tr[k] for k in ("wer", "cer", "ctc_loss")}}
    return pd.concat([table, pd.DataFrame([gap])], ignore_index=True)


def run(cfg: dict, checkpoint=None, out=None, model_name: str = BASELINE_MODEL) -> pd.DataFrame:
    mcfg = cfg["models"][BASELINE_MODEL]  # training settings shared by all three runs
    seed = cfg["project"]["seed"]
    device = resolve_device(cfg["inference"]["device"])
    ckpt = project_path(checkpoint or cfg["models"][model_name]["checkpoint"])
    model = load_checkpoint(ckpt, device)  # reads the file only
    train_df, val_df = training_frames(cfg)
    sets = {"train_eval": train_eval_subset(train_df, seed), "val": val_df}
    rows = []
    for name, df in sets.items():
        loader = DataLoader(SpeechDataset(cfg, df, model.vocab), batch_size=mcfg["training"]["batch_size"],
                            shuffle=False, collate_fn=collate, num_workers=mcfg["training"]["num_workers"])
        t0 = time.time()
        res = evaluate(model, loader, device)
        rows.append({"set": name, "n": len(df), "wer": res["wer"] * 100, "cer": res["cer"] * 100,
                     "ctc_loss": res["loss"]})
        log.info("%s: n=%d WER %.2f %% CER %.2f %% loss %.4f (%.0f s)", name, len(df), rows[-1]["wer"],
                 rows[-1]["cer"], res["loss"], time.time() - t0)
    table = gap_table(rows)
    table.insert(0, "checkpoint", relative_to_project(ckpt))
    table["device"] = device
    out_path = project_path(out or default_out(model_name))
    ensure_dir(out_path.parent)
    table.to_csv(out_path, index=False)
    log.info("Generalization gap:\n%s\nSaved %s", table.round(4).to_string(index=False), out_path)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=BASELINE_MODEL,
                        help="custom_cnn_bilstm_ctc (default), custom_cnn_bilstm_ctc_aug or custom_cnn_bilstm_ctc_specaug")
    parser.add_argument("--checkpoint", default=None, help="Default: models.<model>.checkpoint")
    parser.add_argument("--out", default=None, help="Default: output/training/<model>/generalization_gap.csv")
    args = parser.parse_args()
    run(load_config(args.config), args.checkpoint, args.out, args.model)


if __name__ == "__main__":
    main()
