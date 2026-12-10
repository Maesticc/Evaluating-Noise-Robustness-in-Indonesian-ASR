"""Train the CNN-BiLSTM-CTC model from scratch on the training split.

The validation split picks the best checkpoint and stops training early; the test split is not used.
The training state is saved to last.pt after every epoch, so a stopped run continues with --resume.

Every epoch logs the train loss, the val WER/CER/CTC loss on the fixed val subset, and WER/CER/CTC loss on
a fixed subset of training utterances (train-eval, clean audio, eval mode), so the generalization gap can
be followed over training.

Checkpoints go to --out-dir (default: the folder of `models.custom_cnn_bilstm_ctc.checkpoint`). A new run
refuses to start when that folder already holds best.pt: pass a new --out-dir or continue with --resume.

--augment trains the extension model `custom_cnn_bilstm_ctc_aug` (default folder: its configured checkpoint)
with the pre-registered noise augmentation of the `augmentation` config block: each training utterance, each
epoch, gets noise with probability p_noise at an SNR drawn uniformly from [snr_min_db, snr_max_db]. The noise
comes from the noise_train pool restricted to the evaluation categories (category uniform, then file uniform,
then a random offset). The draw depends only on (seed, epoch, index), so --resume reproduces it. Validation
and train-eval subsets stay clean. Everything else is identical to the baseline run.

--specaugment trains the extension model `custom_cnn_bilstm_ctc_specaug` with the pre-registered SpecAugment of
the `specaugment` config block, on training batches only: after the per-utterance normalization and before the
CNN, every utterance gets frequency masks and time masks (masked values set to 0, the normalized mean; padding
frames are never masked). The masks come from a generator seeded with (seed, epoch), so --resume reproduces
them. No noise is added: --augment and --specaugment cannot be combined.

Usage:
    python -m src.train_custom_model [--max-epochs N] [--resume] [--max-hours H] [--out-dir DIR]
                                     [--augment | --specaugment]
"""

from __future__ import annotations

import argparse
import math
import time

import jiwer
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.custom_cnn_bilstm_ctc import CharVocab, CustomASR, pad_batch, save_checkpoint
from src.data_loader import eligible_speech
from src.noise_mixing import load_noise, load_speech, mix_at_snr, pairing_noise, select_noise_segment
from src.preprocessing import normalize_text
from src.utils import (ensure_dir, environment_info, get_logger, load_config, project_path, resolve_device,
                       save_json, set_seed, stable_seed)

TRAIN_EVAL_UTTERANCES = 2000  # fixed-seed subset of the training split scored every epoch
BASELINE_MODEL = "custom_cnn_bilstm_ctc"
AUG_MODEL = "custom_cnn_bilstm_ctc_aug"
SPECAUG_MODEL = "custom_cnn_bilstm_ctc_specaug"
MAX_OFFSET_DRAWS = 100  # tries to find a noise crop that is not digital silence


class SpeechDataset(Dataset):
    def __init__(self, cfg: dict, rows: pd.DataFrame, vocab: CharVocab):
        self.cfg, self.rows, self.vocab = cfg, rows.reset_index(drop=True), vocab

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        wave = load_speech(self.cfg, row["audio_path"])
        text = normalize_text(row["transcript"], self.cfg)
        return wave, torch.tensor(self.vocab.encode(text), dtype=torch.long), text


def augmentation_settings(cfg: dict) -> dict:
    """The pre-registered augmentation settings plus the noise files they use (stored with the run)."""
    acfg = cfg["augmentation"]
    if acfg["noise_pool"] != cfg["mixing"]["augmentation_noise_pool"]:
        raise ValueError("augmentation.noise_pool must equal mixing.augmentation_noise_pool")
    noise = pairing_noise(cfg, "train")  # noise_train, restricted to the evaluation categories
    return {"p_noise": float(acfg["p_noise"]), "snr_min_db": float(acfg["snr_min_db"]),
            "snr_max_db": float(acfg["snr_max_db"]), "noise_pool": acfg["noise_pool"],
            "min_noise_rms_dbfs": float(cfg["noise_audit"]["silence_rms_dbfs"]),  # quieter crops are redrawn
            "categories": sorted(noise["noise_category"].unique()),
            "noise_ids": sorted(noise["noise_id"].astype(str))}


class AugmentedSpeechDataset(SpeechDataset):
    """Training set with on-the-fly noise. Set `epoch` before each epoch's DataLoader is built: the noise
    of item i depends only on (seed, epoch, i). All noise files are loaded into memory once."""

    def __init__(self, cfg: dict, rows: pd.DataFrame, vocab: CharVocab):
        super().__init__(cfg, rows, vocab)
        acfg = cfg["augmentation"]
        self.p_noise = float(acfg["p_noise"])
        self.snr_min = float(acfg["snr_min_db"])
        self.snr_max = float(acfg["snr_max_db"])
        self.seed = cfg["project"]["seed"]
        self.sr = cfg["audio"]["target_sample_rate"]
        self.epoch = 1
        self.silence_power = 10 ** (cfg["noise_audit"]["silence_rms_dbfs"] / 10)  # -60 dBFS as mean power
        # noise waveforms per category, loaded once (no disk reads per item)
        noise = pairing_noise(cfg, "train")
        self.categories = sorted(noise["noise_category"].unique())
        self.noise = {}
        for cat in self.categories:
            paths = noise.loc[noise["noise_category"] == cat, "noise_path"]
            self.noise[cat] = [load_noise(cfg, p) for p in paths]

    def augment(self, wave: np.ndarray, i: int) -> tuple[np.ndarray, dict | None]:
        """Return the (possibly noisy) waveform and the mixing info (None if kept clean)."""
        rng = np.random.default_rng(stable_seed(self.seed, "aug", self.epoch, i))
        if rng.random() >= self.p_noise:
            return wave, None
        snr = float(rng.uniform(self.snr_min, self.snr_max))
        category = self.categories[int(rng.integers(len(self.categories)))]
        files = self.noise[category]
        noise = files[int(rng.integers(len(files)))]
        # random start in the noise file (same rule as build_pairs; short files are tiled).
        # A few noise_train files contain stretches of digital silence (e.g. Munching_1: 2.9 s of zeros), where no
        # SNR can be set. Such a crop (RMS below the noise audit's silence threshold) is redrawn from the same rng.
        for _ in range(MAX_OFFSET_DRAWS):
            if noise.size >= wave.size:
                offset = int(rng.integers(noise.size - wave.size + 1))
            else:
                offset = int(rng.integers(noise.size))
            segment = select_noise_segment(noise, wave.size, offset)
            if np.mean(segment.astype(np.float64) ** 2) >= self.silence_power:
                return mix_at_snr(wave, segment, snr, self.cfg["mixing"], self.sr, gain=None)
        raise ValueError(f"No non-silent noise segment found for item {i} after {MAX_OFFSET_DRAWS} draws")

    def __getitem__(self, i):
        wave, labels, text = super().__getitem__(i)
        return self.augment(wave, i)[0], labels, text


def specaugment_settings(cfg: dict) -> dict:
    """The pre-registered SpecAugment settings (stored with the run)."""
    scfg = cfg["specaugment"]
    return {"freq_masks": int(scfg["freq_masks"]), "freq_width": int(scfg["freq_width"]),
            "time_masks": int(scfg["time_masks"]), "time_width": int(scfg["time_width"]),
            "max_time_fraction": float(scfg["max_time_fraction"])}


def _uniform_int(low: int, high: int, generator: torch.Generator) -> int:
    """Integer drawn uniformly from [low, high] (both included)."""
    return int(torch.randint(low, high + 1, (1,), generator=generator))


def spec_augment(feats: torch.Tensor, frame_lengths: torch.Tensor, settings: dict,
                 generator: torch.Generator) -> torch.Tensor:
    """Return a copy of `feats` (B, n_mels, frames) with SpecAugment masks set to 0.
    Per utterance: `freq_masks` masks of width U[0, freq_width] Mel bins and `time_masks` masks of width
    U[0, min(time_width, max_time_fraction * real frames)] frames, placed inside the real frames only."""
    feats = feats.clone()
    n_mels = feats.size(1)
    for i in range(feats.size(0)):
        n_frames = int(frame_lengths[i])
        for _ in range(settings["freq_masks"]):
            width = _uniform_int(0, settings["freq_width"], generator)
            start = _uniform_int(0, n_mels - width, generator)
            feats[i, start:start + width, :n_frames] = 0
        max_width = min(settings["time_width"], int(settings["max_time_fraction"] * n_frames))
        for _ in range(settings["time_masks"]):
            width = _uniform_int(0, max_width, generator)
            start = _uniform_int(0, n_frames - width, generator)
            feats[i, :, start:start + width] = 0
    return feats


def collate(batch):
    waves, labels, texts = zip(*batch)
    return list(waves), list(labels), list(texts)


@torch.no_grad()
def evaluate(model: CustomASR, loader: DataLoader, device: str) -> dict:
    """WER, CER (fractions) and mean CTC loss in eval mode. The loss uses the training setup (blank=0,
    zero_infinity=True, mean over targets per utterance) and is averaged over utterances."""
    model.eval()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")
    refs, hyps, losses = [], [], []
    for waves, labels, texts in loader:
        wave, lengths = pad_batch(waves, device)
        log_probs, out_lengths = model(wave, lengths)
        targets = torch.cat(labels).to(device)
        target_lengths = torch.tensor([len(l) for l in labels], device=device)
        loss = ctc(log_probs.float().transpose(0, 1), targets, out_lengths, target_lengths)
        # same as CTCLoss(reduction="mean") per batch, but weighted by utterances across batches
        losses += (loss / target_lengths.clamp(min=1)).tolist()
        hyps += model.greedy_decode(log_probs, out_lengths)
        refs += texts
    return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "loss": float(np.mean(losses)),
            "example": (refs[0], hyps[0])}


def training_frames(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training utterances (duration-filtered) and the fixed-seed val subset used for checkpoint selection."""
    tcfg = cfg["models"]["custom_cnn_bilstm_ctc"]["training"]
    seed = cfg["project"]["seed"]
    train_df, val_df = eligible_speech(cfg, "train"), eligible_speech(cfg, "val")
    dur = pd.to_numeric(train_df["duration_sec"], errors="coerce")
    train_df = train_df[dur <= tcfg["max_train_duration_sec"]]
    if tcfg.get("max_val_utterances") and len(val_df) > tcfg["max_val_utterances"]:
        val_df = val_df.sample(n=tcfg["max_val_utterances"], random_state=seed)
    return train_df, val_df


def train_eval_subset(train_df: pd.DataFrame, seed: int, n: int = TRAIN_EVAL_UTTERANCES) -> pd.DataFrame:
    """Fixed-seed subset of the training utterances, scored on clean audio like the val subset."""
    return train_df.sample(n=min(n, len(train_df)), random_state=seed)


def default_out_dir(cfg: dict, model: str = BASELINE_MODEL):
    """Folder of the configured checkpoint (the baseline run, or the augmented run)."""
    return project_path(cfg["models"][model]["checkpoint"]).parent


def check_out_dir(out_dir, resume: bool) -> None:
    """A new (non-resume) run must not overwrite an existing best.pt."""
    best = out_dir / "best.pt"
    if not resume and best.exists():
        raise FileExistsError(
            f"{best} already exists and a new run would overwrite it. Pass a new --out-dir for a new run, "
            "or use --resume to continue the run saved there.")


def save_training_state(path, settings: dict, epoch: int, best: float, patience: int, history: list,
                        model, optim, sched, scaler) -> None:
    """Save everything needed to continue training. Written to a temporary file first, so a crash
    while saving never leaves a broken last.pt."""
    state = {"settings": settings, "epoch": epoch, "best": best, "patience": patience, "history": history,
             "model": model.state_dict(), "optimizer": optim.state_dict(), "scheduler": sched.state_dict(),
             "scaler": scaler.state_dict()}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_training_state(path, settings: dict, model, optim, sched, scaler, device: str):
    """Restore a run saved by save_training_state. Returns (next epoch, best, patience, history)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: there is no interrupted run to resume")
    state = torch.load(path, map_location=device, weights_only=False)
    if state["settings"] != settings:
        raise ValueError("The saved run used other settings (epochs, number of training utterances or "
                         "vocabulary). Resume with exactly the same command as the interrupted run.")
    model.load_state_dict(state["model"])
    optim.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    return state["epoch"] + 1, state["best"], state["patience"], state["history"]


def train(cfg: dict, max_epochs: int | None = None, max_train_utt: int | None = None, resume: bool = False,
          max_hours: float | None = None, out_dir=None,
          train_eval_utt: int = TRAIN_EVAL_UTTERANCES, augment: bool = False, specaugment: bool = False) -> None:
    """`max_hours`: stop after the last epoch that fits in this time (e.g. a Kaggle session).
    `out_dir`: checkpoint folder (default: folder of the configured checkpoint).
    `augment`: train the noise-augmented model (training hyperparameters stay those of the baseline).
    `specaugment`: train the SpecAugment model (training hyperparameters stay those of the baseline)."""
    if augment and specaugment:
        raise ValueError("--augment and --specaugment cannot be combined: each experiment changes one thing")
    session_start = time.time()
    model_name = AUG_MODEL if augment else SPECAUG_MODEL if specaugment else BASELINE_MODEL
    tcfg = cfg["models"][BASELINE_MODEL]["training"]
    mcfg = cfg["models"][BASELINE_MODEL]
    if model_name != BASELINE_MODEL:  # features/architecture from the extension entry (YAML aliases of the baseline)
        mcfg = {**cfg["models"][model_name], "training": tcfg}
        for key in ("features", "architecture"):
            if mcfg[key] != cfg["models"][BASELINE_MODEL][key]:
                raise ValueError(f"{model_name}.{key} differs from the baseline; it must be identical")
    seed = cfg["project"]["seed"]
    out_dir = project_path(out_dir) if out_dir else default_out_dir(cfg, model_name)
    check_out_dir(out_dir, resume)  # before any data loading
    out_dir = ensure_dir(out_dir)
    set_seed(seed)
    device = resolve_device(cfg["inference"]["device"])
    log = get_logger("train_custom", project_path(cfg["paths"]["logs_dir"]) / "train_custom_model.log")

    train_df, val_df = training_frames(cfg)
    if max_train_utt or tcfg.get("max_train_utterances"):
        n = max_train_utt or tcfg["max_train_utterances"]
        train_df = train_df.sample(n=min(n, len(train_df)), random_state=seed)
    train_eval_df = train_eval_subset(train_df, seed, train_eval_utt)
    log.info("Train utterances: %d | train-eval: %d | val utterances: %d | device: %s | out: %s",
             len(train_df), len(train_eval_df), len(val_df), device, out_dir)

    vocab = CharVocab.from_texts(normalize_text(t, cfg) for t in train_df["transcript"])
    log.info("Vocabulary (%d incl. blank): %s", len(vocab), "".join(vocab.itos[1:]))

    aug = augmentation_settings(cfg) if augment else None
    aug_extra = {"model_name": AUG_MODEL, "augmentation": aug} if augment else {}  # saved with the run
    if augment:
        log.info("Noise augmentation: p=%.2f, SNR U[%.1f, %.1f] dB, %d noise files in %s",
                 aug["p_noise"], aug["snr_min_db"], aug["snr_max_db"], len(aug["noise_ids"]), aug["categories"])
    specaug = specaugment_settings(cfg) if specaugment else None
    if specaugment:
        aug_extra = {"model_name": SPECAUG_MODEL, "specaugment": specaug}  # saved with the run
        log.info("SpecAugment on training batches: %s", specaug)
    train_set = AugmentedSpeechDataset(cfg, train_df, vocab) if augment else SpeechDataset(cfg, train_df, vocab)
    steps_per_epoch = math.ceil(len(train_set) / tcfg["batch_size"])
    val_loader = DataLoader(SpeechDataset(cfg, val_df, vocab), batch_size=tcfg["batch_size"], shuffle=False,
                            collate_fn=collate, num_workers=tcfg["num_workers"])
    train_eval_loader = DataLoader(SpeechDataset(cfg, train_eval_df, vocab), batch_size=tcfg["batch_size"],
                                   shuffle=False, collate_fn=collate, num_workers=tcfg["num_workers"])

    model = CustomASR(vocab, mcfg["features"], mcfg["architecture"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Parameters: %.2fM", n_params / 1e6)
    optim = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    epochs = max_epochs or tcfg["max_epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=tcfg["learning_rate"], epochs=epochs,
                                                steps_per_epoch=max(1, steps_per_epoch), pct_start=0.1)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = bool(tcfg["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    metric = tcfg["selection_metric"]
    last_path = out_dir / "last.pt"
    # A run can only be resumed with the same settings it was started with.
    settings = {"epochs": epochs, "n_train": len(train_df), "vocab": vocab.itos}
    if augment:
        settings["augmentation"] = aug
    if specaugment:
        settings["specaugment"] = specaug
    start_epoch, best, patience, history = 1, math.inf, 0, []
    if resume:
        start_epoch, best, patience, history = load_training_state(last_path, settings, model, optim, sched,
                                                                   scaler, device)
        log.info("Resumed from %s: continuing at epoch %d (best val %s so far %.4f)",
                 last_path, start_epoch, metric, best)
    elif last_path.exists():
        log.warning("%s will be overwritten by this new run (use --resume to continue the old run)", last_path)

    stopped_by_time = False
    for epoch in range(start_epoch, epochs + 1):
        if patience >= tcfg["early_stopping_patience"]:
            log.info("Early stopping after %d epochs without improvement", patience)
            break
        if max_hours and epoch > start_epoch:
            # stop when one more epoch of average length would not fit
            spent = time.time() - session_start
            if spent + spent / (epoch - start_epoch) > max_hours * 3600:
                log.info("Time budget of %.1f h reached after epoch %d; continue with --resume", max_hours, epoch - 1)
                stopped_by_time = True
                break
        # shuffle order (and the noise, with --augment) depends only on the epoch, so a resumed run sees the same
        if augment:
            train_set.epoch = epoch
        train_loader = DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True, collate_fn=collate,
                                  num_workers=tcfg["num_workers"],
                                  generator=torch.Generator().manual_seed(seed + epoch))
        if specaugment:  # masks depend only on the epoch, so a resumed run draws the same ones
            mask_generator = torch.Generator().manual_seed(stable_seed(seed, "specaug", epoch))
        model.train()
        t0, losses = time.time(), []
        for step, (waves, labels, _) in enumerate(train_loader, 1):
            wave, lengths = pad_batch(waves, device)
            targets = torch.cat(labels).to(device)
            target_lengths = torch.tensor([len(l) for l in labels], device=device)
            with torch.autocast(device_type=device, enabled=use_amp):
                if specaugment:  # same as model(wave, lengths), with the masks between features and CNN
                    feats, frame_lengths = model.features(wave, lengths)
                    feats = spec_augment(feats, frame_lengths, specaug, mask_generator)
                    log_probs, out_lengths = model.model(feats, frame_lengths)
                else:
                    log_probs, out_lengths = model(wave, lengths)
            loss = ctc(log_probs.float().transpose(0, 1), targets, out_lengths, target_lengths)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(optim)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            if step % 200 == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch, step, len(train_loader), np.mean(losses[-200:]))

        train_sec = time.time() - t0
        val = evaluate(model, val_loader, device)
        tr = evaluate(model, train_eval_loader, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_wer": val["wer"],
                  "val_cer": val["cer"], "train_sec": round(train_sec, 1), "epoch_sec": round(time.time() - t0, 1),
                  "val_loss": val["loss"], "train_eval_wer": tr["wer"], "train_eval_cer": tr["cer"],
                  "train_eval_loss": tr["loss"]}
        history.append(record)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)  # saved every epoch
        log.info("epoch %d | loss %.4f | val loss %.4f WER %.4f CER %.4f | train-eval loss %.4f WER %.4f CER %.4f"
                 " | train %.0fs, total %.0fs | ref=%r hyp=%r",
                 epoch, record["train_loss"], val["loss"], val["wer"], val["cer"], tr["loss"], tr["wer"], tr["cer"],
                 record["train_sec"], record["epoch_sec"], *val["example"])

        score = val[metric]
        if score < best:
            best, patience = score, 0
            save_checkpoint(out_dir / "best.pt", model, mcfg,
                            {"epoch": epoch, "val": {k: val[k] for k in ("wer", "cer")}, "seed": seed,
                             **aug_extra})
            log.info("New best val %s %.4f -> saved %s", metric, score, out_dir / "best.pt")
        else:
            patience += 1
        save_training_state(last_path, settings, epoch, best, patience, history, model, optim, sched, scaler)

    save_json({"best_val_" + metric: best, "epochs_run": len(history), "finished": not stopped_by_time,
               "n_train": len(train_df), "n_val": len(val_df), "n_train_eval": len(train_eval_df),
               "n_params": n_params, "config": mcfg,
               **aug_extra,
               "environment": environment_info()},
              out_dir / "training_summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-train-utterances", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Continue the interrupted run saved in last.pt")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Stop cleanly before this many hours (e.g. 11 on Kaggle); continue later with --resume")
    parser.add_argument("--out-dir", default=None,
                        help="Checkpoint folder (default: folder of the configured checkpoint). A new run refuses "
                             "to overwrite an existing best.pt there.")
    parser.add_argument("--train-eval-utterances", type=int, default=TRAIN_EVAL_UTTERANCES,
                        help="Size of the fixed training subset scored every epoch")
    parser.add_argument("--augment", action="store_true",
                        help="Train custom_cnn_bilstm_ctc_aug with the pre-registered noise augmentation")
    parser.add_argument("--specaugment", action="store_true",
                        help="Train custom_cnn_bilstm_ctc_specaug with the pre-registered SpecAugment")
    args = parser.parse_args()
    if args.augment and args.specaugment:
        parser.error("--augment and --specaugment cannot be combined")
    train(load_config(args.config), args.max_epochs, args.max_train_utterances, args.resume, args.max_hours,
          args.out_dir, args.train_eval_utterances, args.augment, args.specaugment)


if __name__ == "__main__":
    main()
