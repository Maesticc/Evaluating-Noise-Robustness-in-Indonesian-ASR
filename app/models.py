"""Local ASR models for the real-time app. Reuses the loaders from src/model_loader.py.

- ctc:     the CNN-BiLSTM-CTC trained in this project (checkpoint from config models.custom_cnn_bilstm_ctc)
- ctc_aug: the same architecture trained with noise augmentation (config realtime.ctc_aug_checkpoint)
- ctc_specaug: the same architecture trained with SpecAugment (config realtime.ctc_specaug_checkpoint)
- whisper:  a smaller Whisper checkpoint (config realtime.whisper), because Large-v3 is too slow
            to re-decode every update on a laptop (main model)
- wav2vec2: the pretrained Wav2Vec2 XLSR Indonesian from the experiments (comparison)
"""

from __future__ import annotations

import copy
import re
import threading
import time

import numpy as np
import torch

from src.model_loader import CustomModel, Wav2Vec2Model, WhisperModel

# Shown in the app. Of the three CNN-BiLSTM-CTC checkpoints only the noise-augmented one is listed: it is the most
# noise-robust on the team's test set. "ctc" (baseline) and "ctc_specaug" still load if added back here.
APP_MODELS = {
    "whisper": "Whisper",
    "wav2vec2": "Wav2Vec2",
    "ctc_aug": "CNN-BiLSTM-CTC (noise aug)",
}
MODEL_LABELS = {**APP_MODELS, "ctc": "CNN-BiLSTM-CTC", "ctc_specaug": "CTC + SpecAugment"}


# Whisper sometimes loops on one word ("sato, sato, sato, ...") until max_new_tokens, which also makes
# that decode very slow. Two guards for the app (the experiment code in src/ is unchanged):
# 1) a token budget that grows with the audio length, 2) runs of one repeated word/phrase are capped.
WHISPER_TOKENS_PER_SEC = 8      # about twice a fast Indonesian speaking rate in Whisper tokens
WHISPER_MIN_TOKENS = 16
MAX_REPEATS = 6                 # a word or phrase said more than 6 times in a row is treated as a loop


def whisper_token_budget(n_samples: int, sample_rate: int = 16000, cap: int = 440) -> int:
    sec = n_samples / sample_rate
    return int(min(cap, max(WHISPER_MIN_TOKENS, sec * WHISPER_TOKENS_PER_SEC + 8)))


def _norm(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def collapse_repeats(text: str, max_repeats: int = MAX_REPEATS, max_n: int = 4) -> str:
    """Cap consecutive repetitions of the same 1..max_n word phrase at max_repeats (keeps the original words)."""
    words = text.split()
    for n in range(1, max_n + 1):
        out, i = [], 0
        while i < len(words):
            phrase = [_norm(w) for w in words[i:i + n]]
            if len(phrase) < n or not all(phrase):
                out.append(words[i]); i += 1; continue
            reps = 1
            while [_norm(w) for w in words[i + reps * n:i + (reps + 1) * n]] == phrase:
                reps += 1
            if reps > max_repeats:
                out.extend(words[i:i + max_repeats * n]); i += reps * n
            else:
                out.append(words[i]); i += 1
        words = out
    return " ".join(words)


# Whisper was trained on subtitled videos: on silence, breath or the tail of a long segment it often writes a video
# outro. These phrases are removed wherever they appear; a bare "terima kasih" is removed only when the segment is
# too short or too quiet to hold the words (a spoken "terima kasih" takes ~0.6 s and is clearly above -35 dBFS).
OUTRO_PHRASES = re.compile(
    r"\b(terima kasih (sudah|telah|karena|kerena|krn|atas) (menonton|menyaksikan|mendengarkan)[^.!?]*"
    r"|jangan lupa (like|subscribe|share)[^.!?]*|sampai jumpa (di|pada) (video|episode)[^.!?]*"
    r"|(subtitle|subtitles|teks|terjemahan) (oleh|by)[^.!?]*|thanks? (for|you for) watching[^.!?]*)[.!?]*",
    re.IGNORECASE)
BARE_THANKS = re.compile(r"^\W*(terima kasih|makasih|thank you)( banyak)?\W*$", re.IGNORECASE)


def peak_dbfs(wave: np.ndarray, sample_rate: int = 16000, frame_ms: float = 30.0) -> float:
    n = max(int(sample_rate * frame_ms / 1000), 1)
    frames = len(wave) // n
    if frames == 0:
        return -120.0
    rms = np.sqrt((np.asarray(wave[:frames * n], dtype=np.float64).reshape(frames, n) ** 2).mean(axis=1))
    return float(20 * np.log10(rms.max() + 1e-9))


def remove_closing_phrases(text: str, wave: np.ndarray, sample_rate: int = 16000) -> str:
    text = re.sub(r"\s{2,}", " ", OUTRO_PHRASES.sub("", text)).strip()
    if BARE_THANKS.match(text) and (len(wave) < 0.6 * sample_rate or peak_dbfs(wave, sample_rate) < -35.0):
        return ""
    return text


class GuardedWhisper:
    """Wraps WhisperModel: per-call token budget, repeat collapsing and removal of subtitle-style closing phrases."""

    def __init__(self, model):
        self.model = model
        self.sample_rate = model.sample_rate

    def transcribe(self, waves):
        out = []
        for w in waves:
            self.model.gen_kwargs["max_new_tokens"] = whisper_token_budget(len(w), self.sample_rate)
            out.append(remove_closing_phrases(collapse_repeats(self.model.transcribe([w])[0]), w, self.sample_rate))
        return out

    def describe(self):
        return {**self.model.describe(), "guards": f"token budget {WHISPER_TOKENS_PER_SEC}/s, "
                                                    f"repeats capped at {MAX_REPEATS}, outro phrases removed"}


# the three CNN-BiLSTM-CTC checkpoints trained by the team (best epoch of each run), highlighted in the UI
TRAINED_MODELS = {"ctc", "ctc_aug", "ctc_specaug"}


def pick_device(setting: str = "auto") -> str:
    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return setting


class ModelRegistry:
    """Loads each model once, on first use. Inference is serialized with a lock (one GPU/CPU)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rt = cfg.get("realtime", {})
        self.device = pick_device(self.rt.get("device", cfg.get("inference", {}).get("device", "auto")))
        self._models: dict = {}
        self._info: dict = {}
        self._load_lock = threading.Lock()
        self.infer_lock = threading.Lock()

    def _build(self, key: str):
        if key == "ctc":
            return CustomModel(self.cfg, self.device)
        if key in ("ctc_aug", "ctc_specaug"):
            cfg = copy.deepcopy(self.cfg)
            cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"] = self.rt[f"{key}_checkpoint"]
            return CustomModel(cfg, self.device)
        if key == "whisper":
            cfg = copy.deepcopy(self.cfg)
            wcfg = cfg["models"]["whisper"]
            wcfg.update(self.rt.get("whisper", {}))
            return GuardedWhisper(WhisperModel(cfg, self.device))
        if key == "wav2vec2":
            return Wav2Vec2Model(self.cfg, self.device)
        raise ValueError(f"Unknown model '{key}'. Choose from {list(APP_MODELS)}")

    def get(self, key: str):
        with self._load_lock:
            if key not in self._models:
                t0 = time.perf_counter()
                model = self._build(key)
                # warm-up so the first real update is not slowed by lazy initialization
                model.transcribe([np.zeros(model.sample_rate, dtype=np.float32)])
                self._models[key] = model
                self._info[key] = {"model": key, "label": MODEL_LABELS[key], "device": self.device,
                                   "load_sec": round(time.perf_counter() - t0, 2), **model.describe()}
            return self._models[key], self._info[key]

    def transcriber(self, key: str):
        model, _ = self.get(key)

        def transcribe(audio: np.ndarray) -> str:
            with self.infer_lock:
                return model.transcribe([audio])[0]

        return transcribe
