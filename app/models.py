"""Local ASR models for the real-time app. Reuses the loaders from src/model_loader.py.

- ctc:     the CNN-BiLSTM-CTC trained in this project (checkpoint from config models.custom_cnn_bilstm_ctc)
- ctc_aug: the same architecture trained with noise augmentation (config realtime.ctc_aug_checkpoint)
- whisper:  a smaller Whisper checkpoint (config realtime.whisper), because Large-v3 is too slow
            to re-decode every update on a laptop (main model)
- wav2vec2: the pretrained Wav2Vec2 XLSR Indonesian from the experiments (comparison)
"""

from __future__ import annotations

import copy
import threading
import time

import numpy as np
import torch

from src.model_loader import CustomModel, Wav2Vec2Model, WhisperModel

APP_MODELS = {
    "whisper": "Whisper",
    "ctc": "CNN-BiLSTM-CTC",
    "ctc_aug": "CTC + noise aug",
    "wav2vec2": "Wav2Vec2",
}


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
        if key == "ctc_aug":
            cfg = copy.deepcopy(self.cfg)
            cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"] = self.rt["ctc_aug_checkpoint"]
            return CustomModel(cfg, self.device)
        if key == "whisper":
            cfg = copy.deepcopy(self.cfg)
            wcfg = cfg["models"]["whisper"]
            wcfg.update(self.rt.get("whisper", {}))
            return WhisperModel(cfg, self.device)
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
                self._info[key] = {"model": key, "label": APP_MODELS[key], "device": self.device,
                                   "load_sec": round(time.perf_counter() - t0, 2), **model.describe()}
            return self._models[key], self._info[key]

    def transcriber(self, key: str):
        model, _ = self.get(key)

        def transcribe(audio: np.ndarray) -> str:
            with self.infer_lock:
                return model.transcribe([audio])[0]

        return transcribe
