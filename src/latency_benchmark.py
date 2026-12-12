"""Latency micro-benchmark: time to transcribe one short chunk (batch 1) on this machine.

Chunks of 1, 2, 4 and 8 s are cut from clean val utterances (never test), 20 per length, with a fixed
seed. Every call is timed end to end (preprocessing + model + decoding) with time.perf_counter and
torch.cuda.synchronize; 3 warm-up calls per model, device and length are excluded. Models use the
precision from the config (Whisper float16 on CUDA, the others float32).

None of the models streams: every chunk is transcribed on its own. Whisper pads every input to 30 s.

Usage:
    python -m src.latency_benchmark [--devices cuda cpu] [--models ...] [--n-chunks 20] [--out DIR]
    python -m src.latency_benchmark --devices cuda --models custom_cnn_bilstm_ctc custom_cnn_bilstm_ctc_aug \
        custom_cnn_bilstm_ctc_specaug --out output/results/latency_extension
"""

from __future__ import annotations

import argparse
import gc
import platform
import re
import time

import numpy as np
import pandas as pd
import torch

from src.data_loader import eligible_speech
from src.model_loader import ALL_MODEL_NAMES, MODEL_NAMES, load_model
from src.noise_mixing import load_speech
from src.utils import ensure_dir, environment_info, get_logger, load_config, project_path, save_json, stable_seed

log = get_logger("latency_benchmark")
CHUNK_SEC = (1, 2, 4, 8)
N_CHUNKS = 20
N_WARMUP = 3
CPU_SKIP = {"whisper"}  # Whisper Large-v3 on CPU is too slow for this benchmark
DEFAULT_OUT = "output/results/latency"


def safe_label(text: str) -> str:
    """'NVIDIA GeForce RTX 3050 Laptop GPU' -> 'nvidia-geforce-rtx-3050-laptop-gpu'."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def device_name(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return platform.processor() or platform.machine()


def make_chunks(cfg: dict, chunk_sec: float, n: int, seed: int) -> list[np.ndarray]:
    """`n` chunks of `chunk_sec` seconds from distinct clean val utterances at random offsets."""
    sr = cfg["audio"]["target_sample_rate"]
    val = eligible_speech(cfg, "val")
    val = val[pd.to_numeric(val["duration_sec"], errors="coerce") >= chunk_sec + 0.05]
    rows = val.sample(n=n, random_state=stable_seed(seed, "latency", chunk_sec))
    rng = np.random.default_rng(stable_seed(seed, "latency_offset", chunk_sec))
    length = int(round(chunk_sec * sr))
    chunks = []
    for path in rows["audio_path"]:
        wave = load_speech(cfg, path)
        start = int(rng.integers(0, max(1, len(wave) - length + 1)))
        chunk = wave[start:start + length]
        chunks.append(np.pad(chunk, (0, length - len(chunk))).astype(np.float32))
    return chunks


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def time_calls(model, chunks: list[np.ndarray], device: str, warmup: int = N_WARMUP) -> list[float]:
    """Latency in ms of each call `model.transcribe([chunk])`; the first `warmup` calls are not returned."""
    for chunk in chunks[:warmup]:
        model.transcribe([chunk])
    times = []
    for chunk in chunks:
        _sync(device)
        t0 = time.perf_counter()
        model.transcribe([chunk])
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def summarize(times_ms: list[float], chunk_sec: float) -> dict:
    t = np.asarray(times_ms)
    return {"n": len(t), "mean_ms": t.mean(), "median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "rtf": t.mean() / 1000 / chunk_sec}


def _free(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def benchmark(cfg: dict, devices: list[str], models: list[str], n_chunks: int) -> pd.DataFrame:
    seed = cfg["project"]["seed"]
    chunks = {sec: make_chunks(cfg, sec, n_chunks, seed) for sec in CHUNK_SEC}
    rows = []
    for device in devices:
        dev_name = device_name(device)
        for name in models:
            base = {"model": name, "device": device, "device_name": dev_name}
            if device == "cpu" and name in CPU_SKIP:
                log.info("Skipping %s on CPU", name)
                continue
            model = None
            try:
                model = load_model(name, cfg, device)
                dtype = str(getattr(model, "dtype", "torch.float32"))
                for sec in CHUNK_SEC:
                    try:
                        stats = summarize(time_calls(model, chunks[sec], device), sec)
                        rows.append({**base, "dtype": dtype, "chunk_sec": sec, "status": "ok", **stats})
                        log.info("%s %s %ds: mean %.1f ms, median %.1f, p95 %.1f, RTF %.3f", name, device, sec,
                                 stats["mean_ms"], stats["median_ms"], stats["p95_ms"], stats["rtf"])
                    except torch.cuda.OutOfMemoryError:
                        log.warning("%s on %s: OOM at %d s chunks", name, device, sec)
                        rows.append({**base, "dtype": dtype, "chunk_sec": sec, "status": "OOM"})
                        _free(device)
            except torch.cuda.OutOfMemoryError:
                log.warning("%s on %s: OOM while loading the model", name, device)
                rows += [{**base, "chunk_sec": sec, "status": "OOM"} for sec in CHUNK_SEC]
            finally:
                del model
                _free(device)
    cols = ["model", "device", "device_name", "dtype", "chunk_sec", "status", "n", "mean_ms", "median_ms", "p95_ms",
            "rtf"]
    return pd.DataFrame(rows).reindex(columns=cols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--devices", nargs="+", default=None, help="Default: cuda (if available) and cpu")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=ALL_MODEL_NAMES)
    parser.add_argument("--n-chunks", type=int, default=N_CHUNKS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.n_chunks <= N_WARMUP:
        parser.error(f"--n-chunks must be larger than the {N_WARMUP} warm-up calls")
    cfg = load_config(args.config)
    devices = args.devices or (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    table = benchmark(cfg, devices, args.models, args.n_chunks)
    label = safe_label(device_name("cuda") if "cuda" in devices else device_name("cpu"))
    out_dir = ensure_dir(project_path(args.out))
    table.to_csv(out_dir / f"latency_{label}.csv", index=False)
    env = environment_info()
    save_json({"chunk_sec": list(CHUNK_SEC), "n_chunks": args.n_chunks, "warmup_calls": N_WARMUP,
               "source": "clean val utterances", "cpu_threads": torch.get_num_threads(),
               **{k: env.get(k) for k in ("python", "platform", "processor", "torch", "transformers", "gpu",
                                          "gpu_memory_gb", "git_commit", "git_code_changed")}},
              out_dir / f"latency_{label}.json")
    log.info("Latency:\n%s\nSaved %s", table.round(3).to_string(index=False), out_dir / f"latency_{label}.csv")


if __name__ == "__main__":
    main()
