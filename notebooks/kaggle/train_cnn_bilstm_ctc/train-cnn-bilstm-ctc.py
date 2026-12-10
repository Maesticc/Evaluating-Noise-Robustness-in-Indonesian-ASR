"""Train the CNN-BiLSTM-CTC model on Kaggle."""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

REPO = "https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR.git"
BRANCH = "dev_darren"
MAX_HOURS = 10.5
WORK = Path("/kaggle/working")
CODE = Path("/tmp/aol_dl_code")
DATA = Path("/tmp/aol_dl_data")
MODEL_DIR = WORK / "models" / "custom_cnn_bilstm_ctc"
SPEECH_COMMIT = "97a862f3f1315649a3520bb88d8dc424be96fbcf"
NOISE_COMMIT = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
EXPECTED = {
    "train": {"n": 72987, "sha256": "a86b7c50df484cd1ff298c5e03ecd7e9ac693779ed640db1554cb6f578dc3bce"},
    "val": {"n": 15665, "sha256": "c0aea152ced0be282469cc4e29cbb3e803101cfb498712b6091576b7377e7866"},
    "test": {"n": 15673, "sha256": "a9f6f411bfc5818c5a366fbe0ce9697413fce3b5650b3035f7952c631a83de32"},
    "noise_valid": {"n": 110, "sha256": "1b7102828ea6e857836e1e9f14b568d6a4fcadad87a750f1c150eb2d9ed54623"},
}
session_start = time.time()


def run(*cmd, cwd=CODE, check=True):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    r = subprocess.run(list(map(str, cmd)), cwd=cwd, check=check)
    print(f"  done in {time.time() - t0:.0f} s", flush=True)
    return r


def fingerprint(ids) -> dict:
    ids = sorted(ids)
    return {"n": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


# setup
run("nvidia-smi", cwd="/tmp", check=False)
run("git", "clone", "--branch", BRANCH, REPO, CODE, cwd="/tmp")
commit = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("code commit:", commit)
run(sys.executable, "-m", "pip", "install", "-q", "jiwer==4.0.0", cwd="/tmp")

cfg = yaml.safe_load(open(CODE / "config" / "config.yaml", encoding="utf-8"))
cfg["paths"].update({
    "speech_root": str(DATA / "indonesia_asr"),
    "speech_metadata": str(DATA / "indonesia_asr" / "metadata" / "dataset_metadata_public.csv"),
    "speech_split_assignment": str(DATA / "indonesia_asr" / "splits" / "speaker_split_assignment_public.csv"),
    "noise_root": str(DATA / "ms_snsd"),
    "manifests_dir": str(DATA / "manifests"),
    "logs_dir": str(WORK / "logs"),
    "models_dir": str(WORK / "models"),
})
cfg["datasets"]["speech"]["revision"] = SPEECH_COMMIT
cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"] = str(MODEL_DIR / "best.pt")
cfg["models"]["custom_cnn_bilstm_ctc"]["training"]["num_workers"] = 4
config_path = WORK / "config_kaggle_train.yaml"
yaml.safe_dump(cfg, open(config_path, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)

# data
(DATA / "manifests").mkdir(parents=True, exist_ok=True)
for name in ["manual_review_decisions.csv", "noise_speech_check.csv"]:
    shutil.copy(CODE / "data" / "processed" / "manifests" / name, DATA / "manifests" / name)
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-speech")
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-noise")
for folder, expected in [("indonesia_asr", SPEECH_COMMIT), ("ms_snsd", NOISE_COMMIT)]:
    info = json.load(open(DATA / folder / "DOWNLOAD_INFO.json"))
    got_commit = info.get("resolved_commit") or info.get("commit")
    print(f"{folder}: version {got_commit[:7]} (laptop {expected[:7]})")
    if got_commit != expected:
        raise SystemExit(f"{folder} version differs from the laptop - training not started")
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "build-manifests")
run(sys.executable, "-m", "src.audio_validation", "--config", config_path, "--target", "all")
speech = pd.read_csv(DATA / "manifests" / "speech_manifest.csv", keep_default_na=False)
noise = pd.read_csv(DATA / "manifests" / "noise_manifest.csv", keep_default_na=False)
eligible = speech["eligible_primary"].astype(str).str.lower().eq("true")
got = {s: fingerprint(speech.loc[eligible & speech["official_split"].eq(s), "utt_id"]) for s in ["train", "val", "test"]}
got["noise_valid"] = fingerprint(noise.loc[noise["quality_status"].eq("valid"), "noise_id"])
for key in EXPECTED:
    print(f"{key:12s} kaggle n={got[key]['n']:6d}  laptop n={EXPECTED[key]['n']:6d}  ->",
          "SAME" if got[key] == EXPECTED[key] else "DIFFERENT")
if got != EXPECTED:
    raise SystemExit("Audit result differs from the laptop - training not started")
data_minutes = (time.time() - session_start) / 60
json.dump({"code_commit": commit, "verified_same_as_laptop": True, "fingerprints": got,
           "data_setup_minutes": round(data_minutes, 1)}, open(WORK / "DATA_INFO.json", "w"), indent=2)
print(f"DATA READY in {data_minutes:.1f} min: audit result identical to the laptop.")

# training
previous = sorted(Path("/kaggle/input").rglob("last.pt")) if Path("/kaggle/input").exists() else []
cmd = [sys.executable, "-m", "src.train_custom_model", "--config", config_path,
       "--max-hours", round(MAX_HOURS - data_minutes / 60, 2)]
if previous:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in previous[0].parent.iterdir():
        if f.is_file():
            shutil.copy(f, MODEL_DIR / f.name)
    print("continuing from", previous[0].parent)
    cmd.append("--resume")
run(*cmd)

summary = json.load(open(MODEL_DIR / "training_summary.json"))
print("\nTRAINING", "FINISHED" if summary["finished"] else "STOPPED AT THE TIME LIMIT (run the next session)",
      "| epochs so far:", summary["epochs_run"], "| best val CER:", round(summary.get("best_val_cer", float("nan")), 4))
