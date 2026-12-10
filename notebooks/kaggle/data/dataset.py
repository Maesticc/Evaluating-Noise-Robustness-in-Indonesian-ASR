"""Download and audit the data on Kaggle."""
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
WORK = Path("/kaggle/working")
CODE = Path("/tmp/aol_dl_code")
SPEECH, NOISE, MANIFESTS = WORK / "indonesia_asr", WORK / "ms_snsd", WORK / "manifests"
SHARDS_TMP = Path("/tmp/aol_dl_shards")

EXPECTED = {
    "train": {"n": 72987, "sha256": "a86b7c50df484cd1ff298c5e03ecd7e9ac693779ed640db1554cb6f578dc3bce"},
    "val": {"n": 15665, "sha256": "c0aea152ced0be282469cc4e29cbb3e803101cfb498712b6091576b7377e7866"},
    "test": {"n": 15673, "sha256": "a9f6f411bfc5818c5a366fbe0ce9697413fce3b5650b3035f7952c631a83de32"},
    "noise_valid": {"n": 110, "sha256": "1b7102828ea6e857836e1e9f14b568d6a4fcadad87a750f1c150eb2d9ed54623"},
}


def run(*cmd, cwd=CODE):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd)
    print(f"  done in {time.time() - t0:.0f} s", flush=True)


def fingerprint(ids) -> dict:
    ids = sorted(ids)
    return {"n": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


# setup
run("git", "clone", "--branch", BRANCH, REPO, CODE, cwd="/tmp")
commit = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("code commit:", commit)

cfg = yaml.safe_load(open(CODE / "config" / "config.yaml", encoding="utf-8"))
cfg["paths"].update({
    "speech_root": str(SPEECH),
    "speech_metadata": str(SPEECH / "metadata" / "dataset_metadata_public.csv"),
    "speech_split_assignment": str(SPEECH / "splits" / "speaker_split_assignment_public.csv"),
    "noise_root": str(NOISE),
    "manifests_dir": str(MANIFESTS),
    "logs_dir": str(WORK / "logs"),
})
config_path = WORK / "config_kaggle_data.yaml"
yaml.safe_dump(cfg, open(config_path, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
MANIFESTS.mkdir(parents=True, exist_ok=True)
for name in ["manual_review_decisions.csv", "noise_speech_check.csv"]:
    shutil.copy(CODE / "data" / "processed" / "manifests" / name, MANIFESTS / name)

# download
(SPEECH / "data").mkdir(parents=True, exist_ok=True)
SHARDS_TMP.mkdir(parents=True, exist_ok=True)
(SPEECH / "data" / "audio_shards").symlink_to(SHARDS_TMP, target_is_directory=True)
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-speech")
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-noise")

# audit
run(sys.executable, "-m", "src.data_loader", "--config", config_path, "build-manifests")
run(sys.executable, "-m", "src.audio_validation", "--config", config_path, "--target", "all")

# check
speech = pd.read_csv(MANIFESTS / "speech_manifest.csv", keep_default_na=False)
noise = pd.read_csv(MANIFESTS / "noise_manifest.csv", keep_default_na=False)
eligible = speech["eligible_primary"].astype(str).str.lower().eq("true")
got = {split: fingerprint(speech.loc[eligible & speech["official_split"].eq(split), "utt_id"])
       for split in ["train", "val", "test"]}
got["noise_valid"] = fingerprint(noise.loc[noise["quality_status"].eq("valid"), "noise_id"])
eval_noise = noise[(noise["noise_pool"] == "noise_test") & (noise["quality_status"] == "valid")]
print("\nevaluation noise per category:", eval_noise["noise_category"].value_counts().to_dict())
for key in EXPECTED:
    status = "SAME" if got[key] == EXPECTED[key] else "DIFFERENT"
    print(f"{key:12s} kaggle n={got[key]['n']:6d}  laptop n={EXPECTED[key]['n']:6d}  -> {status}")
verified = got == EXPECTED

(SPEECH / "data" / "audio_shards").unlink()
shutil.rmtree(SPEECH / ".cache", ignore_errors=True)
size_gb = sum(f.stat().st_size for f in WORK.rglob("*") if f.is_file()) / 1e9
info = {"code_commit": commit, "verified_same_as_laptop": verified, "fingerprints": got, "output_size_gb": round(size_gb, 2)}
json.dump(info, open(WORK / "DATA_INFO.json", "w"), indent=2)
print("\n" + json.dumps(info, indent=2))
if not verified:
    raise SystemExit("Audit result differs from the laptop - check the log above")
print("\nDATA READY: audit result identical to the laptop.")
