"""Full test of the three ASR models on Kaggle."""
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
EVAL_RESERVE_HOURS = 0.4
WORK = Path("/kaggle/working")
CODE = Path("/tmp/aol_dl_code")
DATA = Path("/tmp/aol_dl_data")
PRED = WORK / "predictions"
MODELS = ["custom_cnn_bilstm_ctc", "wav2vec2", "whisper"]
SPEECH_COMMIT = "97a862f3f1315649a3520bb88d8dc424be96fbcf"
NOISE_COMMIT = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
CTC_SHA256 = "4222c1baf006a97a135013623accd7f37d5942f1b935c252d14d9b620415781b"
EXPECTED = {
    "train": {"n": 72987, "sha256": "a86b7c50df484cd1ff298c5e03ecd7e9ac693779ed640db1554cb6f578dc3bce"},
    "val": {"n": 15665, "sha256": "c0aea152ced0be282469cc4e29cbb3e803101cfb498712b6091576b7377e7866"},
    "test": {"n": 15673, "sha256": "a9f6f411bfc5818c5a366fbe0ce9697413fce3b5650b3035f7952c631a83de32"},
    "noise_valid": {"n": 110, "sha256": "1b7102828ea6e857836e1e9f14b568d6a4fcadad87a750f1c150eb2d9ed54623"},
}
start = time.time()


def hours_left() -> float:
    return MAX_HOURS - (time.time() - start) / 3600


def run(*cmd, cwd=CODE, check=True):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    r = subprocess.run(list(map(str, cmd)), cwd=cwd, check=check)
    print(f"  done in {time.time() - t0:.0f} s", flush=True)
    return r


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(ids) -> dict:
    ids = sorted(ids)
    return {"n": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


# setup
run("nvidia-smi", cwd="/tmp", check=False)
run("git", "clone", "--branch", BRANCH, REPO, CODE, cwd="/tmp")
commit = subprocess.run(["git", "-C", str(CODE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("code commit:", commit)
run(sys.executable, "-m", "pip", "install", "-q", "jiwer==4.0.0", "transformers==5.23.0", cwd="/tmp")

cfg = yaml.safe_load(open(CODE / "config" / "config.yaml", encoding="utf-8"))
cfg["paths"].update({
    "speech_root": str(DATA / "indonesia_asr"),
    "speech_metadata": str(DATA / "indonesia_asr" / "metadata" / "dataset_metadata_public.csv"),
    "speech_split_assignment": str(DATA / "indonesia_asr" / "splits" / "speaker_split_assignment_public.csv"),
    "noise_root": str(DATA / "ms_snsd"),
    "manifests_dir": str(DATA / "manifests"),
    "predictions_dir": str(PRED),
    "plots_dir": str(WORK / "plots"),
    "logs_dir": str(WORK / "logs"),
    "models_dir": str(WORK / "models"),
})
cfg["datasets"]["speech"]["revision"] = SPEECH_COMMIT
cfg["models"]["custom_cnn_bilstm_ctc"]["checkpoint"] = str(WORK / "models" / "custom_cnn_bilstm_ctc" / "best.pt")
cfg["models"]["whisper"]["batch_size"] = 16
config_path = WORK / "config_kaggle_test.yaml"
yaml.safe_dump(cfg, open(config_path, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)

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
        raise SystemExit(f"{folder} version differs from the laptop - test not started")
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
    raise SystemExit("Audit result differs from the laptop - test not started")
print(f"DATA READY after {(time.time() - start) / 60:.1f} min: audit result identical to the laptop.")

# model
inputs = Path("/kaggle/input")
ckpt = next(p for p in inputs.rglob("best.pt") if "custom_cnn_bilstm_ctc" in str(p))
(WORK / "models" / "custom_cnn_bilstm_ctc").mkdir(parents=True, exist_ok=True)
shutil.copy(ckpt, WORK / "models" / "custom_cnn_bilstm_ctc" / "best.pt")
ctc_hash = sha256_file(WORK / "models" / "custom_cnn_bilstm_ctc" / "best.pt")
print("CNN-BiLSTM-CTC best.pt:", "SAME as the laptop" if ctc_hash == CTC_SHA256 else f"DIFFERENT ({ctc_hash})")
if ctc_hash != CTC_SHA256:
    raise SystemExit("Trained model differs from the one used on the laptop - test not started")

PRED.mkdir(parents=True, exist_ok=True)
earlier = [p for p in inputs.rglob("*") if p.is_file() and p.parent.name == "predictions"
           and p.name.startswith(("predictions_test_", "run_test_")) and "_pilot" not in p.name]
for p in earlier:
    shutil.copy(p, PRED / p.name)
earlier_conditions = list(inputs.rglob("conditions_test.csv"))
first_session = not earlier
print("first session" if first_session else f"continuing: {sorted(p.name for p in earlier)}")

# pilot check
pilot_report = {}
if first_session:
    run(sys.executable, "-m", "src.noise_mixing", "--config", config_path, "build-pairs", "--split", "test", "--pilot")
    mine = pd.read_csv(DATA / "manifests" / "conditions_test_pilot.csv", keep_default_na=False)
    laptop = pd.read_csv(CODE / "data" / "processed" / "manifests" / "conditions_test_pilot.csv", keep_default_na=False)
    key = ["utt_id", "condition", "noise_id", "noise_offset"]
    same_pairs = mine[key].astype(str).equals(laptop[key].astype(str))
    gain_diff = (pd.to_numeric(mine["output_gain"]) - pd.to_numeric(laptop["output_gain"])).abs().max()
    print(f"pilot pairing: noise files and offsets {'SAME' if same_pairs else 'DIFFERENT'}, "
          f"max gain difference {gain_diff:.2e}")
    pilot_report["pairing_same"] = bool(same_pairs)
    run(sys.executable, "-m", "src.inference", "--config", config_path, "--pilot", "--models", *MODELS)
    for m in MODELS:
        k = pd.read_csv(PRED / f"predictions_test_pilot_{m}.csv", keep_default_na=False).set_index(["utt_id", "condition"])
        lap = pd.read_csv(CODE / "output" / "predictions" / f"predictions_test_pilot_{m}.csv",
                          keep_default_na=False).set_index(["utt_id", "condition"])
        same = int((k["hypothesis"] == lap.loc[k.index, "hypothesis"]).sum())
        rtfx = pd.to_numeric(k["audio_sec"]).sum() / pd.to_numeric(k["inference_sec"]).sum()
        print(f"pilot {m:22s} transcripts identical to the laptop: {same}/{len(k)} | RTFx on this GPU {rtfx:.1f}")
        pilot_report[m] = {"identical": same, "rows": len(k), "rtfx_t4": round(rtfx, 2)}
    run(sys.executable, "-m", "src.evaluate", "--config", config_path, "--pilot", "--models", *MODELS)
    json.dump(pilot_report, open(WORK / "PILOT_CHECK.json", "w"), indent=2)

# full test
if earlier_conditions:
    shutil.copy(earlier_conditions[0], DATA / "manifests" / "conditions_test.csv")
    print("conditions_test.csv taken from the earlier session")
else:
    run(sys.executable, "-m", "src.noise_mixing", "--config", config_path, "build-pairs", "--split", "test")
shutil.copy(DATA / "manifests" / "conditions_test.csv", WORK / "conditions_test.csv")
print("conditions_test.csv sha256:", sha256_file(WORK / "conditions_test.csv"))

todo = [m for m in MODELS if not (PRED / f"predictions_test_{m}.csv").exists()]
print("models still to run:", todo, f"| {hours_left():.2f} h left in this session")
if todo:
    run(sys.executable, "-m", "src.inference", "--config", config_path, "--models", *todo, "--resume",
        "--max-hours", round(hours_left() - EVAL_RESERVE_HOURS, 2))

done = [m for m in MODELS if (PRED / f"predictions_test_{m}.csv").exists()]
status = {"code_commit": commit, "models_done": done, "pilot_check": pilot_report,
          "session_hours": round((time.time() - start) / 3600, 2)}
if len(done) == len(MODELS):
    run(sys.executable, "-m", "src.evaluate", "--config", config_path, "--models", *MODELS)
    status["full_test"] = "FINISHED"
else:
    status["full_test"] = "UNFINISHED - run the next session with this notebook's output attached"
json.dump(status, open(WORK / "TEST_STATUS.json", "w"), indent=2)
print("\n" + json.dumps(status, indent=2))
