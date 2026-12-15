"""Prepare a Kaggle session for an extension experiment (noise augmentation or SpecAugment): config, data, audit.

Does what the baseline training notebook did inline, so the new notebooks stay short:
1. write a Kaggle config (data in /tmp, outputs in /kaggle/working, pinned dataset version, 4 workers);
2. download both datasets at the laptop's versions and run the audit;
3. check the audit result is identical to the laptop (same utterances and noise files);
4. check the noise_train files of the 6 evaluation categories exist (the augmentation noise);
5. with --test-pairs: build the test conditions manifest and check it is byte-identical to the laptop's,
   so the augmented model is scored on exactly the same mixtures as the baseline.

Usage (from the repository root on Kaggle):
    python -m src.kaggle_setup --checkpoint /kaggle/working/models/custom_cnn_bilstm_ctc_aug/best.pt
    python -m src.kaggle_setup --checkpoint <best.pt from the training notebook> --test-pairs
    (add --model custom_cnn_bilstm_ctc_specaug for the SpecAugment experiment)
    python -m src.kaggle_setup --model whisper_small --test-pairs     # pretrained, no checkpoint file
Writes <work>/config_kaggle.yaml and <work>/DATA_INFO.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from src.utils import PROJECT_ROOT

SPEECH_COMMIT = "97a862f3f1315649a3520bb88d8dc424be96fbcf"  # versions used on the laptop and in the baseline run
NOISE_COMMIT = "fe61c4ba0d9ac8dd7e23d719cc79f8947e1dc742"
# audit result on the laptop: number and sha256 of the sorted ids (same values as the baseline notebook)
EXPECTED = {
    "train": {"n": 72987, "sha256": "a86b7c50df484cd1ff298c5e03ecd7e9ac693779ed640db1554cb6f578dc3bce"},
    "val": {"n": 15665, "sha256": "c0aea152ced0be282469cc4e29cbb3e803101cfb498712b6091576b7377e7866"},
    "test": {"n": 15673, "sha256": "a9f6f411bfc5818c5a366fbe0ce9697413fce3b5650b3035f7952c631a83de32"},
    "noise_valid": {"n": 110, "sha256": "1b7102828ea6e857836e1e9f14b568d6a4fcadad87a750f1c150eb2d9ed54623"},
}
EVAL_CATEGORIES = ["AirConditioner", "CopyMachine", "Munching", "ShuttingDoor", "Typing", "VacuumCleaner"]
AUG_MODEL = "custom_cnn_bilstm_ctc_aug"
WHISPER_SMALL = "whisper_small"
# sha256 of data/processed/manifests/conditions_test.csv on the laptop (the mixtures behind the final results)
CONDITIONS_TEST_SHA256 = "3c64cdaf18053484b20cadc09a6e64bebb1a00949d54be13677d22bf34a10478"


def run(*cmd) -> None:
    """Run a command from the repository root and stop on failure."""
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=PROJECT_ROOT, check=True)


def write_config(data: Path, work: Path, checkpoint: str | None, model: str = AUG_MODEL) -> Path:
    """Repository config with Kaggle paths and the checkpoint of `model`. Experiment settings are not changed.
    The pretrained Whisper-small has no checkpoint file; it gets batch size 16 on the T4, as Large-v3 had."""
    cfg = yaml.safe_load(open(PROJECT_ROOT / "config" / "config.yaml", encoding="utf-8"))
    cfg["paths"].update({
        "speech_root": str(data / "indonesia_asr"),
        "speech_metadata": str(data / "indonesia_asr" / "metadata" / "dataset_metadata_public.csv"),
        "speech_split_assignment": str(data / "indonesia_asr" / "splits" / "speaker_split_assignment_public.csv"),
        "noise_root": str(data / "ms_snsd"),
        "manifests_dir": str(data / "manifests"),
        "logs_dir": str(work / "logs"),
        "predictions_dir": str(work / "predictions"),
    })
    cfg["datasets"]["speech"]["revision"] = SPEECH_COMMIT
    if model == WHISPER_SMALL:
        cfg["models"][model]["batch_size"] = 16  # as Whisper Large-v3 in the full test notebook (same output)
    else:
        cfg["models"][model]["checkpoint"] = checkpoint
    cfg["models"]["custom_cnn_bilstm_ctc"]["training"]["num_workers"] = 4  # as in the baseline Kaggle run
    path = work / "config_kaggle.yaml"
    yaml.safe_dump(cfg, open(path, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
    return path


def fingerprint(ids) -> dict:
    ids = sorted(ids)
    return {"n": len(ids), "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}


def audit_fingerprints(manifests: Path) -> dict:
    speech = pd.read_csv(manifests / "speech_manifest.csv", keep_default_na=False)
    noise = pd.read_csv(manifests / "noise_manifest.csv", keep_default_na=False)
    eligible = speech["eligible_primary"].astype(str).str.lower().eq("true")
    got = {s: fingerprint(speech.loc[eligible & speech["official_split"].eq(s), "utt_id"])
           for s in ["train", "val", "test"]}
    got["noise_valid"] = fingerprint(noise.loc[noise["quality_status"].eq("valid"), "noise_id"])
    return got


def prepare_data(config_path: Path, data: Path) -> dict:
    """Download, audit and check the data. Raises SystemExit if anything differs from the laptop."""
    manifests = data / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for name in ["manual_review_decisions.csv", "noise_speech_check.csv"]:  # laptop review decisions
        shutil.copy(PROJECT_ROOT / "data" / "processed" / "manifests" / name, manifests / name)
    run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-speech")
    run(sys.executable, "-m", "src.data_loader", "--config", config_path, "download-noise")
    for folder, expected in [("indonesia_asr", SPEECH_COMMIT), ("ms_snsd", NOISE_COMMIT)]:
        info = json.load(open(data / folder / "DOWNLOAD_INFO.json"))
        if (info.get("resolved_commit") or info.get("commit")) != expected:
            raise SystemExit(f"{folder}: dataset version differs from the laptop")
    run(sys.executable, "-m", "src.data_loader", "--config", config_path, "build-manifests")
    run(sys.executable, "-m", "src.audio_validation", "--config", config_path, "--target", "all")

    got = audit_fingerprints(manifests)
    if got != EXPECTED:
        raise SystemExit(f"Audit result differs from the laptop:\n{got}")

    # the augmentation noise: valid noise_train files of the 6 evaluation categories
    noise = pd.read_csv(manifests / "noise_manifest.csv", keep_default_na=False)
    pool = noise[noise["noise_pool"].eq("noise_train") & noise["quality_status"].eq("valid")
                 & noise["noise_category"].isin(EVAL_CATEGORIES)]
    missing = [p for p in pool["noise_path"] if not (data / "ms_snsd" / p).exists()]
    if sorted(pool["noise_category"].unique()) != EVAL_CATEGORIES or missing:
        raise SystemExit(f"noise_train files missing (categories {sorted(pool['noise_category'].unique())}, "
                         f"{len(missing)} files missing)")
    return {"fingerprints": got, "noise_train_files": len(pool)}


def build_test_pairs(config_path: Path, data: Path) -> str:
    """Build conditions_test.csv and stop unless it is identical to the laptop file."""
    run(sys.executable, "-m", "src.noise_mixing", "--config", config_path, "build-pairs", "--split", "test")
    digest = hashlib.sha256((data / "manifests" / "conditions_test.csv").read_bytes()).hexdigest()
    if digest != CONDITIONS_TEST_SHA256:
        raise SystemExit(f"conditions_test.csv differs from the laptop: {digest}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", default="/kaggle/working")
    parser.add_argument("--data", default="/tmp/aol_dl_data")
    parser.add_argument("--checkpoint", default=None,
                        help="Path of the extension model's best.pt (not used for whisper_small)")
    parser.add_argument("--model", default=AUG_MODEL,
                        choices=[AUG_MODEL, "custom_cnn_bilstm_ctc_specaug", WHISPER_SMALL],
                        help="Extension model whose settings are set in the Kaggle config")
    parser.add_argument("--test-pairs", action="store_true", help="Also build and check conditions_test.csv")
    args = parser.parse_args()
    if args.model != WHISPER_SMALL and not args.checkpoint:
        parser.error(f"--checkpoint is required for {args.model}")
    t0 = time.time()
    work, data = Path(args.work), Path(args.data)
    work.mkdir(parents=True, exist_ok=True)
    config_path = write_config(data, work, args.checkpoint, args.model)
    info = prepare_data(config_path, data)
    if args.test_pairs:
        info["conditions_test_sha256"] = build_test_pairs(config_path, data)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout
    info.update({"code_commit": commit.strip(), "config": str(config_path),
                 "data_setup_minutes": round((time.time() - t0) / 60, 1)})
    json.dump(info, open(work / "DATA_INFO.json", "w"), indent=2)
    print(f"Data ready in {info['data_setup_minutes']} min: audit identical to the laptop, "
          f"{info['noise_train_files']} noise_train files.")


if __name__ == "__main__":
    main()
