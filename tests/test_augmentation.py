"""Noise-augmentation run (train_custom_model --augment), model registration and the test_aug tag."""

import copy
import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

import src.train_custom_model as tcm
from src.custom_cnn_bilstm_ctc import CharVocab
from src.noise_mixing import active_speech_mask, power, snr_db
from src.utils import FinalResultsError, load_config, stable_seed

SR = 16000
CATEGORIES = ["AirConditioner", "CopyMachine", "Munching", "ShuttingDoor", "Typing", "VacuumCleaner"]


def _speech(path: str) -> np.ndarray:
    """Deterministic speech-like signal (tone bursts with pauses), different per file."""
    rng = np.random.default_rng(stable_seed(path))
    t = np.arange(int(1.5 * SR)) / SR
    wave = 0.3 * np.sin(2 * np.pi * (150 + rng.integers(100)) * t) * (np.sin(2 * np.pi * 2 * t) > 0)
    return wave.astype(np.float32)


def _noise(path: str) -> np.ndarray:
    rng = np.random.default_rng(int(path.split("_")[-1].split(".")[0]))
    n = SR if path.endswith("0.wav") else 3 * SR  # some files shorter than the speech (tiled)
    return (0.1 * rng.standard_normal(n)).astype(np.float32)


def _noise_frame() -> pd.DataFrame:
    rows = [{"noise_id": f"{c}_{k}", "noise_category": c, "noise_path": f"noise_train/{c}_{k}.wav"}
            for c in CATEGORIES for k in range(2)]
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(monkeypatch):
    cfg = copy.deepcopy(load_config())
    monkeypatch.setattr(tcm, "load_speech", lambda cfg, p: _speech(p))
    monkeypatch.setattr(tcm, "load_noise", lambda cfg, p: _noise(p))
    monkeypatch.setattr(tcm, "pairing_noise", lambda cfg, split: _noise_frame())
    return cfg


def _rows(n: int) -> pd.DataFrame:
    return pd.DataFrame({"audio_path": [f"spk/utt_{i}.wav" for i in range(n)],
                         "transcript": ["ab ba"] * n, "duration_sec": [1.5] * n})


def _dataset(cfg, n=200):
    return tcm.AugmentedSpeechDataset(cfg, _rows(n), CharVocab(list("ab ")))


def test_config_aug_entry_matches_baseline():
    cfg = load_config()
    base, aug = cfg["models"]["custom_cnn_bilstm_ctc"], cfg["models"]["custom_cnn_bilstm_ctc_aug"]
    assert aug["features"] == base["features"] and aug["architecture"] == base["architecture"]
    assert aug["checkpoint"] != base["checkpoint"] and aug["batch_size"] == base["batch_size"] == 16
    assert cfg["augmentation"] == {"p_noise": 0.5, "snr_min_db": 0.0, "snr_max_db": 20.0, "noise_pool": "noise_train"}


def test_same_seed_epoch_index_gives_identical_waveform(cfg):
    a, b = _dataset(cfg), _dataset(cfg)
    a.epoch = b.epoch = 3
    for i in range(20):
        assert np.array_equal(a[i][0], b[i][0])


def test_other_epoch_gives_other_waveform(cfg):
    ds = _dataset(cfg)
    ds.epoch = 1
    first = [ds[i][0].copy() for i in range(40)]
    ds.epoch = 2
    second = [ds[i][0] for i in range(40)]
    assert sum(not np.array_equal(x, y) for x, y in zip(first, second)) > 10


def test_about_half_of_items_are_noisy_and_snr_in_range(cfg):
    ds = _dataset(cfg)
    ds.epoch = 1
    infos = [ds.augment(_speech(f"spk/utt_{i}.wav"), i)[1] for i in range(200)]
    noisy = [x for x in infos if x is not None]
    assert 80 <= len(noisy) <= 120  # p = 0.5 over 200 items
    for info in noisy:
        assert 0.0 <= info["target_snr_db"] <= 20.0
        assert -0.1 <= info["achieved_snr_db"] <= 20.1
        assert not info["residual_clipping"]


def test_mixture_snr_is_measured_on_active_speech(cfg):
    ds = _dataset(cfg)
    ds.epoch = 5
    speech = _speech("spk/utt_7.wav")
    for i in range(50):
        mixed, info = ds.augment(speech, i)
        if info is None:
            assert mixed is speech  # clean items are returned untouched
            continue
        m = cfg["mixing"]
        mask = active_speech_mask(speech, SR, m["active_frame_ms"], m["active_hop_ms"], m["active_threshold_db"])
        gain = info["output_gain"]
        achieved = snr_db(power(speech * gain, mask), power(mixed - speech * gain))
        assert abs(achieved - info["target_snr_db"]) < 0.1
        break


def test_p_noise_zero_keeps_audio_clean(cfg):
    cfg["augmentation"]["p_noise"] = 0.0
    ds = _dataset(cfg, 20)
    for i in range(20):
        assert np.array_equal(ds[i][0], _speech(f"spk/utt_{i}.wav"))


def test_noise_is_preloaded_once(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(tcm, "load_noise", lambda cfg, p: calls.append(p) or _noise(p))
    ds = _dataset(cfg, 30)
    n_loaded = len(calls)
    assert n_loaded == len(_noise_frame())
    for i in range(30):
        ds[i]
    assert len(calls) == n_loaded


class _RecordingLoader(torch.utils.data.DataLoader):
    made = []

    def __init__(self, dataset, *args, **kwargs):
        kwargs["num_workers"] = 0
        _RecordingLoader.made.append((type(dataset), getattr(dataset, "epoch", None)))
        super().__init__(dataset, *args, **kwargs)


def _tiny_train(cfg, tmp_path, monkeypatch, augment):
    cfg["inference"]["device"] = "cpu"
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["models"]["custom_cnn_bilstm_ctc"]["training"]["amp"] = False
    for name in ("custom_cnn_bilstm_ctc", "custom_cnn_bilstm_ctc_aug"):
        cfg["models"][name]["architecture"] = {"cnn_channels": [4, 4], "lstm_hidden": 8, "lstm_layers": 1,
                                               "dropout": 0.0}
    monkeypatch.setattr(tcm, "training_frames", lambda cfg: (_rows(6), _rows(3)))
    monkeypatch.setattr(tcm, "environment_info", lambda: {})
    _RecordingLoader.made = []
    monkeypatch.setattr(tcm, "DataLoader", _RecordingLoader)
    out = tmp_path / ("aug" if augment else "base")
    tcm.train(cfg, max_epochs=2, out_dir=out, train_eval_utt=2, augment=augment)
    return out


def test_augment_run_keeps_eval_subsets_clean_and_records_settings(cfg, tmp_path, monkeypatch):
    out = _tiny_train(cfg, tmp_path, monkeypatch, augment=True)
    kinds = _RecordingLoader.made
    # val and train-eval loaders: plain (clean) datasets; one training loader per epoch with the epoch set
    assert kinds[0][0] is tcm.SpeechDataset and kinds[1][0] is tcm.SpeechDataset
    assert [k for k in kinds[2:]] == [(tcm.AugmentedSpeechDataset, 1), (tcm.AugmentedSpeechDataset, 2)]
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["model_name"] == "custom_cnn_bilstm_ctc_aug"
    assert summary["augmentation"]["p_noise"] == 0.5 and summary["augmentation"]["categories"] == CATEGORIES
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["augmentation"] == summary["augmentation"]
    state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert state["settings"]["augmentation"] == summary["augmentation"]


def test_without_augment_nothing_changes(cfg, tmp_path, monkeypatch):
    out = _tiny_train(cfg, tmp_path, monkeypatch, augment=False)
    assert {k[0] for k in _RecordingLoader.made} == {tcm.SpeechDataset}
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert "augmentation" not in summary and "model_name" not in summary
    state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert set(state["settings"]) == {"epochs", "n_train", "vocab"}
    assert "augmentation" not in torch.load(out / "best.pt", map_location="cpu", weights_only=False)


def test_default_out_dir_for_augment():
    cfg = load_config()
    assert tcm.default_out_dir(cfg, tcm.AUG_MODEL).name == "custom_cnn_bilstm_ctc_aug"
    assert tcm.default_out_dir(cfg).name == "custom_cnn_bilstm_ctc"


def test_aug_model_is_registered_but_not_in_study_defaults():
    from src.evaluate import MODEL_COLORS, MODEL_LABELS
    from src.model_loader import ALL_MODEL_NAMES, MODEL_NAMES, CustomAugModel, CustomModel

    assert MODEL_NAMES == ("custom_cnn_bilstm_ctc", "wav2vec2", "whisper_small")
    assert "custom_cnn_bilstm_ctc_aug" in ALL_MODEL_NAMES
    assert issubclass(CustomAugModel, CustomModel) and CustomAugModel.name == "custom_cnn_bilstm_ctc_aug"
    assert MODEL_LABELS["custom_cnn_bilstm_ctc_aug"] == "CNN-BiLSTM-CTC + noise aug"
    assert len(set(MODEL_COLORS.values())) == len(MODEL_COLORS)


def test_inference_output_tag():
    from src.inference import output_tag

    assert output_tag("test", suffix="aug") == "test_aug"
    assert output_tag("test", pilot=True, suffix="aug") == "test_pilot_aug"
    assert output_tag("test") == "test"
    with pytest.raises(ValueError):
        output_tag("test", suffix="../x")


def test_inference_tag_suffix_passes_guard_but_plain_test_is_refused(monkeypatch):
    import src.inference as inf

    monkeypatch.setattr(sys, "argv", ["inference", "--split", "test"])
    monkeypatch.setattr(inf, "load_config", lambda *a: (_ for _ in ()).throw(AssertionError("loaded")))
    with pytest.raises(FinalResultsError):
        inf.main()
    monkeypatch.setattr(sys, "argv", ["inference", "--split", "test", "--tag-suffix", "aug",
                                      "--models", "custom_cnn_bilstm_ctc_aug"])
    with pytest.raises(AssertionError, match="loaded"):  # passed the guard, stopped at config loading
        inf.main()


def test_kaggle_config_changes_only_paths_and_checkpoint(tmp_path):
    import yaml

    from src.kaggle_setup import write_config

    (tmp_path / "work").mkdir()
    path = write_config(tmp_path / "data", tmp_path / "work", "/kaggle/x/best.pt")
    new, old = yaml.safe_load(open(path, encoding="utf-8")), load_config()
    assert new["models"]["custom_cnn_bilstm_ctc_aug"]["checkpoint"] == "/kaggle/x/best.pt"
    assert new["models"]["custom_cnn_bilstm_ctc"]["training"]["num_workers"] == 4
    assert new["augmentation"] == old["augmentation"] and new["mixing"] == old["mixing"]
    for key in ("features", "architecture"):
        assert new["models"]["custom_cnn_bilstm_ctc_aug"][key] == old["models"]["custom_cnn_bilstm_ctc"][key]
    assert new["paths"]["noise_root"] == str(tmp_path / "data" / "ms_snsd")


def test_silent_noise_stretches_are_never_used(cfg, monkeypatch):
    """A noise file with a long run of digital silence (like noise_train/Munching_1.wav) must not crash mixing."""
    def noise_with_silence(cfg, path):
        x = _noise(path)
        x[: x.size * 9 // 10] = 0.0  # 90 % digital silence
        return x

    monkeypatch.setattr(tcm, "load_noise", noise_with_silence)
    ds = _dataset(cfg, 300)
    ds.epoch = 1
    short = np.ones(SR // 4, dtype=np.float32) * 0.1  # short item: many crops fall inside the silence
    noisy = [ds.augment(short, i)[1] for i in range(300)]
    assert any(x is not None for x in noisy)
    for info in noisy:
        if info is not None:
            assert abs(info["achieved_snr_db"] - info["target_snr_db"]) < 0.1
