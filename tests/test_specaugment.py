"""SpecAugment run (train_custom_model --specaugment), model registration and the test_specaug comparison."""

import copy
import json

import pandas as pd
import pytest
import torch

import src.train_custom_model as tcm
from src.utils import load_config

SETTINGS = {"freq_masks": 2, "freq_width": 15, "time_masks": 2, "time_width": 40, "max_time_fraction": 0.2}
N_MELS = 80


def _batch(lengths=(300, 120, 37)):
    """Normalized-looking features (never exactly 0 in real frames) with zero padding, as LogMelFeatures gives."""
    frame_lengths = torch.tensor(lengths)
    feats = torch.zeros(len(lengths), N_MELS, max(lengths))
    values = torch.Generator().manual_seed(123)  # fixed values, so only the masks differ between calls
    for i, n in enumerate(lengths):
        feats[i, :, :n] = torch.rand(N_MELS, n, generator=values) + 0.5
    return feats, frame_lengths


def _masks(seed=0, lengths=(300, 120, 37)):
    feats, frame_lengths = _batch(lengths)
    out = tcm.spec_augment(feats, frame_lengths, SETTINGS, torch.Generator().manual_seed(seed))
    return feats, frame_lengths, out


def test_config_specaug_entry_matches_baseline():
    cfg = load_config()
    base, spec = cfg["models"]["custom_cnn_bilstm_ctc"], cfg["models"]["custom_cnn_bilstm_ctc_specaug"]
    assert spec["features"] == base["features"] and spec["architecture"] == base["architecture"]
    assert spec["checkpoint"] == "output/models/custom_cnn_bilstm_ctc_specaug/best.pt"
    assert spec["batch_size"] == base["batch_size"] == 16
    assert tcm.specaugment_settings(cfg) == SETTINGS


def test_masks_stay_inside_real_frames():
    for seed in range(20):
        feats, frame_lengths, out = _masks(seed)
        for i, n in enumerate(frame_lengths.tolist()):
            assert torch.equal(out[i, :, n:], feats[i, :, n:])  # padding untouched (still 0)
        assert torch.equal(out[out != 0], feats[out != 0])  # values are either kept or set to 0
    assert not torch.equal(out, feats)  # some masking happened
    assert torch.equal(feats, _batch()[0])  # the input is not changed in place


def test_mask_widths_are_within_limits():
    """Count fully masked Mel rows and frames per utterance: at most 2 masks of the allowed width each."""
    for seed in range(50):
        _, frame_lengths, out = _masks(seed)
        for i, n in enumerate(frame_lengths.tolist()):
            real = out[i, :, :n]
            masked_rows = int((real == 0).all(dim=1).sum())
            masked_frames = int((real == 0).all(dim=0).sum())
            assert masked_rows <= 2 * 15
            assert masked_frames <= 2 * min(40, int(0.2 * n))


def test_single_mask_width_follows_the_settings():
    settings = {**SETTINGS, "freq_masks": 1, "time_masks": 1}
    seen_freq, seen_time = set(), set()
    for seed in range(300):
        feats, frame_lengths = _batch((300,))
        out = tcm.spec_augment(feats, frame_lengths, settings, torch.Generator().manual_seed(seed))
        rows = (out[0] == 0).all(dim=1)
        frames = (out[0] == 0).all(dim=0)
        seen_freq.add(int(rows.sum()))
        seen_time.add(int(frames.sum()))
    assert seen_freq == set(range(16))  # widths 0..15
    assert seen_time == set(range(41))  # widths 0..40 (20 % of 300 frames = 60, so 40 is the limit)
    short = set()
    for seed in range(300):
        feats, frame_lengths = _batch((50,))
        out = tcm.spec_augment(feats, frame_lengths, settings, torch.Generator().manual_seed(seed))
        short.add(int((out[0] == 0).all(dim=0).sum()))
    assert max(short) == 10  # 20 % of 50 frames


def test_same_generator_seed_gives_same_masks():
    assert torch.equal(_masks(7)[2], _masks(7)[2])
    assert not torch.equal(_masks(7)[2], _masks(8)[2])


# ---- training runs (tiny model on CPU, fake audio) ----

def _rows(n: int) -> pd.DataFrame:
    return pd.DataFrame({"audio_path": [f"spk/utt_{i}.wav" for i in range(n)],
                         "transcript": ["ab ba"] * n, "duration_sec": [1.5] * n})


def _speech(path: str):
    import numpy as np

    from src.utils import stable_seed
    rng = np.random.default_rng(stable_seed(path))
    return (0.1 * rng.standard_normal(16000)).astype("float32")


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["inference"]["device"] = "cpu"
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["models"]["custom_cnn_bilstm_ctc"]["training"]["amp"] = False
    cfg["models"]["custom_cnn_bilstm_ctc"]["training"]["num_workers"] = 0
    for name in ("custom_cnn_bilstm_ctc", "custom_cnn_bilstm_ctc_specaug"):
        cfg["models"][name]["architecture"] = {"cnn_channels": [4, 4], "lstm_hidden": 8, "lstm_layers": 1,
                                               "dropout": 0.0}
    monkeypatch.setattr(tcm, "load_speech", lambda cfg, p: _speech(p))
    monkeypatch.setattr(tcm, "training_frames", lambda cfg: (_rows(6), _rows(3)))
    monkeypatch.setattr(tcm, "environment_info", lambda: {})
    return cfg


def _train(cfg, out, **flags):
    tcm.train(cfg, max_epochs=2, out_dir=out, train_eval_utt=2, **flags)
    return torch.load(out / "best.pt", map_location="cpu", weights_only=False)


def test_specaugment_run_records_settings_and_masks_training_only(cfg, tmp_path, monkeypatch):
    calls = []
    real = tcm.spec_augment

    def recording(feats, frame_lengths, settings, generator):
        calls.append(feats.shape[0])
        return real(feats, frame_lengths, settings, generator)

    monkeypatch.setattr(tcm, "spec_augment", recording)
    out = tmp_path / "spec"
    ckpt = _train(cfg, out, specaugment=True)
    assert sum(calls) == 2 * 6  # every training utterance, every epoch; val and train-eval never
    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["model_name"] == "custom_cnn_bilstm_ctc_specaug" and summary["specaugment"] == SETTINGS
    assert "augmentation" not in summary
    assert ckpt["specaugment"] == SETTINGS and ckpt["model_name"] == "custom_cnn_bilstm_ctc_specaug"
    state = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert state["settings"]["specaugment"] == SETTINGS
    history = pd.read_csv(out / "history.csv")
    assert {"val_loss", "train_eval_wer", "train_eval_cer", "train_eval_loss"} <= set(history.columns)


def test_without_specaugment_nothing_changes(cfg, tmp_path, monkeypatch):
    def never(*args):
        raise AssertionError("spec_augment must not run without --specaugment")

    monkeypatch.setattr(tcm, "spec_augment", never)
    base = _train(cfg, tmp_path / "base")
    summary = json.loads((tmp_path / "base" / "training_summary.json").read_text(encoding="utf-8"))
    assert "specaugment" not in summary and "model_name" not in summary and "specaugment" not in base
    state = torch.load(tmp_path / "base" / "last.pt", map_location="cpu", weights_only=False)
    assert set(state["settings"]) == {"epochs", "n_train", "vocab"}

    # the --specaugment path with masks switched off trains exactly the same weights as the baseline path
    monkeypatch.setattr(tcm, "spec_augment", lambda feats, *args: feats)
    same = _train(cfg, tmp_path / "spec_off", specaugment=True)
    for key, value in base["state_dict"].items():
        assert torch.equal(value, same["state_dict"][key]), key


def test_augment_and_specaugment_together_raise(cfg, tmp_path):
    with pytest.raises(ValueError, match="cannot be combined"):
        tcm.train(cfg, max_epochs=1, out_dir=tmp_path / "both", augment=True, specaugment=True)
    assert not (tmp_path / "both").exists()


def test_cli_rejects_both_flags(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["train_custom_model", "--augment", "--specaugment"])
    with pytest.raises(SystemExit):
        tcm.main()


def test_specaug_model_is_registered_but_not_in_study_defaults():
    from src.evaluate import MODEL_COLORS, MODEL_LABELS
    from src.model_loader import ALL_MODEL_NAMES, MODEL_NAMES, CustomModel, CustomSpecAugModel

    assert MODEL_NAMES == ("custom_cnn_bilstm_ctc", "wav2vec2", "whisper_small")
    assert "custom_cnn_bilstm_ctc_specaug" in ALL_MODEL_NAMES
    assert issubclass(CustomSpecAugModel, CustomModel) and CustomSpecAugModel.name == "custom_cnn_bilstm_ctc_specaug"
    assert MODEL_LABELS["custom_cnn_bilstm_ctc_specaug"] == "CNN-BiLSTM-CTC + SpecAugment"
    assert len(set(MODEL_COLORS.values())) == len(MODEL_COLORS)
    assert tcm.default_out_dir(load_config(), tcm.SPECAUG_MODEL).name == "custom_cnn_bilstm_ctc_specaug"


def test_kaggle_config_sets_the_specaug_checkpoint(tmp_path):
    import yaml

    from src.kaggle_setup import write_config

    (tmp_path / "work").mkdir()
    path = write_config(tmp_path / "data", tmp_path / "work", "/kaggle/x/best.pt", "custom_cnn_bilstm_ctc_specaug")
    new, old = yaml.safe_load(open(path, encoding="utf-8")), load_config()
    assert new["models"]["custom_cnn_bilstm_ctc_specaug"]["checkpoint"] == "/kaggle/x/best.pt"
    assert new["models"]["custom_cnn_bilstm_ctc_aug"]["checkpoint"] == old["models"]["custom_cnn_bilstm_ctc_aug"]["checkpoint"]
    assert new["specaugment"] == old["specaugment"]
