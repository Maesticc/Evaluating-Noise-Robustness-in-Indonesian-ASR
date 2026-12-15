from src.kaggle_setup import write_config
from src.model_loader import ALL_MODEL_NAMES, MODEL_NAMES, WhisperModel, WhisperSmallModel
from src.utils import load_config


def test_whisper_small_is_an_extension_model():
    assert "whisper_small" in ALL_MODEL_NAMES
    assert "whisper_small" not in MODEL_NAMES  # the main study keeps Whisper Large-v3 only
    assert issubclass(WhisperSmallModel, WhisperModel) and WhisperSmallModel.name == "whisper_small"


def test_whisper_small_differs_from_large_only_in_checkpoint():
    models = load_config()["models"]
    large, small = models["whisper"], models["whisper_small"]
    assert large["checkpoint"] == "openai/whisper-large-v3"  # the final results stay on Large-v3
    assert small["checkpoint"] == "openai/whisper-small"
    same = ("language", "task", "num_beams", "max_new_tokens", "fp16")
    assert {k: small[k] for k in same} == {k: large[k] for k in same}


def test_whisper_small_matches_the_app():
    cfg = load_config()
    app = cfg["realtime"]["whisper"]
    assert (cfg["models"]["whisper_small"]["checkpoint"], cfg["models"]["whisper_small"]["revision"]) == \
        (app["checkpoint"], app["revision"])


def test_kaggle_config_for_whisper_small(tmp_path):
    import yaml

    path = write_config(tmp_path / "data", tmp_path, None, "whisper_small")
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    assert cfg["models"]["whisper_small"]["batch_size"] == 16
    assert cfg["models"]["whisper"]["checkpoint"] == "openai/whisper-large-v3"
    assert cfg["paths"]["predictions_dir"] == str(tmp_path / "predictions")
