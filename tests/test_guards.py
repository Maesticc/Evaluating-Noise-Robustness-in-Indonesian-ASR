import sys

import pytest

from src import evaluate as evaluate_mod
from src import inference as inference_mod
from src.train_custom_model import check_out_dir, default_out_dir
from src.utils import FinalResultsError, guard_final_tag, load_config, project_path


def test_guard_final_tag():
    with pytest.raises(FinalResultsError, match="--allow-final-overwrite"):
        guard_final_tag("test")
    guard_final_tag("test", allow_overwrite=True)
    for tag in ("test_pilot", "test_pilot_limit5", "val_smoke"):
        guard_final_tag(tag)


def _fail(*args, **kwargs):
    raise AssertionError("work started although the tag is final")


def test_evaluate_refuses_final_tag_before_computing(monkeypatch):
    monkeypatch.setattr(evaluate_mod, "evaluate", _fail)
    monkeypatch.setattr(evaluate_mod, "load_config", _fail)
    monkeypatch.setattr(sys, "argv", ["evaluate"])
    with pytest.raises(FinalResultsError):
        evaluate_mod.main()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--tag", "test"])
    with pytest.raises(FinalResultsError):
        evaluate_mod.main()


def test_evaluate_allows_final_tag_with_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_mod, "load_config", lambda path=None: {})
    monkeypatch.setattr(evaluate_mod, "evaluate", lambda cfg, tag, models: calls.append(tag))
    monkeypatch.setattr(sys, "argv", ["evaluate", "--allow-final-overwrite"])
    evaluate_mod.main()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--pilot"])
    evaluate_mod.main()
    assert calls == ["test", "test_pilot"]


def test_inference_refuses_final_tag_before_loading(monkeypatch):
    monkeypatch.setattr(inference_mod, "load_config", _fail)
    monkeypatch.setattr(inference_mod, "run_model", _fail)
    monkeypatch.setattr(sys, "argv", ["inference"])
    with pytest.raises(FinalResultsError):
        inference_mod.main()
    monkeypatch.setattr(sys, "argv", ["inference", "--split", "test", "--models", "whisper"])
    with pytest.raises(FinalResultsError):
        inference_mod.main()


def test_train_refuses_to_overwrite_best(tmp_path):
    check_out_dir(tmp_path, resume=False)  # empty folder: allowed
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="--out-dir.*--resume"):
        check_out_dir(tmp_path, resume=False)
    check_out_dir(tmp_path, resume=True)  # continuing the run there is allowed


def test_default_out_dir_is_the_baseline_folder():
    cfg = load_config()
    assert default_out_dir(cfg) == project_path("output/models/custom_cnn_bilstm_ctc")
