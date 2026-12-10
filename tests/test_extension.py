import numpy as np
import pytest

from src.check_protected import read_manifest, verify, write_manifest
from src.generalization_gap import default_out, gap_table
from src.latency_benchmark import safe_label, summarize, time_calls


def test_gap_table_adds_difference_row():
    rows = [{"set": "train_eval", "n": 10, "wer": 1.0, "cer": 0.5, "ctc_loss": 0.01},
            {"set": "val", "n": 10, "wer": 3.0, "cer": 1.5, "ctc_loss": 0.05}]
    gap = gap_table(rows).set_index("set").loc["gap_val_minus_train"]
    assert gap["wer"] == pytest.approx(2.0) and gap["cer"] == pytest.approx(1.0)
    assert gap["ctc_loss"] == pytest.approx(0.04)


def test_gap_default_out_per_model():
    assert default_out() == "output/training/custom_cnn_bilstm_ctc/generalization_gap.csv"
    assert default_out("custom_cnn_bilstm_ctc_aug") == "output/training/custom_cnn_bilstm_ctc_aug/generalization_gap.csv"


def test_latency_helpers():
    assert safe_label("NVIDIA GeForce RTX 3050 Laptop GPU") == "nvidia-geforce-rtx-3050-laptop-gpu"
    stats = summarize([100.0, 200.0, 300.0], chunk_sec=2)
    assert stats["n"] == 3 and stats["median_ms"] == 200.0 and stats["rtf"] == pytest.approx(0.1)

    class Dummy:
        calls = 0

        def transcribe(self, waves):
            Dummy.calls += 1
            return [""]

    times = time_calls(Dummy(), [np.zeros(16000, np.float32)] * 5, "cpu", warmup=3)
    assert len(times) == 5 and Dummy.calls == 8  # warm-up calls are not timed


def test_check_protected_detects_changes(tmp_path, monkeypatch):
    import src.check_protected as cp

    monkeypatch.setattr(cp, "PROTECTED_DIRS", ("out/final",))
    monkeypatch.setattr(cp, "PROTECTED_FILES", ("out/best.pt",))
    (tmp_path / "out/final/sub").mkdir(parents=True)
    (tmp_path / "out/final/sub/a.csv").write_text("1")
    (tmp_path / "out/best.pt").write_bytes(b"w")
    monkeypatch.setattr(cp, "MANIFEST", "out/PROTECTED.txt")
    write_manifest(tmp_path)
    assert sorted(read_manifest(tmp_path / "out/PROTECTED.txt")) == ["out/best.pt", "out/final/sub/a.csv"]
    assert verify(tmp_path) == []
    (tmp_path / "out/final/sub/a.csv").write_text("2")
    (tmp_path / "out/best.pt").unlink()
    (tmp_path / "out/final/new.csv").write_text("x")
    assert verify(tmp_path) == ["MISSING  out/best.pt", "CHANGED  out/final/sub/a.csv", "ADDED    out/final/new.csv"]
