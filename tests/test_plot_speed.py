import pandas as pd
import pytest

from src.plot_speed import load_all_rtfx, load_latency, load_test_rtfx, zoom_models


def test_zoom_models_drops_the_far_larger_values():
    models = ["base", "aug", "spec", "w2v", "whisper"]
    assert zoom_models(models, [34.2, 37.3, 30.3, 74.8, 8025.3]) == ["base", "aug", "spec", "w2v"]
    assert zoom_models(models, [1703.1, 1701.3, 1667.6, 86.5, 17.8]) == ["w2v", "whisper"]


def test_zoom_models_empty_when_values_are_close():
    assert zoom_models(["a", "b", "c"], [30.0, 37.0, 74.0]) == []


def latency_csv(tmp_path, models, chunk=2, device="cuda"):
    rows = [{"model": m, "device": device, "device_name": "GPU", "chunk_sec": chunk, "status": "ok",
             "median_ms": 10.0 * (i + 1)} for i, m in enumerate(models)]
    path = tmp_path / "latency.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_latency_picks_2s_cuda_rows_in_order(tmp_path):
    path = latency_csv(tmp_path, ["whisper", "wav2vec2", "base"])
    out = load_latency(path, ["base", "wav2vec2", "whisper"])
    assert out["model"].tolist() == ["base", "wav2vec2", "whisper"]
    assert out["median_ms"].tolist() == [30.0, 20.0, 10.0]


def test_load_latency_ignores_cpu_and_other_chunks(tmp_path):
    with pytest.raises(ValueError, match="whisper"):
        load_latency(latency_csv(tmp_path, ["whisper"], chunk=4), ["whisper"])
    with pytest.raises(ValueError, match="whisper"):
        load_latency(latency_csv(tmp_path, ["whisper"], device="cpu"), ["whisper"])


def rtfx_cfg(tmp_path, tables):
    """Config whose results_dir holds one rtfx.csv per tag: tables = {tag: [(model, rtfx, gpu), ...]}."""
    for tag, rows in tables.items():
        (tmp_path / tag).mkdir()
        pd.DataFrame(rows, columns=["model", "rtfx", "gpu"]).to_csv(tmp_path / tag / "rtfx.csv", index=False)
    return {"paths": {"results_dir": str(tmp_path)}}


def test_load_all_rtfx_follows_source_order(tmp_path):
    cfg = rtfx_cfg(tmp_path, {"test": [("base", 1703.1, "T4"), ("w2v", 86.5, "T4")], "test_aug": [("aug", 1701.3, "T4")]})
    out = load_all_rtfx(cfg, [("test", "base"), ("test_aug", "aug"), ("test", "w2v")])
    assert out["model"].tolist() == ["base", "aug", "w2v"]
    assert out["rtfx"].tolist() == [1703.1, 1701.3, 86.5]


def test_load_all_rtfx_rejects_mixed_gpus(tmp_path):
    cfg = rtfx_cfg(tmp_path, {"test": [("base", 1703.1, "T4")], "test_aug": [("aug", 900.0, "P100")]})
    with pytest.raises(ValueError, match="different GPUs"):
        load_all_rtfx(cfg, [("test", "base"), ("test_aug", "aug")])


def test_load_test_rtfx_keeps_values_and_order(tmp_path):
    path = tmp_path / "rtfx.csv"
    pd.DataFrame({"model": ["custom_cnn_bilstm_ctc", "wav2vec2", "whisper"], "rtfx": [1703.1, 86.5, 17.8],
                  "gpu": ["Tesla T4"] * 3, "batch_size": [16, 8, 16]}).to_csv(path, index=False)
    out = load_test_rtfx(path)
    assert out["model"].tolist() == ["custom_cnn_bilstm_ctc", "wav2vec2", "whisper"]
    assert out["rtfx"].tolist() == [1703.1, 86.5, 17.8]


def test_load_test_rtfx_reports_empty_value(tmp_path):
    path = tmp_path / "rtfx.csv"
    pd.DataFrame({"model": ["wav2vec2", "whisper"], "rtfx": [86.5, None], "gpu": ["Tesla T4"] * 2}).to_csv(path)
    with pytest.raises(ValueError, match="whisper"):
        load_test_rtfx(path)


def test_load_test_rtfx_reports_missing_column(tmp_path):
    path = tmp_path / "rtfx.csv"
    pd.DataFrame({"model": ["whisper"], "rtfx": [17.8]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="gpu"):
        load_test_rtfx(path)
