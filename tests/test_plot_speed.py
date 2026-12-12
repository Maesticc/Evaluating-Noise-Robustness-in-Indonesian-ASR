import pandas as pd
import pytest

from src.plot_speed import LATENCY_MODELS, load_latency


def latency_csv(tmp_path, models, chunk=2, device="cuda"):
    rows = [{"model": m, "device": device, "device_name": "GPU", "dtype": "torch.float32", "chunk_sec": chunk,
             "status": "ok", "median_ms": 10.0 * (i + 1)} for i, m in enumerate(models)]
    path = tmp_path / "latency.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_latency_picks_2s_cuda_rows_in_order(tmp_path):
    path = latency_csv(tmp_path, list(reversed(LATENCY_MODELS)))
    out = load_latency(path)
    assert out["model"].tolist() == LATENCY_MODELS
    assert out["median_ms"].tolist() == [30.0, 20.0, 10.0]


def test_load_latency_reports_missing_model(tmp_path):
    path = latency_csv(tmp_path, LATENCY_MODELS[:2])
    with pytest.raises(ValueError, match="whisper"):
        load_latency(path)


def test_load_latency_ignores_cpu_and_other_chunks(tmp_path):
    path = latency_csv(tmp_path, LATENCY_MODELS, chunk=4)
    with pytest.raises(ValueError):
        load_latency(path)
