"""All-model comparison (src.plot_all_models) on synthetic summary tables, and the end-label spacing helper."""

import copy

import pandas as pd
import pytest

import src.plot_all_models as pam
from src.evaluate import CONDITION_ORDER, spread_labels
from src.utils import load_config


def _summary(models: dict[str, float]) -> pd.DataFrame:
    """Summary rows: WER = start + 10 per condition step, CER = WER / 3, CI = +-1."""
    rows = []
    for model, start in models.items():
        for i, cond in enumerate(CONDITION_ORDER):
            wer = start + 10 * i
            rows.append({"model": model, "condition": cond, "n_rows": 10, "wer": wer, "cer": wer / 3,
                         "wer_ci_low": wer - 1, "wer_ci_high": wer + 1, "cer_ci_low": wer / 3 - 1,
                         "cer_ci_high": wer / 3 + 1})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update({"results_dir": str(tmp_path / "res"), "plots_dir": str(tmp_path / "plots")})
    tables = {"test": {"custom_cnn_bilstm_ctc": 6.0, "wav2vec2": 31.0, "whisper_small": 4.8},
              "test_aug": {"custom_cnn_bilstm_ctc_aug": 3.9}, "test_specaug": {"custom_cnn_bilstm_ctc_specaug": 1.7}}
    for tag, models in tables.items():
        (tmp_path / "res" / tag).mkdir(parents=True)
        _summary(models).to_csv(tmp_path / "res" / tag / "summary_by_model_condition.csv", index=False)
    return cfg


def test_all_models_table_and_plots(cfg, tmp_path):
    table = pam.plot_all_models(cfg)
    assert len(table) == 5 * len(CONDITION_ORDER)
    assert list(table.columns[:3]) == ["model", "label", "condition"]
    assert table["label"].notna().all()
    assert "whisper" not in set(table["model"])  # the comparison uses Whisper-small, not Large-v3
    # values are copied unchanged from the summary tables
    whisper = table[table["model"] == "whisper_small"].set_index("condition")
    assert whisper.loc["clean", "wer"] == pytest.approx(4.8) and whisper.loc["snr_0dB", "wer"] == pytest.approx(44.8)
    assert whisper.loc["clean", "wer_ci_low"] == pytest.approx(3.8)
    saved = pd.read_csv(tmp_path / "res" / "comparison" / "all_models_by_condition.csv")
    assert len(saved) == len(table)
    for metric in ("wer", "cer"):
        assert (tmp_path / "plots" / "comparison" / f"{metric}_vs_snr_all_models.png").stat().st_size > 0


def test_missing_condition_is_an_error(cfg, tmp_path):
    path = tmp_path / "res" / "test_aug" / "summary_by_model_condition.csv"
    t = pd.read_csv(path)
    t[t["condition"] != "snr_0dB"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="custom_cnn_bilstm_ctc_aug"):
        pam.load_summaries(cfg)


def test_spread_labels_keeps_order_and_gap():
    values = [78.3, 12.4, 73.6, 61.8, 21.9]
    pos = spread_labels(values, 6.0)
    ranked = sorted(pos)
    assert all(b - a >= 6.0 - 1e-9 for a, b in zip(ranked, ranked[1:]))
    assert sorted(range(5), key=lambda i: pos[i]) == sorted(range(5), key=lambda i: values[i])
    assert spread_labels([10.0, 50.0], 5.0) == [10.0, 50.0]  # far apart: unchanged
