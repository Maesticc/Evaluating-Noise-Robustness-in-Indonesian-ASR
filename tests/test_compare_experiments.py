"""E1 vs E2 head-to-head (src.compare_experiments) on synthetic predictions."""

import copy

import pandas as pd
import pytest

import src.compare_experiments as ce
from src.utils import load_config

CONDS = ["clean", "snr_20dB", "snr_10dB", "snr_5dB", "snr_0dB"]


def _preds(model: str, wrong_from: int) -> pd.DataFrame:
    """12 utterances x 5 conditions. Utterances >= wrong_from get one wrong word (of 4) in noisy conditions."""
    rows = []
    for u in range(12):
        for c in CONDS:
            ref = "satu dua tiga empat"
            hyp = "satu dua tiga lima" if (c != "clean" and u >= wrong_from) else ref
            rows.append({"model": model, "utt_id": f"u{u:02d}", "condition": c, "realization": 0,
                         "noise_category": "" if c == "clean" else ["Typing", "Munching"][u % 2],
                         "reference": ref, "hypothesis": hyp, "audio_sec": 1.0, "inference_sec": 0.1,
                         "failed": False})
    return pd.DataFrame(rows)


@pytest.fixture
def cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"].update({"predictions_dir": str(tmp_path / "pred"), "results_dir": str(tmp_path / "res"),
                         "plots_dir": str(tmp_path / "plots")})
    cfg["evaluation"]["bootstrap_resamples"] = 200
    pred = tmp_path / "pred"
    pred.mkdir()
    # baseline: all noisy utterances wrong (25 %), E1: half (12.5 %), E2: a quarter (6.25 %)
    for (_, model, tag), wrong_from in zip(ce.MODELS, (0, 6, 9)):
        _preds(model, wrong_from).to_csv(pred / f"predictions_{tag}_{model}.csv", index=False)
    return cfg


def test_summary_and_e2_minus_e1(cfg, tmp_path):
    summary, delta = ce.compare(cfg)
    s = summary.set_index("condition")
    assert s.loc["snr_0dB", ["wer_baseline", "wer_e1_noise_aug", "wer_e2_specaug"]].tolist() == \
        pytest.approx([25.0, 12.5, 6.25])
    assert s.loc["clean", "wer_e2_specaug"] == 0
    assert s.loc[ce.ALL_NOISY, "n_rows"] == 48

    d = delta.set_index("condition")
    assert d.loc["snr_0dB", "wer_e1"] == pytest.approx(12.5)
    assert d.loc["snr_0dB", "wer_e2"] == pytest.approx(6.25)
    assert d.loc["snr_0dB", "wer_delta_e2_minus_e1"] == pytest.approx(-6.25)  # E2 better -> negative
    lo, hi = d.loc["snr_0dB", ["wer_delta_e2_minus_e1_ci_low", "wer_delta_e2_minus_e1_ci_high"]]
    assert lo <= -6.25 <= hi
    assert d.loc["clean", "wer_delta_e2_minus_e1"] == 0

    assert (tmp_path / "res" / "experiments" / "summary_by_condition.csv").exists()
    assert (tmp_path / "res" / "experiments" / "e2_vs_e1_by_condition.csv").exists()
    assert (tmp_path / "plots" / "experiments" / "wer_vs_snr_experiments.png").exists()


def test_mismatched_rows_are_rejected(cfg, tmp_path):
    path = tmp_path / "pred" / f"predictions_{ce.SPEC_TAG}_{ce.SPEC_MODEL}.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Row sets differ"):
        ce.compare(cfg)
