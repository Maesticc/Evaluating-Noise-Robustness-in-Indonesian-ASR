"""Paired comparison of the augmented model with the baseline (src.compare_aug) on synthetic predictions."""

import copy

import numpy as np
import pandas as pd
import pytest

import src.compare_aug as ca
from src.utils import load_config

CONDS = ["clean", "snr_20dB", "snr_10dB", "snr_5dB", "snr_0dB"]


def _preds(model: str, wrong_from: int) -> pd.DataFrame:
    """12 utterances x 5 conditions. Utterances >= wrong_from get one wrong word in noisy conditions."""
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
    return cfg


def test_pairing_check_rejects_mismatches():
    base, aug = _preds(ca.BASE_MODEL, 0), _preds(ca.AUG_MODEL, 6)
    ca.check_pairing(base, aug)
    with pytest.raises(ValueError, match="Row sets differ"):
        ca.check_pairing(base, aug.iloc[1:])
    other = aug.copy()
    other.loc[3, "reference"] = "lain"
    with pytest.raises(ValueError, match="different references"):
        ca.check_pairing(base, other)
    with pytest.raises(ValueError, match="duplicate"):
        ca.check_pairing(pd.concat([base, base.iloc[:1]]), aug)


def test_deltas_and_paired_ci(cfg):
    merged = ca.paired_rows(_preds(ca.BASE_MODEL, 0), _preds(ca.AUG_MODEL, 6), cfg)
    table = ca.by_condition(merged, cfg).set_index("condition")
    assert table.loc["clean", "wer_base"] == 0 and table.loc["clean", "wer_delta"] == 0
    # baseline: every noisy utterance 1/4 words wrong -> 25 %; aug: half of them -> 12.5 %
    assert table.loc["snr_0dB", "wer_base"] == pytest.approx(25.0)
    assert table.loc["snr_0dB", "wer_aug"] == pytest.approx(12.5)
    assert table.loc["snr_0dB", "wer_delta"] == pytest.approx(-12.5)
    lo, hi = table.loc["snr_0dB", ["wer_delta_ci_low", "wer_delta_ci_high"]]
    assert lo <= -12.5 <= hi and hi < 0
    assert bool(table.loc["snr_0dB", "wer_delta_significant"])
    assert ca.ALL_NOISY in table.index


def test_paired_bootstrap_of_identical_models_is_zero():
    err = np.array([1, 0, 2, 1, 0], float)
    n = np.array([4, 4, 5, 3, 4], float)
    assert ca.paired_bootstrap_delta(err, err, n, 100, 0.95, 0) == (0.0, 0.0)


def test_compare_writes_tables_and_plots(cfg, tmp_path):
    (tmp_path / "pred").mkdir()
    _preds(ca.BASE_MODEL, 0).to_csv(tmp_path / "pred" / "predictions_test_custom_cnn_bilstm_ctc.csv", index=False)
    _preds(ca.AUG_MODEL, 6).to_csv(tmp_path / "pred" / "predictions_test_aug_custom_cnn_bilstm_ctc_aug.csv",
                                   index=False)
    cond, cat = ca.compare(cfg)
    assert (tmp_path / "res" / "test_aug" / "comparison_by_condition.csv").exists()
    assert (tmp_path / "res" / "test_aug" / "comparison_by_noise_category.csv").exists()
    for name in ("wer_vs_snr_aug.png", "cer_vs_snr_aug.png", "wer_delta_by_noise_category.png"):
        assert (tmp_path / "plots" / "test_aug" / name).exists()
    assert set(cat["noise_category"]) == {"Typing", "Munching"}
    assert len(cond) == len(CONDS) + 1


def test_failed_rows_are_dropped_for_both_models(cfg):
    aug = _preds(ca.AUG_MODEL, 6)
    aug.loc[aug["condition"] == "snr_0dB", "failed"] = True
    merged = ca.paired_rows(_preds(ca.BASE_MODEL, 0), aug, cfg)
    assert "snr_0dB" not in set(merged["condition"])


def test_compare_specaug_model_with_its_own_tag(cfg, tmp_path):
    spec = "custom_cnn_bilstm_ctc_specaug"
    (tmp_path / "pred").mkdir()
    _preds(ca.BASE_MODEL, 0).to_csv(tmp_path / "pred" / "predictions_test_custom_cnn_bilstm_ctc.csv", index=False)
    _preds(spec, 6).to_csv(tmp_path / "pred" / f"predictions_test_specaug_{spec}.csv", index=False)
    cond, _ = ca.compare(cfg, model=spec, tag="test_specaug")
    assert (tmp_path / "res" / "test_specaug" / "comparison_by_condition.csv").exists()
    for name in ("wer_vs_snr_specaug.png", "cer_vs_snr_specaug.png", "wer_delta_by_noise_category.png"):
        assert (tmp_path / "plots" / "test_specaug" / name).exists()
    assert not (tmp_path / "res" / "test_aug").exists()
    assert cond.set_index("condition").loc["snr_0dB", "wer_delta"] == pytest.approx(-12.5)
    assert set(ca.long_format(cond, spec)["model"]) == {ca.BASE_MODEL, spec}
