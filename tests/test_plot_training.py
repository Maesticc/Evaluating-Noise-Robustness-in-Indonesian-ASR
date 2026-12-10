import pandas as pd

from src.plot_training import best_epoch, plot_training, run_label


def _history(extra: bool) -> pd.DataFrame:
    h = pd.DataFrame({"epoch": [1, 2, 3, 4], "train_loss": [2.0, 1.0, 0.5, 0.4],
                      "val_wer": [0.9, 0.5, 0.3, 0.35], "val_cer": [0.4, 0.2, 0.1, 0.12],
                      "train_sec": [1.0] * 4, "epoch_sec": [1.0] * 4})
    if extra:
        h["val_loss"] = [2.1, 1.2, 0.8, 0.9]
        h["train_eval_wer"] = [0.8, 0.4, 0.2, 0.1]
        h["train_eval_cer"] = [0.3, 0.1, 0.05, 0.03]
        h["train_eval_loss"] = [1.9, 0.9, 0.4, 0.3]
    return h


def test_best_epoch_is_lowest_val_cer():
    assert best_epoch(_history(False)) == 3


def test_plot_training_writes_both_plots(tmp_path):
    for extra in (False, True):
        path = tmp_path / f"history_{extra}.csv"
        _history(extra).to_csv(path, index=False)
        out = tmp_path / f"plots_{extra}"
        assert plot_training(path, out) == 3
        assert (out / "loss.png").stat().st_size > 0 and (out / "metrics.png").stat().st_size > 0


def test_run_label_from_history_folder(tmp_path):
    assert run_label("output/training/custom_cnn_bilstm_ctc/history.csv") == "CNN-BiLSTM-CTC (baseline)"
    assert run_label("output/training/custom_cnn_bilstm_ctc_aug/history.csv") == "CNN-BiLSTM-CTC + noise aug (E1)"
    assert run_label("output/training/custom_cnn_bilstm_ctc_specaug/history.csv") == \
        "CNN-BiLSTM-CTC + SpecAugment (E2)"
    assert run_label(tmp_path / "other_run" / "history.csv") == "other_run"  # unknown folder: its own name
