import pandas as pd

from src.analysis import pairwise_differences
from src.epoch_tables import COLUMNS, full_table, summary_table
from src.model_comparison import training_from_history


def _history(n_epochs: int, best: int, extra: bool) -> pd.DataFrame:
    h = pd.DataFrame({"epoch": range(1, n_epochs + 1), "train_loss": 1.0, "val_wer": 0.5, "val_cer": 0.2,
                      "train_sec": 90.0, "epoch_sec": 100.0})
    h.loc[h["epoch"] == best, "val_cer"] = 0.012345
    h.loc[h["epoch"] == best - 1, "val_cer"] = 0.012349  # same value once rounded: best must use raw values
    if extra:  # columns that only the later runs record
        h["val_loss"], h["train_eval_wer"], h["train_eval_cer"] = 0.123456, 0.1, 0.05
    return h


def test_epoch_tables_read_every_model_folder(tmp_path):
    for name, n, best, extra in (("base", 12, 7, False), ("aug", 11, 11, True), ("specaug", 3, 2, True)):
        (tmp_path / name).mkdir()
        _history(n, best, extra).to_csv(tmp_path / name / "history.csv", index=False)
    (tmp_path / "no_history").mkdir()  # folders without history.csv are ignored

    full = full_table(tmp_path)
    assert list(full.columns) == COLUMNS + ["is_best"] and len(full) == 12 + 11 + 3
    assert list(full["model"].unique()) == ["aug", "base", "specaug"]
    base = full[full["model"] == "base"]
    assert base["val_loss"].isna().all() and base["train_eval_wer_pct"].isna().all()  # left empty
    aug = full[full["model"] == "aug"].iloc[0]
    assert aug["val_loss"] == 0.1235 and aug["val_wer_pct"] == 50 and aug["train_eval_cer_pct"] == 5

    summary = summary_table(full)
    epochs = {m: list(g["epoch"]) for m, g in summary.groupby("model")}
    assert epochs["base"] == [1, 5, 7, 10, 12]      # 1, every 5th, best (7), last (12)
    assert epochs["aug"] == [1, 5, 10, 11]           # best is the last epoch: listed once
    assert epochs["specaug"] == [1, 2, 3]
    best = summary[summary["is_best"]]
    assert dict(zip(best["model"], best["epoch"])) == {"base": 7, "aug": 11, "specaug": 2}
    assert best["val_cer_pct"].eq(1.23).all()


def test_training_from_history():
    info = training_from_history(_history(10, 4, False).assign(epoch_sec=1800.0), "with noise augmentation")
    assert info["training_time_h"] == 5.0
    assert info["training_note"].endswith("with noise augmentation (10 epochs, best epoch 4)")


def test_pairwise_differences_with_one_model_is_empty():
    scored = pd.DataFrame({"model": "m", "condition": "clean", "utt_id": ["a", "b"], "realization": 0,
                           "word_errors": [1, 0], "ref_words": [3, 2]})
    table = pairwise_differences(scored, {"evaluation": {"bootstrap_resamples": 10, "confidence_level": 0.95},
                                          "project": {"seed": 0}})
    assert table.empty and "better_model" in table.columns
