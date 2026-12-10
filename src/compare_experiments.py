"""Head-to-head of the two training experiments: E1 noise augmentation vs E2 SpecAugment (and the baseline).

Reads the final baseline predictions (tag `test`, read only), E1 (`test_aug`) and E2 (`test_specaug`).
Pairing, scoring and the paired bootstrap are the functions of src.compare_aug (same normalization, same
utterance rows, same bootstrap settings from the `evaluation` and `project` config blocks).

Writes:
    output/results/experiments/summary_by_condition.csv   WER/CER of baseline, E1 and E2 per condition
    output/results/experiments/e2_vs_e1_by_condition.csv  E2 - E1 (percentage points), paired 95 % CI
    output/plots/experiments/wer_vs_snr_experiments.png   WER per noise level, one line per model

Usage:
    python -m src.compare_experiments [--config PATH]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.compare_aug import (ALL_NOISY, AUG_MODEL, AUG_TAG, BASE_MODEL, BASE_TAG, by_condition,  # noqa: E402
                             paired_rows)
from src.evaluate import CONDITION_ORDER, PLOT_STYLE, plot_metric_vs_snr, save_figure  # noqa: E402
from src.utils import ensure_dir, get_logger, load_config, project_path, results_path, save_json  # noqa: E402

log = get_logger("compare_experiments")
SPEC_MODEL, SPEC_TAG = "custom_cnn_bilstm_ctc_specaug", "test_specaug"
OUT_NAME = "experiments"
# (column prefix, model, tag); the order is the column order of the summary
MODELS = [("baseline", BASE_MODEL, BASE_TAG), ("e1_noise_aug", AUG_MODEL, AUG_TAG), ("e2_specaug", SPEC_MODEL, SPEC_TAG)]
LABELS = {BASE_MODEL: "CNN-BiLSTM-CTC (baseline)", AUG_MODEL: "CNN-BiLSTM-CTC + noise aug (E1)",
          SPEC_MODEL: "CNN-BiLSTM-CTC + SpecAugment (E2)"}
LABEL_GAP = 0.06  # minimum distance between end-of-line labels, as a fraction of the y range


def load(cfg: dict) -> dict[str, pd.DataFrame]:
    pred_dir = project_path(cfg["paths"]["predictions_dir"])
    return {prefix: pd.read_csv(pred_dir / f"predictions_{tag}_{model}.csv", keep_default_na=False)
            for prefix, model, tag in MODELS}


def _conditions(merged: pd.DataFrame) -> list[str]:
    return [c for c in CONDITION_ORDER if c in set(merged["condition"])] + [ALL_NOISY]


def _rates(merged: pd.DataFrame, sfx: str) -> dict[str, dict[str, float]]:
    """WER and CER (%) per condition (and all noisy) of the `_<sfx>` columns of a paired table."""
    out = {}
    for cond in _conditions(merged):
        g = merged[merged["condition"] != "clean"] if cond == ALL_NOISY else merged[merged["condition"] == cond]
        out[cond] = {"wer": g[f"word_errors_{sfx}"].sum() / g[f"ref_words_{sfx}"].sum() * 100,
                     "cer": g[f"char_errors_{sfx}"].sum() / g[f"ref_chars_{sfx}"].sum() * 100,
                     "n_rows": len(g)}
    return out


def summary_table(base_e1: pd.DataFrame, e1_e2: pd.DataFrame) -> pd.DataFrame:
    """WER/CER of the three models per condition. base_e1 = paired_rows(base, E1), e1_e2 = paired_rows(E1, E2)."""
    if len(base_e1) != len(e1_e2):
        raise ValueError(f"Paired row counts differ: {len(base_e1)} (baseline/E1) vs {len(e1_e2)} (E1/E2)")
    rates = {"baseline": _rates(base_e1, "base"), "e1_noise_aug": _rates(base_e1, "aug"),
             "e2_specaug": _rates(e1_e2, "aug")}
    rows = []
    for cond in _conditions(base_e1):
        row = {"condition": cond, "n_rows": rates["baseline"][cond]["n_rows"]}
        for metric in ("wer", "cer"):
            for prefix, _, _ in MODELS:
                row[f"{metric}_{prefix}"] = rates[prefix][cond][metric]
        rows.append(row)
    return pd.DataFrame(rows)


def e2_vs_e1(e1_e2: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """compare_aug.by_condition on (E1, E2): delta = E2 - E1, with its column names made explicit."""
    table = by_condition(e1_e2, cfg)
    return table.rename(columns=lambda c: c.replace("_base", "_e1").replace("_aug", "_e2")
                        .replace("_delta", "_delta_e2_minus_e1"))


def long_format(summary: pd.DataFrame) -> pd.DataFrame:
    """Per model and condition, in the layout plot_metric_vs_snr expects."""
    rows = []
    for _, r in summary[summary["condition"] != ALL_NOISY].iterrows():
        for prefix, model, _ in MODELS:
            rows.append({"model": model, "condition": r["condition"], "wer": r[f"wer_{prefix}"],
                         "cer": r[f"cer_{prefix}"]})
    return pd.DataFrame(rows)


def compare(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = load(cfg)
    base_e1 = paired_rows(preds["baseline"], preds["e1_noise_aug"], cfg)
    e1_e2 = paired_rows(preds["e1_noise_aug"], preds["e2_specaug"], cfg)
    log.info("Paired rows: %d (%d utterances)", len(e1_e2), e1_e2["utt_id"].nunique())
    summary, delta = summary_table(base_e1, e1_e2), e2_vs_e1(e1_e2, cfg)

    res_dir = ensure_dir(results_path(cfg, OUT_NAME))
    summary.to_csv(res_dir / "summary_by_condition.csv", index=False)
    delta.to_csv(res_dir / "e2_vs_e1_by_condition.csv", index=False)
    save_json({"models": {prefix: f"predictions_{tag}_{model}.csv" for prefix, model, tag in MODELS},
               "n_rows": len(e1_e2), "n_utterances": int(e1_e2["utt_id"].nunique()),
               "bootstrap": {"resamples": cfg["evaluation"]["bootstrap_resamples"],
                             "level": cfg["evaluation"]["confidence_level"], "seed": cfg["project"]["seed"],
                             "unit": "utterance rows, paired (same draw for both models)"},
               "delta": "E2 (SpecAugment) - E1 (noise augmentation), percentage points"},
              res_dir / "comparison_info.json")

    plots_dir = ensure_dir(project_path(cfg["paths"]["plots_dir"]) / OUT_NAME)
    plt.rcParams.update(PLOT_STYLE)
    long = long_format(summary)
    order = [c for c in CONDITION_ORDER if c in set(long["condition"])]
    save_figure(plot_metric_vs_snr(long, order, "wer", labels=LABELS, label_gap=LABEL_GAP),
                plots_dir / "wer_vs_snr_experiments.png")
    log.info("Wrote %s and %s", res_dir, plots_dir)
    return summary, delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    summary, delta = compare(load_config(args.config))
    print(summary.round(2).to_string(index=False))
    print(delta.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
