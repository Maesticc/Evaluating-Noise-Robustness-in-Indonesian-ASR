"""WER and CER per noise level of all six models in one plot: baseline, E1, E2, Wav2Vec2, Whisper Large-v3 and
Whisper-small (the app's Whisper).

Reads the existing summary tables (no rescoring):
    output/results/test/summary_by_model_condition.csv          baseline, Wav2Vec2, Whisper (final, read only)
    output/results/test_aug/summary_by_model_condition.csv      E1 noise augmentation
    output/results/test_specaug/summary_by_model_condition.csv  E2 SpecAugment
    output/results/test_whisper_small/summary_by_model_condition.csv  Whisper-small

Writes:
    output/results/comparison/all_models_by_condition.csv  model, label, condition, WER/CER (%) and their 95 % CI
    output/plots/comparison/wer_vs_snr_all_models.png
    output/plots/comparison/cer_vs_snr_all_models.png

Usage:
    python -m src.plot_all_models [--config PATH]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import CONDITION_ORDER, PLOT_STYLE, plot_metric_vs_snr, save_figure  # noqa: E402
from src.utils import ensure_dir, get_logger, load_config, project_path, results_path  # noqa: E402

log = get_logger("plot_all_models")
OUT_NAME = "comparison"
# (tag, model); the order of the tables is the order of the rows in the output CSV
SOURCES = [("test", "custom_cnn_bilstm_ctc"), ("test_aug", "custom_cnn_bilstm_ctc_aug"),
           ("test_specaug", "custom_cnn_bilstm_ctc_specaug"), ("test", "wav2vec2"), ("test", "whisper"),
           ("test_whisper_small", "whisper_small")]
LABELS = {"custom_cnn_bilstm_ctc": "CNN-BiLSTM-CTC (baseline)", "custom_cnn_bilstm_ctc_aug": "+ noise aug (E1)",
          "custom_cnn_bilstm_ctc_specaug": "+ SpecAugment (E2)", "wav2vec2": "Wav2Vec2 XLSR (pretrained)",
          "whisper": "Whisper Large-v3 (pretrained)", "whisper_small": "Whisper-small (pretrained, app)"}
COLUMNS = ["wer", "cer", "wer_ci_low", "wer_ci_high", "cer_ci_low", "cer_ci_high"]
LABEL_GAP = 0.06  # minimum distance between end-of-line labels, as a fraction of the y range


def load_summaries(cfg: dict) -> pd.DataFrame:
    """One row per model and condition, taken unchanged from the summary tables."""
    tables = {}
    parts = []
    for tag, model in SOURCES:
        if tag not in tables:
            tables[tag] = pd.read_csv(results_path(cfg, tag) / "summary_by_model_condition.csv")
        rows = tables[tag][tables[tag]["model"] == model]
        if set(rows["condition"]) != set(CONDITION_ORDER):
            raise ValueError(f"{model} in tag {tag}: expected conditions {CONDITION_ORDER}, "
                             f"found {sorted(rows['condition'])}")
        rows = rows.set_index("condition").loc[CONDITION_ORDER].reset_index()
        parts.append(rows[["model", "condition"] + [c for c in COLUMNS if c in rows]])
    out = pd.concat(parts, ignore_index=True)
    out.insert(1, "label", out["model"].map(LABELS))
    return out


def plot_all_models(cfg: dict) -> pd.DataFrame:
    table = load_summaries(cfg)
    res_dir = ensure_dir(results_path(cfg, OUT_NAME))
    table.to_csv(res_dir / "all_models_by_condition.csv", index=False)

    plots_dir = ensure_dir(project_path(cfg["paths"]["plots_dir"]) / OUT_NAME)
    with plt.rc_context(PLOT_STYLE):
        for metric in ("wer", "cer"):
            title = f"{metric.upper()} per noise level, all models (lower is better)"
            fig = plot_metric_vs_snr(table, CONDITION_ORDER, metric, labels=LABELS, title=title,
                                     label_gap=LABEL_GAP, models=[m for _, m in SOURCES])
            save_figure(fig, plots_dir / f"{metric}_vs_snr_all_models.png")
    log.info("Wrote %s and %s", res_dir, plots_dir)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    table = plot_all_models(load_config(args.config))
    wer = table.pivot(index="label", columns="condition", values="wer")
    print(wer.loc[[LABELS[m] for _, m in SOURCES], CONDITION_ORDER].round(2).to_string())


if __name__ == "__main__":
    main()
