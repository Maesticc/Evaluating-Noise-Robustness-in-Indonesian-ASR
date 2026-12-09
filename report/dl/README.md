# Deep Learning (DL) course material

> **Draft.** Structure and links are in place; the written report is still to come.

This folder collects the Deep Learning view of the study: how the custom CNN-BiLSTM-CTC model was built and trained
from scratch, how well it generalizes, and how it compares in size and cost with the two pretrained models.

## What belongs here

- Architecture description of the custom model (log-Mel front end, 2-layer CNN, 3-layer BiLSTM, CTC head)
- Training curves and their interpretation
- The generalization-gap check (train subset vs. val subset)
- The model comparison (parameters, checkpoint size, training cost, accuracy, speed)
- DL-specific discussion and limitations

## Sources in this repository

| Topic | Files |
|---|---|
| Architecture | [`src/custom_cnn_bilstm_ctc.py`](../../src/custom_cnn_bilstm_ctc.py), `models.custom_cnn_bilstm_ctc` in [`config/config.yaml`](../../config/config.yaml) |
| Training code | [`src/train_custom_model.py`](../../src/train_custom_model.py) |
| Training record (Kaggle run) | [`output/training/custom_cnn_bilstm_ctc/`](../../output/training/custom_cnn_bilstm_ctc/README.md): `history.csv`, `training_summary.json`, `config_kaggle_train.yaml`, `DATA_INFO.json` |
| Training curves | [`loss.png`](../../output/plots/training/custom_cnn_bilstm_ctc/loss.png), [`metrics.png`](../../output/plots/training/custom_cnn_bilstm_ctc/metrics.png) (`python -m src.plot_training`) |
| Generalization gap | [`generalization_gap.csv`](../../output/training/custom_cnn_bilstm_ctc/generalization_gap.csv) (`python -m src.generalization_gap`) |
| Model comparison | [`model_comparison.csv`](../../output/results/comparison/model_comparison.csv), [column guide](../../output/results/comparison/README.md) (`python -m src.model_comparison`) |
| Accuracy vs. speed | [`accuracy_vs_speed.png`](../../output/plots/test/accuracy_vs_speed.png), [`accuracy_vs_speed.csv`](../../output/results/test/accuracy_vs_speed.csv) |
| Downloading the trained model | [README: Download the trained model](../../README.md#download-the-trained-model) |

## Notes

- Validation numbers are optimistic: the val sentences also occur in the training split.
- The Kaggle run has no per-epoch val loss or train WER/CER; that logging was added later and applies to new runs only.
