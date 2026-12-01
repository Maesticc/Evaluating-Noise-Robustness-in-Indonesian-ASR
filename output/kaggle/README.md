# Kaggle runs

Files saved from the Kaggle runs of this study (see [Full runs on Kaggle](../../README.md#full-runs-on-kaggle)).

| Notebook | What it does |
|---|---|
| [aol-dl-data](https://www.kaggle.com/code/darrenvincent/aol-dl-data) | Downloads both datasets, runs the audit and checks the result is identical to the laptop |
| [aol-dl-train-cnn-bilstm-ctc](https://www.kaggle.com/code/darrenvincent/aol-dl-train-cnn-bilstm-ctc) | Trains the CNN-BiLSTM-CTC model on a T4 GPU |
| [evaluating-noise-robustness-in-indonesian-asr](https://www.kaggle.com/code/darrenvincent/evaluating-noise-robustness-in-indonesian-asr) | Runs and evaluates the full test of all three models |

- `config_kaggle_test.yaml`: configuration of the full test (Kaggle paths, Whisper batch size 16)
- `PILOT_CHECK.json`: comparison of the pilot repeated on Kaggle with the laptop run
- `TEST_STATUS.json`: status of the full test run (code commit, models finished, session hours, pilot check)
