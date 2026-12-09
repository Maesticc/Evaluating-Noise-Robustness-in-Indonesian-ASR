# Training record: CNN-BiLSTM-CTC baseline

Unmodified copies of the training record of the baseline model (`output/models/custom_cnn_bilstm_ctc/`,
which is git-ignored together with the checkpoints):

| File | Content |
|---|---|
| `history.csv` | one row per epoch: `epoch, train_loss, val_wer, val_cer, train_sec, epoch_sec` (WER/CER as fractions 0-1) |
| `training_summary.json` | best val CER, epochs run, data sizes, parameter count, model config, software/hardware |
| `config_kaggle_train.yaml` | the config used by the Kaggle training notebook |
| `DATA_INFO.json` | fingerprints of the train/val/test/noise manifests, checked against the laptop |
| `generalization_gap.csv` | added later: baseline `best.pt` scored on a train subset and the val subset (`python -m src.generalization_gap`) |

- **Source:** the Kaggle training run ([aol-dl-train-cnn-bilstm-ctc](https://www.kaggle.com/code/darrenvincent/aol-dl-train-cnn-bilstm-ctc)),
  code commit `6f22cc7`, one Tesla T4. 72,987 training utterances, 48 epochs (early stopping), 7.1 h; best epoch 43
  (val WER 2.32 %, CER 0.69 %), selected by val CER.
- **Validation metrics are optimistic.** They are computed on a fixed 2,000-utterance subset of the val split
  (`val_df.sample(n=2000, random_state=42)`). The val sentences also occur in the training split (the dataset reuses
  the same sentences across speakers), so val WER/CER mostly measure generalization to new speakers, not to new text.
- **No val loss and no per-epoch train WER/CER.** The columns `val_loss`, `train_eval_wer`, `train_eval_cer` and
  `train_eval_loss` were added to `src.train_custom_model` after this run, so they do not exist here. For the trained
  model, `generalization_gap.csv` gives the train-vs-val comparison at the best epoch only.
