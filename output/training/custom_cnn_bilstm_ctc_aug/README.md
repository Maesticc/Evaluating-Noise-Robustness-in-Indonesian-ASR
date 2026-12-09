# CNN-BiLSTM-CTC + noise augmentation (extension run)

Training record of `custom_cnn_bilstm_ctc_aug`: the baseline CNN-BiLSTM-CTC trained again from scratch with
on-the-fly noise augmentation (`python -m src.train_custom_model --augment`). The run is on Kaggle (T4), notebook
`notebooks/kaggle/train_cnn_bilstm_ctc_aug/`. Files from that run (`history.csv`, `training_summary.json`, the
Kaggle config) go in this folder; the checkpoint goes to `output/models/custom_cnn_bilstm_ctc_aug/` (git-ignored).

## Pre-registered design

Fixed in `config/config.yaml` (`augmentation` block) before training started:

| Setting | Value |
|---|---|
| Probability of noise per utterance and epoch | 0.5 |
| SNR | uniform in [0, 20] dB (active-speech power, as in the test mixtures) |
| Noise pool | `noise_train`, restricted to the 6 evaluation categories (56 files, about 47 min) |
| Noise choice | category uniform, then file uniform, then random offset |
| Random draw | `stable_seed(42, "aug", epoch, index)`, so `--resume` reproduces it |
| Clean data | validation subset and train-eval subset (checkpoint selection on clean val CER) |

Features, architecture (YAML aliases of the baseline blocks), vocabulary, optimizer, learning-rate schedule,
batch size, epochs, early stopping and seed are identical to the baseline run. The settings and noise file ids are
stored in `training_summary.json`, in `best.pt` and in the resume state.

## Evaluation

Test inference uses the same mixtures as the final results (`conditions_test.csv`, checked byte-identical) and
writes tag `test_aug`. `python -m src.compare_aug` compares it with the final baseline predictions (read only):
per condition and per noise category, with a paired bootstrap 95 % CI of the difference.

## Caveats

- **Single seed:** one run per model, so training variance between runs is not measured.
- **Matched categories:** training noise has the same 6 categories as the test noise, but different recordings.
  The result is about robustness to these noise types, not to unseen noise.
- If the run stops at `--max-hours 10` before early stopping, `best.pt` is still a valid checkpoint (best clean
  val CER so far); `training_summary.json` then has `"finished": false`.
