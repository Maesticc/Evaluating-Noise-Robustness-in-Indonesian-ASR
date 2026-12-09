# Kaggle notebooks: noise-augmentation extension run

Two notebooks for the Deep Learning course extension. The final results of the main study are not touched:
the new model has its own name (`custom_cnn_bilstm_ctc_aug`), checkpoint folder and result tag (`test_aug`).

| Folder | Kaggle kernel | What it does | Hardware |
|---|---|---|---|
| `train_cnn_bilstm_ctc_aug/` | `darrenvincent/aol-dl-train-cnn-bilstm-ctc-aug` | Gets and audits the data, trains with `--augment`, saves `output_aug/` | T4 |
| `infer_cnn_bilstm_ctc_aug/` | `darrenvincent/aol-dl-infer-cnn-bilstm-ctc-aug` | Rebuilds the test mixtures (checked byte-identical to the laptop), transcribes them with the new `best.pt` | T4 |

Both clone branch `dev_darren`. The data setup is in `src/kaggle_setup.py` (the same steps as the baseline
training notebook: pinned dataset versions, audit, check that the audit result equals the laptop's).
Each folder holds the notebook and its `kernel-metadata.json` (the Kaggle CLI needs one folder per kernel).

```bash
kaggle kernels push -p notebooks/kaggle/train_cnn_bilstm_ctc_aug --accelerator NvidiaTeslaT4   # starts training
kaggle kernels push -p notebooks/kaggle/infer_cnn_bilstm_ctc_aug --accelerator NvidiaTeslaT4   # after training finished
```

After inference, download `predictions/predictions_test_aug_custom_cnn_bilstm_ctc_aug.csv` and
`run_test_aug_custom_cnn_bilstm_ctc_aug.json` into `output/predictions/` and run `python -m src.compare_aug`.

## Pre-registered design (fixed before training)

- Each training utterance, each epoch: noise with probability 0.5, otherwise clean.
- SNR drawn uniformly (continuous) from [0, 20] dB, measured on active speech like the test mixtures.
- Noise: category uniform over the 6 evaluation categories (AirConditioner, CopyMachine, Munching, ShuttingDoor,
  Typing, VacuumCleaner), then a file uniform within it from the `noise_train` pool (56 files, about 47 min), then
  a random offset. Clipping protection per mixture.
- The draw depends only on (seed 42, epoch, utterance index), so `--resume` reproduces it.
- Validation subset and train-eval subset stay clean; checkpoint selection on clean val CER, as in the baseline.
- Everything else identical to the baseline: features, architecture, vocabulary, AdamW, OneCycle, lr 5e-4,
  batch 16, at most 50 epochs, patience 5, seed 42, training files up to 30 s.

## Caveats

- **Single seed.** One training run per model; the difference includes run-to-run training variance that a single
  seed cannot measure.
- **Matched categories.** Training noise comes from the same 6 categories as the test noise, but from different
  recordings (`noise_train` vs `noise_test`). The result shows robustness to these noise types, not to unseen ones.
