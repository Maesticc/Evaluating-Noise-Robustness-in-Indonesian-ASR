# Model comparison

`model_comparison.csv` puts size, training cost, accuracy and inference speed of the three models in one table.
It is produced by `python -m src.model_comparison`, which only reads existing files: the custom checkpoint, the
local Hugging Face cache at the pinned revisions (no download), and the final tables in `output/results/test/`.
No number here was measured again.

| Column | Meaning |
|---|---|
| `model` | `custom_cnn_bilstm_ctc`, `wav2vec2` (indonesian-nlp/wav2vec2-large-xlsr-indonesian), `whisper` (openai/whisper-large-v3) |
| `n_params` | number of parameters. Custom: counted from `best.pt`. Pretrained: counted from the cached `config.json` at the pinned revision, with the model built on the meta device (tied weights counted once) |
| `checkpoint_size_mb` | file size in MB (10^6 bytes). Custom: `best.pt`. Pretrained: sum of the weight files in the cached snapshot of the pinned revision (see `size_note`) |
| `training_time_h`, `training_hardware`, `training_note` | training cost in this study. Only the custom model was trained (Kaggle, 48 epochs, 7.1 h); the pretrained models were used as published, so these cells are empty |
| `wer_clean`, `wer_0dB`, `cer_clean`, `cer_0dB` | corpus-level WER/CER in % on the full test set (15,673 utterances), copied from `output/results/test/summary_by_model_condition.csv` |
| `rtfx` | audio duration / inference time over all 5 conditions (higher is faster), from `output/results/test/rtfx.csv` |
| `inference_sec_total` | model time for the whole test run (78,365 utterance-conditions), warm-up excluded |
| `peak_gpu_memory_gb` | peak allocated GPU memory during that run |
| `inference_hardware`, `inference_batch_size`, `inference_dtype` | setup of that run. RTFx and memory depend on batch size and precision: Whisper ran in float16 with batch 16, Wav2Vec2 in float32 with batch 8, the custom model in float32 with batch 16 |
| `size_note` | which file(s) the size refers to |

## Hardware labels

- **Tesla T4 (Kaggle)**: every training and full-test number (one NVIDIA T4, 16 GB). Speed and memory columns are
  only comparable with each other, not with numbers measured on other hardware.
- The laptop (RTX 3050 Laptop, 4 GB) was not used for any number in this table. Laptop latency measurements are in
  `output/results/latency/` and are not comparable to the T4 RTFx.
