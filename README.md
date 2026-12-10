# Evaluating Noise Robustness in Indonesian ASR

How well does Indonesian speech recognition hold up in a noisy room? This repository compares five ASR models
from clean speech down to 0 dB SNR and includes a local app that turns live speech into text.

**Contents:** [About the project](#about-the-project) · [Running the app](#running-the-app) ·
[How the app works](#how-the-app-works) · [Things to know before using it](#things-to-know-before-using-it) ·
[Research details](#research-details)

## About the project

**Problem.** Indonesian automatic speech recognition (ASR) gets worse when the room is noisy, as in classrooms and
offices: air conditioners, typing, copy machines, doors.

**Target users.** Students who follow a lecturer's or teacher's speech as live text.

**What was built.**

- Three CNN-BiLSTM-CTC models trained from scratch: the baseline, noise augmentation (E1) and SpecAugment (E2).
- Two pretrained reference models, used without fine-tuning: Wav2Vec2 XLSR Indonesian and Whisper Large-v3.
- A local real-time transcription app (`app/`).

**Headline results** (full test set, 15,673 utterances per condition, WER %):

- Whisper Large-v3 is the most robust of the three main-study models: 4.79 % clean, 21.94 % at 0 dB.
- Noise augmentation (E1) cuts the custom model's 0 dB WER from 78.27 % to 12.37 % and its clean WER from 6.23 %
  to 3.92 %. The training noise has the same 6 categories as the test noise (other recordings).
- SpecAugment (E2) gives the best clean WER of the custom models (1.73 %) but stays close to the baseline under
  noise (73.59 % at 0 dB).
- The custom models have seen every test sentence in training (spoken by other speakers), so their numbers are
  optimistic: see [Limitations](#limitations).

![WER per noise level, all five models](output/plots/comparison/wer_vs_snr_all_models.png)

The study serves two courses, Deep Learning (COMP6826001) and Speech Recognition (COMP6822001): see
[Using this repository for Deep Learning and Speech Recognition](#using-this-repository-for-deep-learning-and-speech-recognition).

## Running the app

The app runs on your own machine. The browser sends the microphone audio to a local server, which transcribes it.

1. **Requirements.**
   - Windows or Linux with Python 3.12. The `.bat` and `.ps1` start scripts are for Windows; on Linux, use
     `python -m app.server`.
   - An NVIDIA GPU is recommended. Whisper needs a GPU for real-time use: on CPU, Whisper-small runs at RTF about
     1.5 (slower than real time).
   - A microphone and a current browser.
   - Internet on first use, to download the pretrained models.
2. **Install.** The app is on branch `dev_darren` (`main` does not have it yet). Install the CUDA build of PyTorch
   first (pick your CUDA version on <https://pytorch.org/get-started/locally/>), then the rest:

   ```bash
   git clone -b dev_darren https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR.git
   cd Evaluating-Noise-Robustness-in-Indonesian-ASR
   python -m venv .venv
   .venv\Scripts\activate                 # Windows; on Linux: source .venv/bin/activate
   pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126   # example: CUDA 12.6
   pip install -r requirements.txt        # includes the app packages: fastapi, uvicorn, python-multipart
   ```

   The start scripts use `.venv\Scripts\python.exe` when it exists, otherwise `python` from the PATH.
3. **Checkpoint (optional).** The trained CNN-BiLSTM-CTC is not in the repository. To use it, place the
   noise-augmentation checkpoint at `output/models/custom_cnn_bilstm_ctc_aug/best.pt`. It is available on request:
   see [Download the trained model](#download-the-trained-model) for its sha256. Without it, the app marks this model
   as unavailable; Whisper and Wav2Vec2 still work.
4. **Start.** From the repository root:

   ```bash
   app\start_local.bat                     # Windows, double-click works too: loads Whisper, then opens the browser
   python -m app.server                    # any system; then open http://127.0.0.1:8000
   python -m app.server --preload ctc_aug  # load a model before the first session (whisper, wav2vec2, ctc_aug)
   ```

   Other options: `--port` (default 8000) and `--host` (default 127.0.0.1, this machine only).
5. **Use.**
   - Allow microphone access when the browser asks.
   - Choose a model, press the record button and speak. The partial text updates while you speak; the final text
     appears after a short pause. Press the button again to stop.
   - **Live** tab: the transcript, with copy, download (`.txt`) and audio upload (`.wav`, `.mp3`, `.flac`, `.ogg`).
   - **Riwayat** (History) tab: past sessions stored in this browser; download them all as a ZIP.
   - **Evaluasi** (Evaluation) tab: WER/CER against a reference text, for the last live session or an uploaded
     recording.
6. **Public link (optional).** `.\app\share.ps1` (or double-click `app\share.bat`) starts the app and opens a
   temporary HTTPS link through a Cloudflare quick tunnel, so users can open the app on their own device while
   your machine runs it. It needs `cloudflared` (`winget install Cloudflare.cloudflared`, no account). The link
   changes on every run and stops when the script stops. Share it only with participants.
7. **Recap for user testing.** Turn the session files into tables and plots in `output/realtime_recap/`:

   ```bash
   python -m app.recap                                    # sessions in output/realtime_sessions/
   python -m app.recap --input sessions.zip --ratings form.csv   # ZIP from the History tab + questionnaire CSV
   ```

   Output: WER/CER and latency per session, corpus WER per model and task, the most frequent recognition errors
   and, with `--ratings`, the questionnaire joined by participant ID. Sessions without a participant ID or score
   are left out unless `--all` is given.

**Which model to use**

| Model in the app | Use it for |
|---|---|
| Whisper (Whisper-small) | Free speech: the main choice for live lectures |
| CNN-BiLSTM-CTC (noise aug) | Sentences from the corpus; a demo of the model trained in this project |
| Wav2Vec2 | Comparison with a second pretrained model |

**Screenshots**

Live transcription (partial text updates while the speaker talks):

![Live tab](report/figures/app_live.png)

Riwayat tab (saved sessions with latency, RTF and the recording):

![Riwayat tab](report/figures/app_history.png)

Evaluasi tab (WER/CER against a reference text, with substitutions, deletions and insertions marked):

![Evaluasi tab](report/figures/app_evaluation.png)

### How the app works

- The browser streams the microphone as 16 kHz chunks (100 ms) over a WebSocket to the local server.
- An energy-based VAD splits the stream into speech segments. While a segment is open, it is re-decoded every
  `update_interval_sec` (partial transcript); after a pause of `silence_sec` it is decoded once more (final
  transcript). Settings: `realtime.stream` in `config/config.yaml`.
- VAD: `vad_min_dbfs` = -65 dBFS keeps quiet laptop-mic speech. Audio said while a model loads is buffered and sent
  when the model is ready.
- Models: the CNN-BiLSTM-CTC with noise augmentation (E1), Whisper-small (`realtime.whisper` in
  `config/config.yaml`; Large-v3 is too slow to re-decode live) and Wav2Vec2 XLSR Indonesian. The baseline and
  SpecAugment checkpoints still load but are hidden (`APP_MODELS` in `app/models.py`).
- On corpus audio, the app pipeline reproduces the official test predictions of the CNN-BiLSTM-CTC exactly (20/20).
- Every session is saved to `output/realtime_sessions/` with per-update latency: first partial latency, update
  decode time, final latency and RTF. With **Simpan audio** checked, the recording (`.wav`) is saved next to it.
- The Evaluasi tab uses the same text normalization as the experiments. For the last live session, the score is
  written into its session file. Uploaded recordings go through the same streaming pipeline in 100 ms chunks, so
  segmentation and decoding match the live mode; for files only processing time and RTF are reported, not live
  latency. Formats other than `.wav`, `.mp3`, `.flac` and `.ogg` need ffmpeg.
- For user testing, set the participant ID (`P01` ...) and task next to the model buttons; they are added to the
  session file name and content. Participant scripts: `report/shared/user_testing/scripts/`.

## Things to know before using it

- **The CNN-BiLSTM-CTC models know only the corpus.** They were trained on 213 corpus sentences (732 words) and
  fail on new sentences (live WER above 90 %). Use Whisper-small for free speech.
- **First use downloads models.** Whisper-small and Wav2Vec2 come from Hugging Face, about 1 GB each. Internet is
  needed once; afterwards they load from the local cache.
- **Whisper needs a GPU** for real-time use. Install the CUDA build of PyTorch.
- **Microphone.** Use a quiet room and a normal speaking distance. The browser must be allowed to use the
  microphone.
- **Privacy.**
  - All speech recognition runs locally; no external ASR API is used.
  - Session files (and recordings, if **Simpan audio** is checked) are saved on the machine that runs the server, in
    `output/realtime_sessions/`. Save audio only with the participant's consent.
  - A share link exposes the app to anyone who has the link while it runs.
- **Scope of the results.** The research numbers hold for this corpus (read speech, fixed sentences, three male test
  speakers) and these six noise types only: see [Limitations](#limitations).
- **Dataset licence.** The speech corpus is CC BY 4.0; attribution is required when you use or redistribute the
  models or their outputs: see [Datasets](#datasets).

## Research details

Comparative study of Indonesian automatic speech recognition (ASR) under environmental noise:
**clean vs. noisy speech** at controlled signal-to-noise ratios (SNR).

| Model | Input path | Role |
|---|---|---|
| Custom CNN-BiLSTM-CTC | 80-bin log-Mel filterbank (frozen in `config/config.yaml`) | Trained from scratch on the official training split |
| [Wav2Vec2 XLSR Indonesian](https://huggingface.co/indonesian-nlp/wav2vec2-large-xlsr-indonesian) | Raw waveform via the checkpoint's processor | Pretrained, evaluated without fine-tuning |
| [Whisper Large-v3](https://huggingface.co/openai/whisper-large-v3) | Log-Mel via the checkpoint's processor, `language=indonesian`, `task=transcribe` | Pretrained, evaluated without fine-tuning |

Conditions: **Clean, 20 dB, 10 dB, 5 dB, 0 dB**. Metrics: WER, CER, absolute/relative WER degradation, RTFx.

> **Status: main study complete and frozen; extension phase for the course deliverables.** The pilot (small
> training batch: 30 test utterances x 5 conditions) was run on a laptop (RTX 3050, 4 GB). The training of the custom
> model and the full test (15,673 utterances x 5 conditions) were run on Kaggle (Tesla T4, 16 GB): see
> [Full runs on Kaggle](#full-runs-on-kaggle). Results are summarized [below](#results). The extension adds material for the Deep Learning and
> Speech Recognition courses (training curves, a generalization-gap check, a model comparison, a latency benchmark
> and two separate, pre-registered training experiments: noise augmentation and SpecAugment, both done): see [Using this repository for Deep Learning and Speech Recognition](#using-this-repository-for-deep-learning-and-speech-recognition).
> The final results are protected by sha256 hashes (`python -m src.check_protected verify`).

### Research questions

**Primary:** How does environmental noise at different SNR levels affect Indonesian ASR performance, and which evaluated model is most robust?

1. How large is the WER/CER increase from clean to noisy speech?
2. Does the ranking of models change across SNR levels?
3. Do different environmental noise categories affect the models differently?

### Results

Full test set: 15,673 utterances per condition, the same noisy inputs for every model. WER % (CER % in brackets).
The 95 % bootstrap confidence intervals are within ±0.8 pp (`summary_by_model_condition.csv`).

| Model | Clean | 20 dB | 10 dB | 5 dB | 0 dB | RTFx (T4) |
|---|---|---|---|---|---|---|
| Custom CNN-BiLSTM-CTC | 6.23 (1.84) | 17.12 (6.07) | 39.97 (19.46) | 59.38 (35.16) | 78.27 (55.28) | **1,703** |
| Wav2Vec2 XLSR Indonesian | 31.10 (8.27) | 33.58 (9.39) | 40.47 (12.80) | 48.80 (17.66) | 61.80 (27.35) | 86.5 |
| Whisper Large-v3 | **4.79** (1.62) | **5.18** (1.85) | **7.29** (3.01) | **11.11** (5.10) | **21.94** (12.11) | 17.8 |

**Most robust: Whisper Large-v3.** It has the lowest WER and CER in every condition and the smallest absolute
degradation. The custom model's clean result is optimistic: every test sentence also occurs in the training split,
spoken by other speakers (see [Limitations](#limitations)).

![WER per noise level](output/plots/test/wer_vs_snr.png)

![CER per noise level](output/plots/test/cer_vs_snr.png)

#### RQ1: How large is the increase from clean to noisy speech?

Noise raises the WER of every model. The pretrained models change little at 20 dB and degrade faster at low SNR.
The custom model already loses 10.9 pp at 20 dB and about 20 pp more at each further step. From clean to 0 dB the
WER rises by 72.0 pp for the custom model, 30.7 pp for Wav2Vec2 and 17.1 pp for Whisper. Wav2Vec2 has the smallest
*relative* increase only because its clean WER is already high.

![WER increase compared with clean audio](output/plots/test/wer_degradation.png)

#### RQ2: Does the ranking change across SNR levels?

| Condition | 1st | 2nd | 3rd |
|---|---|---|---|
| Clean, 20 dB | Whisper | CNN-BiLSTM-CTC | Wav2Vec2 |
| 10 dB | Whisper | CNN-BiLSTM-CTC | Wav2Vec2 (0.5 pp behind: a tie) |
| 5 dB, 0 dB | Whisper | Wav2Vec2 | CNN-BiLSTM-CTC |

Partly: Whisper is first in every condition, while second and third place swap at about 10 dB (the two lines cross
in the plot above).

#### RQ3: Do noise categories affect the models differently?

Copy-machine noise is the hardest and a shutting door the easiest for every model (0 dB: 98.0 / 80.6 / 49.9 % vs
53.0 / 44.6 / 9.8 % WER for CTC / Wav2Vec2 / Whisper). How much each noise type hurts, and the order of the other
categories, differs between the custom model and the pretrained ones. All panels use the same colour scale.

![WER per noise type](output/plots/test/wer_heatmap_noise_category.png)

#### Accuracy vs speed

No model is best at both. Whisper is the most accurate but about 96 times slower than the custom model and needs
the most GPU memory (7.7 GB vs 0.23 GB). The line between the two points of a model shows how much it loses at 0 dB.

![Accuracy vs speed](output/plots/test/accuracy_vs_speed.png)

#### How the models fail

In loud noise the custom model mostly drops words (deletions), Wav2Vec2 misspells words even on clean audio
(substitutions), and Whisper mostly substitutes, with rare repetition loops at 0 dB.

![Error types](output/plots/test/error_types.png)

Paired model differences with confidence intervals, per-speaker results and example transcripts:
`output/results/test/analysis/` (`python -m src.analysis`).

### Full runs on Kaggle

On the 4 GB laptop GPU, Whisper Large-v3 fits only at batch size 1 and runs at about real time (~88 GPU-hours for
the full test set). With the lecturer's approval, the training and the full test were therefore run on Kaggle, with
all three models on the same Tesla T4 GPU so that RTFx stays comparable. This repository holds the code, the pilot
and the downloaded results. The notebooks show the runs with their logs and outputs:

| Notebook | Folder in `notebooks/kaggle/` | What it does | Code commit | Run |
|---|---|---|---|---|
| [dataset](https://www.kaggle.com/code/darrenvincent/dataset) | `data/` | Downloads both datasets, runs the audit and checks the result is identical to the laptop | [`e55a836`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/e55a836df4b1b2c1de0ae087a8ed6bceb9060e83) | CPU |
| [train-cnn-bilstm-ctc](https://www.kaggle.com/code/darrenvincent/train-cnn-bilstm-ctc) | `train_cnn_bilstm_ctc/` | Downloads and checks the data again, then trains the custom model | [`6f22cc7`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/6f22cc7ea763270d2b00ddcb240685a0048745a3) | T4, 7.1 h (48 epochs) |
| [evaluating-noise-robustness-in-indonesian-asr](https://www.kaggle.com/code/darrenvincent/evaluating-noise-robustness-in-indonesian-asr) | `full_test/` | Checks data and model, repeats the pilot and compares it with the laptop, then runs and evaluates the full test | [`ce13344`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/ce13344706adeb57410848e8e6c3661c10a80c1f) | T4, 7.3 h (one session) |
| `aol-dl-train-cnn-bilstm-ctc-aug` | `train_cnn_bilstm_ctc_aug/` | Extension: gets and audits the data (`src/kaggle_setup.py`), trains with `--augment` ([Noise-augmentation experiment](#noise-augmentation-experiment-done)) | [`ac23e65`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/ac23e6594bab503db7e7858e8f5b502da5d76a15) | T4, 7.8 h (50 epochs) |
| `aol-dl-infer-cnn-bilstm-ctc-aug` | `infer_cnn_bilstm_ctc_aug/` | Extension: rebuilds the test mixtures (checked byte-identical to the laptop) and transcribes them with the augmented `best.pt` | [`c255804`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/c2558041613b8a1c5e18d0fe1a8d20fcb79b9616) | T4, 78,365 rows, 0 failed |
| `aol-dl-train-cnn-bilstm-ctc-specaug` | `train_cnn_bilstm_ctc_specaug/` | Extension: gets and audits the data, trains with `--specaugment` ([SpecAugment experiment](#specaugment-experiment-done)) | [`b6ef39e`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/b6ef39ef45bc920b518760af4cfe244c0f27e860) | T4, 7.3 h (50 epochs) |
| `aol-dl-infer-cnn-bilstm-ctc-specaug` | `infer_cnn_bilstm_ctc_specaug/` | Extension: rebuilds the test mixtures (checked byte-identical to the laptop) and transcribes them with the SpecAugment `best.pt` | [`2992ee1`](https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR/tree/2992ee14242603b2535198f4c7ad6fddf709e721) | T4, 78,365 rows, 0 failed |

- Each folder holds the notebook and its `kernel-metadata.json` (the Kaggle CLI needs one folder per kernel). The
  repository copies of the first three are the latest saved version on Kaggle: the same code as the runs, with
  shorter comments. The actual runs, with their outputs and logs, are Version 1 on Kaggle.
- Files saved from the runs, in `output/kaggle/`: `TEST_STATUS.json` (status of the full test: code commit, models
  finished, session hours, pilot check), `PILOT_CHECK.json` (the pilot repeated on Kaggle compared with the laptop
  run) and `config_kaggle_test.yaml` (configuration of the full test: Kaggle paths, Whisper batch size 16).

- Each notebook clones this repository (branch `dev_darren`) when it runs and calls the same `python -m src...`
  commands as the [Pipeline](#pipeline). Only the paths in `config.yaml` point to Kaggle folders, and Whisper uses
  batch size 16 instead of 1. The configuration used is saved in [`output/kaggle/config_kaggle_test.yaml`](output/kaggle/config_kaggle_test.yaml).
- Pinned versions: speech dataset Hugging Face commit `97a862f`, MS-SNSD commit `fe61c4b`, Wav2Vec2 `68fbcbd`,
  Whisper `06f233f`. A notebook stops if the downloaded data, the audited file lists (sha256) or the trained model
  (sha256 `4222c1ba…`) differ from the laptop.
- The pilot repeated on Kaggle matches the laptop: identical noise pairing, identical transcripts for CTC (150/150) and
  Whisper (150/150, batch 16 vs 1), and 147/150 for Wav2Vec2 with the same WER ([`PILOT_CHECK.json`](output/kaggle/PILOT_CHECK.json)).
  Re-running `src.evaluate` locally on the downloaded predictions reproduces every result table.
- Environment on Kaggle: Python 3.13, PyTorch 2.11 (CUDA 13.0), transformers 5.23.0, jiwer 4.0.0.
  Laptop: Python 3.12, PyTorch 2.11 (CUDA 12.6), transformers 5.23.0.
- **Running a notebook again** clones the latest code on `dev_darren`. Since the runs above, the code changed only
  in plot styling, comments and the added analysis script, and these changes were checked to give identical results.

### Download the trained model

Checkpoints are not committed to the repository. The three CNN-BiLSTM-CTC checkpoints are available on request
from the team. Each has 4,393,722 parameters (architecture, features and vocabulary stored in the checkpoint).

| Model | Path | Size (bytes) | sha256 |
|---|---|---|---|
| Baseline (epoch 43 of the Kaggle run; val WER 2.32 %, CER 0.69 %, optimistic, see [Limitations](#limitations)) | `output/models/custom_cnn_bilstm_ctc/best.pt` | 17,651,795 | `4222c1baf006a97a135013623accd7f37d5942f1b935c252d14d9b620415781b` |
| E1: noise augmentation (used by the app) | `output/models/custom_cnn_bilstm_ctc_aug/best.pt` | 17,654,163 | `ac150a69fdc822c1d26cf1069e1e95cedfc9ed5bfc13d9ac6e9a86455285a80a` |
| E2: SpecAugment | `output/models/custom_cnn_bilstm_ctc_specaug/best.pt` | 17,651,987 | `7f28d650adcade869449491825cb36eb610ce92ec4c3e81188ff339055564557` |

**Training data licence.** The model was trained on the
[Indonesian-ASR-11-Class-Dataset](https://huggingface.co/datasets/Atika88/Indonesian-ASR-11-Class-Dataset)
(CC BY 4.0, DOI [10.57967/hf/10345](https://doi.org/10.57967/hf/10345)). Attribution is required: cite the dataset
when you use or redistribute the model or its outputs.

**Security.** The checkpoint is a PyTorch pickle file, and loading an untrusted pickle can run arbitrary code.
Check the sha256 before loading:

```bash
sha256sum best.pt                                     # Linux / macOS / Git Bash
certutil -hashfile best.pt SHA256                     # Windows
```

Loading it (place the file at `output/models/custom_cnn_bilstm_ctc/best.pt`, the path in `config.yaml`):

```python
import hashlib

from src.custom_cnn_bilstm_ctc import load_checkpoint, pad_batch
from src.data_loader import load_audio

path = "output/models/custom_cnn_bilstm_ctc/best.pt"
expected = "4222c1baf006a97a135013623accd7f37d5942f1b935c252d14d9b620415781b"
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == expected, "checksum mismatch: do not load"

model = load_checkpoint(path, device="cpu")           # CustomASR in eval mode, vocabulary included
wave, _ = load_audio("path/to/audio.wav", 16000)      # mono, resampled to 16 kHz
wave_batch, lengths = pad_batch([wave], "cpu")
log_probs, out_lengths = model(wave_batch, lengths)
print(model.greedy_decode(log_probs, out_lengths)[0])  # normalized lowercase text
```

`load_checkpoint` uses `torch.load(..., weights_only=False)`. The checkpoint holds only tensors, strings, numbers,
lists and dicts, so `torch.load(path, weights_only=True)` also loads it (tested with PyTorch 2.11): applications
that only need the weights can use that safer mode and rebuild the model with `CustomASR` from the stored `config`
and `vocab` entries.

### Using this repository for Deep Learning and Speech Recognition

The same study serves two courses. This section maps each course to its files. The written course reports are
still to come; their tables and figures come from `output/`. App: runs locally, see [Running the app](#running-the-app).

| Course | Focus | Code | Outputs |
|---|---|---|---|
| Deep Learning | Custom architecture, training from scratch, generalization, model size and cost, noise augmentation, SpecAugment | `src/custom_cnn_bilstm_ctc.py`, `src/train_custom_model.py`, `src/plot_training.py`, `src/generalization_gap.py`, `src/model_comparison.py`, `src/compare_aug.py`, `src/compare_experiments.py`, `src/plot_all_models.py` | `output/training/`, `output/plots/training/`, `output/results/comparison/`, `output/plots/comparison/`, `output/results/experiments/`, `output/plots/test/accuracy_vs_speed.png` |
| Speech Recognition | WER/CER under noise, noise categories, error types, speed and latency | `src/noise_mixing.py`, `src/inference.py`, `src/evaluate.py`, `src/analysis.py`, `src/latency_benchmark.py` | `output/results/test/` (incl. `analysis/`), `output/plots/test/`, `output/results/latency/` |
| Both | User testing of the app; shared figures (WER vs SNR, accuracy vs speed, training curves, model comparison) are linked from `output/`, not copied | `app/` | `report/shared/user_testing/` (ratings template, participant scripts, form generator) |

The extension outputs below use no test data for any decision, and only the noise-augmentation and SpecAugment runs
train a model.

#### Training record and generalization gap

`output/training/custom_cnn_bilstm_ctc/` holds unmodified copies of the baseline training record (the original
folder `output/models/custom_cnn_bilstm_ctc/` is git-ignored with the checkpoints):

- **Source:** the Kaggle run [train-cnn-bilstm-ctc](https://www.kaggle.com/code/darrenvincent/train-cnn-bilstm-ctc),
  code commit `6f22cc7`, one Tesla T4. Files: `history.csv` (per epoch: `epoch, train_loss, val_wer, val_cer,
  train_sec, epoch_sec`, WER/CER as fractions), `training_summary.json` (best val CER, epochs, data sizes, parameter
  count, model config, software and hardware), `config_kaggle_train.yaml` and `DATA_INFO.json` (manifest
  fingerprints checked against the laptop).
- **Validation metrics are optimistic.** They come from a fixed 2,000-utterance subset of the val split
  (`random_state=42`), and the val sentences also occur in the training split. They mostly measure generalization
  to new speakers, not to new text.
- **No val loss and no per-epoch train WER/CER for the baseline.** `val_loss` and the `train_eval_*` columns were
  added to `src.train_custom_model` after this run and exist only for new runs.
- **Training curves** (`python -m src.plot_training`): `output/plots/training/custom_cnn_bilstm_ctc/loss.png` and
  `metrics.png`, best epoch (lowest val CER) marked.
- **Per-epoch tables** (`python -m src.epoch_tables`): `output/training/per_epoch_full.csv` (every epoch of every
  run in `output/training/*/history.csv`; loss, val and train-eval WER/CER in %; empty where a run did not record a
  value) and `output/training/per_epoch_summary.csv` (epochs 1, 5, 10, ..., the last and the best, with `is_best`).
- **Generalization gap** (`python -m src.generalization_gap`, `generalization_gap.csv`): `best.pt` scored clean on a
  fixed 2,000-utterance training subset and on the val subset: train-eval 0.18 % WER / 0.07 % CER, val 2.32 % WER /
  0.69 % CER.
- **Baseline losses at the best epoch** (same script, mean CTC loss per utterance, CTC / target length):
  train-eval 0.0014, val 0.0596. Per-epoch val loss and train metrics exist only for E1 and E2; their
  `generalization_gap.csv` (`--model custom_cnn_bilstm_ctc_aug` / `custom_cnn_bilstm_ctc_specaug`) gives train-eval
  0.0040 / 0.0055 and val 0.0244 / 0.0191, matching their `history.csv` at the best epoch.

#### Model comparison

`python -m src.model_comparison` writes `output/results/comparison/model_comparison.csv`. It only reads existing
files (`best.pt`, the local Hugging Face cache at the pinned revisions, the final tables in `output/results/test/`);
no number was measured again.

- `n_params`: custom counted from `best.pt`; pretrained counted from the cached `config.json`, built on the meta
  device (tied weights counted once). `checkpoint_size_mb`: file size in MB (10^6 bytes) of `best.pt` or of the
  cached weight files (`size_note` says which).
- `training_time_h`, `training_hardware`, `training_note`: only the custom model was trained (48 epochs, 7.1 h);
  empty for the pretrained models. Each extension model gets its own row once its results folder exists (training
  time = sum of `epoch_sec` in its `history.csv`): noise augmentation (`test_aug`, 50 epochs, 7.8 h) and SpecAugment
  (`test_specaug`, 50 epochs, 7.3 h).
- `wer_clean`, `wer_0dB`, `cer_clean`, `cer_0dB`: corpus-level % on the full test set, copied from
  `summary_by_model_condition.csv`. `rtfx`, `inference_sec_total` (78,365 utterance-conditions, warm-up excluded) and
  `peak_gpu_memory_gb` come from the full-test run.
- `inference_hardware`, `inference_batch_size`, `inference_dtype`: Whisper float16 batch 16, Wav2Vec2 float32 batch
  8, custom float32 batch 16. RTFx and memory depend on these settings.
- **Hardware labels:** every training and full-test number is from one Tesla T4 (Kaggle, 16 GB). The laptop was not
  used for any number in this table.

#### Latency (laptop)

`python -m src.latency_benchmark` writes `output/results/latency/latency_nvidia-geforce-rtx-3050-laptop-gpu.csv`
(columns `model, device, device_name, dtype, chunk_sec, status, n, mean_ms, median_ms, p95_ms, rtf`) and a `.json`
with the setup (software versions, CPU threads, code commit).

- **Setup:** chunks of 1, 2, 4 and 8 s cut at seeded offsets from 20 clean **validation** utterances per length (seed
  42; the test split is not used). Each call is `model.transcribe([chunk])` at batch 1, timed end to end with CUDA
  synchronization, after 3 warm-up calls. Precision as in `config.yaml`, greedy decoding.
- **Hardware:** laptop RTX 3050 (4 GB, shared with the display) and its CPU (8 PyTorch threads), Windows 11. These
  are single-chunk latencies, not comparable to the batch throughput (RTFx) on the T4. Whisper is not run on CPU.

| Model | Device | 1 s | 2 s | 4 s | 8 s |
|---|---|---|---|---|---|
| CNN-BiLSTM-CTC | GPU | 21 (0.021) | 33 (0.017) | 61 (0.015) | 110 (0.014) |
| CNN-BiLSTM-CTC | CPU | 29 (0.029) | 51 (0.026) | 94 (0.024) | 161 (0.020) |
| Wav2Vec2 XLSR | GPU | 59 (0.059) | 75 (0.038) | 125 (0.031) | 260 (0.033) |
| Wav2Vec2 XLSR | CPU | 344 (0.344) | 419 (0.209) | 686 (0.172) | 1,436 (0.179) |
| Whisper Large-v3 | GPU | 3,346 (3.35) | 8,385 (4.19) | 13,002 (3.25) | 15,528 (1.94) |

Mean latency in ms per chunk, RTF (latency / chunk duration) in brackets; below 1 is faster than real time.

- **None of the models streams.** The BiLSTM is bidirectional and Whisper is an encoder-decoder over the whole input,
  so each needs the complete chunk; Wav2Vec2 is used the same way. Every chunk is transcribed independently.
- **The Whisper rows are not representative.** Whisper pads every input to 30 s, and its float16 weights (about
  3.1 GB) barely fit on the 4 GB card next to the display. Latency is high and varies strongly (p95 up to 1.7x the
  median), probably because the driver moves memory to shared system RAM (not measured). Read these rows as "does not
  run in real time on a 4 GB laptop GPU". All numbers are indicative, measured once with other programs running.

#### Noise-augmentation experiment (done)

A secondary experiment: the baseline CNN-BiLSTM-CTC trained again from scratch with on-the-fly noise
(`custom_cnn_bilstm_ctc_aug`, `src.train_custom_model --augment`). The final results are not touched: it has its own
model name, checkpoint folder (`output/models/custom_cnn_bilstm_ctc_aug/`, git-ignored), training record folder
(`output/training/custom_cnn_bilstm_ctc_aug/`, filled after the run) and result tag `test_aug`.

- **Pre-registered design** (`augmentation` block in `config.yaml`, fixed before training): per utterance and epoch,
  noise with probability 0.5; SNR uniform in [0, 20] dB, measured on active speech like the test mixtures; noise from
  `noise_train`, restricted to the 6 evaluation categories (56 files, about 47 min), preloaded; category uniform,
  then file uniform, then a random offset, with clipping protection per mixture. The draw is seeded per (seed 42,
  epoch, utterance index), so `--resume` reproduces it.
- **Silent crops:** a noise crop quieter than -60 dBFS is redrawn. This fix (`ac23e65`) followed the crash of
  Version 1 of the run on `noise_train/Munching_1.wav`.
- **Everything else as the baseline:** clean val subset for checkpoint selection (val CER), clean train-eval subset,
  same features, architecture, vocabulary, optimizer, schedule, batch size, epochs, early stopping and seed.
- **Evaluation:** test inference uses the same mixtures as the final results (`conditions_test.csv`, checked
  byte-identical). `src.compare_aug` compares tag `test_aug` with the final baseline predictions (read only), per
  condition and per noise category, with a paired bootstrap 95 % CI of the difference. Outputs:
  `output/results/test_aug/`, `output/plots/test_aug/`.
- **Caveats:** single seed (training variance between runs is not measured). Matched categories: the training noise
  has the same 6 categories as the test noise, from different recordings, so the result is about robustness to these
  noise types, not to unseen noise. If the run stops at `--max-hours` before early stopping, `best.pt` is still valid
  and `training_summary.json` has `"finished": false`.

**Results** (full test set, 15,673 utterances per condition; WER/CER in %; difference = aug - baseline in percentage
points with the paired bootstrap 95 % CI; every difference is significant, no CI includes 0):

| Condition | WER baseline | WER aug | WER difference [95 % CI] | CER baseline | CER aug | CER difference [95 % CI] |
|---|---|---|---|---|---|---|
| Clean | 6.23 | 3.92 | -2.31 [-2.47, -2.16] | 1.84 | 1.23 | -0.61 [-0.66, -0.56] |
| 20 dB | 17.12 | 4.37 | -12.75 [-13.07, -12.46] | 6.07 | 1.36 | -4.71 [-4.85, -4.57] |
| 10 dB | 39.97 | 5.53 | -34.44 [-34.92, -33.93] | 19.46 | 1.78 | -17.68 [-18.00, -17.35] |
| 5 dB | 59.38 | 7.39 | -51.99 [-52.50, -51.49] | 35.16 | 2.50 | -32.67 [-33.09, -32.22] |
| 0 dB | 78.27 | 12.37 | -65.90 [-66.41, -65.44] | 55.28 | 4.68 | -50.60 [-51.07, -50.17] |

- Not an unseen-noise test: training and test noise come from the same 6 categories, but from different recordings.
- Clean WER also improves (6.23 to 3.92 %), so part of the gain is a regularization effect, not only noise robustness.
- The run hit the 50-epoch cap (best epoch 49, val CER 0.43 %); it did not stop early like the baseline (48 epochs).
- Every noise category improves at every SNR (largest: CopyMachine, Typing; smallest: ShuttingDoor). Speed is
  unchanged (RTFx 1701 vs 1703, peak GPU memory 0.23 GB, Tesla T4).
- Tables: `output/results/test_aug/comparison_by_condition.csv`, `comparison_by_noise_category.csv`, plus its own
  `src.evaluate` / `src.analysis` tables; plots in `output/plots/test_aug/`; a row in `model_comparison.csv`.

```bash
python -m src.train_custom_model --augment --out-dir output/models/custom_cnn_bilstm_ctc_aug   # Kaggle T4
python -m src.inference --models custom_cnn_bilstm_ctc_aug --split test --tag-suffix aug        # Kaggle T4
python -m src.compare_aug                                                                       # laptop
python -m src.evaluate --tag test_aug                                                           # laptop
python -m src.analysis --tag test_aug                                                           # laptop
```

On Kaggle, both notebooks are started with `kaggle kernels push -p notebooks/kaggle/<folder> --accelerator
NvidiaTeslaT4` (inference only after training has finished). After inference, put
`predictions_test_aug_custom_cnn_bilstm_ctc_aug.csv` and `run_test_aug_custom_cnn_bilstm_ctc_aug.json` in
`output/predictions/`, then run `src.compare_aug`.

#### SpecAugment experiment (done)

A second training experiment: the baseline CNN-BiLSTM-CTC trained again from scratch with SpecAugment
(`custom_cnn_bilstm_ctc_specaug`, `src.train_custom_model --specaugment`). It changes one thing compared with the
baseline: masks on the training features. No noise is added (`--augment` and `--specaugment` cannot be combined).
It has its own model name, checkpoint folder (`output/models/custom_cnn_bilstm_ctc_specaug/`, git-ignored) and
result tag `test_specaug`.

- **Pre-registered design** (`specaugment` block in `config.yaml`, fixed before training): on the log-Mel features
  of training batches only, after the per-utterance normalization and before the CNN. Per utterance: 2 frequency
  masks of width uniform in [0, 15] Mel bins and 2 time masks of width uniform in [0, min(40, 20 % of the
  utterance's real frames)] frames. Masked values are set to 0 (the normalized mean); padding frames are never
  masked. The masks come from a generator seeded per (seed 42, epoch), so `--resume` reproduces them.
- **Everything else as the baseline:** clean, unmasked val subset for checkpoint selection (val CER), clean
  train-eval subset, same features, architecture, vocabulary, optimizer, schedule, batch size, epochs, early
  stopping and seed. Without `--specaugment` the training code path is unchanged.
- **Evaluation and caveats:** as for the noise-augmentation experiment (same test mixtures, paired bootstrap CI,
  single seed). Outputs: `output/results/test_specaug/`, `output/plots/test_specaug/`.

**Results** (full test set, 15,673 utterances per condition; WER/CER in %; difference = SpecAugment - baseline in
percentage points with the paired bootstrap 95 % CI; every difference is significant, no CI includes 0):

| Condition | WER baseline | WER SpecAug | WER difference [95 % CI] | CER baseline | CER SpecAug | CER difference [95 % CI] |
|---|---|---|---|---|---|---|
| Clean | 6.23 | 1.73 | -4.50 [-4.66, -4.35] | 1.84 | 0.51 | -1.33 [-1.38, -1.28] |
| 20 dB | 17.12 | 8.74 | -8.38 [-8.66, -8.11] | 6.07 | 3.29 | -2.78 [-2.90, -2.65] |
| 10 dB | 39.97 | 30.37 | -9.61 [-9.99, -9.24] | 19.46 | 16.52 | -2.94 [-3.20, -2.69] |
| 5 dB | 59.38 | 51.82 | -7.56 [-7.97, -7.19] | 35.16 | 33.33 | -1.83 [-2.13, -1.53] |
| 0 dB | 78.27 | 73.59 | -4.68 [-5.01, -4.36] | 55.28 | 54.26 | -1.02 [-1.32, -0.73] |

- SpecAugment gives the best clean WER of the three custom models (1.73 %), but under noise it stays close to the
  baseline: the gain shrinks from 8-10 points at 20-10 dB to 4.7 points at 0 dB (73.6 % WER). Most errors at 0 dB
  are deletions (38.7 % deletion rate), like the baseline.
- The better validation numbers (val CER 0.25 % vs 0.43 % for noise augmentation and 0.69 % for the baseline) are on
  clean audio and do not imply noise robustness.
- The run hit the 50-epoch cap (best epoch 49), like the noise-augmentation run; the baseline stopped early at 48.
  Both experiments therefore had the same epoch budget.
- Per noise category, the gain is largest for ShuttingDoor, Typing and Munching (about 11-12 points over all noisy
  conditions) and small for AirConditioner and VacuumCleaner (about 2 points). At 0 dB it is not significant for
  AirConditioner, and VacuumCleaner is significantly worse than the baseline (+1.5 points [0.7, 2.2]).
- Speed is unchanged (RTFx 1668, peak GPU memory 0.23 GB, Tesla T4).
- Tables: `output/results/test_specaug/comparison_by_condition.csv`, `comparison_by_noise_category.csv`, plus its
  own `src.evaluate` / `src.analysis` tables; plots in `output/plots/test_specaug/`; training curves in
  `output/plots/training/custom_cnn_bilstm_ctc_specaug/`; a row in `model_comparison.csv`.

**Noise augmentation (E1) vs SpecAugment (E2)** (`src.compare_experiments`; same utterances and mixtures, difference
= E2 - E1 in percentage points with the paired bootstrap 95 % CI, same settings as `src.compare_aug`; every
difference is significant):

| Condition | WER baseline | WER E1 noise aug | WER E2 SpecAug | WER E2 - E1 [95 % CI] | CER E2 - E1 [95 % CI] |
|---|---|---|---|---|---|
| Clean | 6.23 | 3.92 | 1.73 | -2.19 [-2.32, -2.04] | -0.72 [-0.77, -0.67] |
| 20 dB | 17.12 | 4.37 | 8.74 | +4.37 [4.11, 4.64] | +1.93 [1.80, 2.07] |
| 10 dB | 39.97 | 5.53 | 30.37 | +24.84 [24.29, 25.34] | +14.74 [14.36, 15.14] |
| 5 dB | 59.38 | 7.39 | 51.82 | +44.44 [43.85, 45.01] | +30.84 [30.35, 31.30] |
| 0 dB | 78.27 | 12.37 | 73.59 | +61.22 [60.66, 61.85] | +49.58 [49.10, 50.11] |
| All noisy | 48.69 | 7.41 | 41.13 | +33.72 [33.40, 34.04] | +24.27 [24.02, 24.54] |

- Noise augmentation is by far the more noise-robust model: from 20 dB down, E1 beats E2 at every SNR, and the gap
  grows as the noise gets louder. SpecAugment is better only on clean speech.
- The comparison is not fully even: E1 trains on noise from the same 6 categories as the test noise (different
  recordings), while E2 sees no noise at all. E1's advantage is about these noise types, not unseen noise.
- Single seed per experiment; training variance between runs is not measured.
- Outputs: `output/results/experiments/summary_by_condition.csv`, `e2_vs_e1_by_condition.csv`,
  `comparison_info.json`; plot `output/plots/experiments/wer_vs_snr_experiments.png` (baseline, E1 and E2).

```bash
python -m src.train_custom_model --specaugment --out-dir output/models/custom_cnn_bilstm_ctc_specaug    # Kaggle T4
python -m src.inference --models custom_cnn_bilstm_ctc_specaug --split test --tag-suffix specaug        # Kaggle T4
python -m src.compare_aug --model custom_cnn_bilstm_ctc_specaug --tag test_specaug                     # laptop
python -m src.evaluate --tag test_specaug                                                              # laptop
python -m src.analysis --tag test_specaug                                                              # laptop
python -m src.compare_experiments                                                                      # laptop
```

After inference, put `predictions_test_specaug_custom_cnn_bilstm_ctc_specaug.csv` and
`run_test_specaug_custom_cnn_bilstm_ctc_specaug.json` in `output/predictions/`, then run the commands above.

**All five models in one plot** (`python -m src.plot_all_models`, laptop): baseline, E1, E2, Wav2Vec2 and Whisper,
WER and CER per noise level, copied from the existing `summary_by_model_condition.csv` tables of tags `test`,
`test_aug` and `test_specaug` (no rescoring). Outputs: `output/results/comparison/all_models_by_condition.csv`,
`output/plots/comparison/wer_vs_snr_all_models.png` and `cer_vs_snr_all_models.png`.

#### User testing (draft)

> **Draft, pending coordination with the app developer.** The protocol (app, participants, tasks, models compared,
> date) is still to be decided.

- In the repo: `report/shared/user_testing/ratings_template.csv` (rating 1-5 per task, optional comment), the
  participant scripts `scripts/P01.txt` ... and the Google Form generator `create_google_form.gs`. The protocol,
  reading texts and questionnaire are kept outside the repo, with the organizers.
- Consent: every participant is told what is recorded and how it is stored, agrees before starting and can stop at
  any time. Signed consent forms stay offline with the organizers.
- **Anonymization:** participants appear only as `P01`, `P02`, ... in every file. No names, e-mail addresses, phone
  numbers or other personal data, and no audio recordings of participants, are committed. Any link between IDs and
  people stays offline.

### Datasets

| Dataset | Used for | Not used for |
|---|---|---|
| [Indonesian-ASR-11-Class-Dataset](https://huggingface.co/datasets/Atika88/Indonesian-ASR-11-Class-Dataset) (CC BY 4.0, DOI 10.57967/hf/10345) | Indonesian speech, reference transcripts, speaker metadata, official speaker-disjoint `train/val/test` splits | Noise bank |
| [MS-SNSD](https://github.com/microsoft/MS-SNSD) (`noise_train/`, `noise_test/`) | Environmental (non-speech) noise for controlled mixing | Speech or Indonesian transcripts |

- Raw data are **not** committed. Download them with step 1 of the [Pipeline](#pipeline):
  - speech goes to `data/raw/indonesia_asr/`, and the category tar files are extracted there so `audio_path` in the metadata resolves
  - noise goes to `data/raw/ms_snsd/` (sparse clone of the two noise folders only)
  - the resolved version is written to `DOWNLOAD_INFO.json` in each folder
- MS-SNSD licence (per its README): the noise comes from Freesound (CC0) and DEMAND (CC BY-SA 3.0); the source of each file is not specified upstream.
- `metadata/dataset_metadata_public.csv` is the source of truth for paths, transcripts, speakers and splits. Official splits are never reshuffled.
- The 132 synthetic repair files (`is_synthetic == True`) are excluded from the primary evaluation (`speech_audit.exclude_synthetic`).
- Speech-like noise categories (`Babble`, `NeighborSpeaking`, `AirportAnnouncements`) are excluded. In `noise_test` the neighbour recordings are named `Neighbor_*.wav`; they are mapped to `NeighborSpeaking` and excluded too. Ambience categories that may contain background talk (Cafe, Restaurant, Station, ...) stay in `review` and are not used; they only exist in `noise_train`.
- Music is out of scope (`noise_audit.include_music: false`); the study covers non-speech environmental noise only.
- Checkpoints were verified on Hugging Face before use: both accept 16 kHz mono input through their official processor, list Indonesian (`id`) as a supported language, and are openly licensed (`indonesian-nlp/wav2vec2-large-xlsr-indonesian` Apache-2.0, `openai/whisper-large-v3` Apache-2.0). The exact versions are pinned by their Hugging Face commit in `config.yaml` (Wav2Vec2 `68fbcbd`, Whisper Large-v3 `06f233f`) and written to every `run_*.json`.
- Evaluation uses the `noise_test` pool. `noise_train` is reserved for the optional noise-augmentation experiment and for the validation development subset (same six categories). No noise file appears in both pools, and test noise is never used for a protocol or checkpoint decision.
- The corpus is prompted/read speech with a fixed sentence inventory (213 distinct sentences, and every test sentence also appears in the training split); conclusions are limited to this corpus and the selected noise conditions.

#### Audit results

Audit run on all 104,500 speech files and 179 noise files (`speech_audit_summary.json`, `noise_manifest.csv`).

| Split | Speakers | Files | Invalid | Eligible for the primary experiment |
|---|---|---|---|---|
| train | 28 | 73,150 | 41 | 72,987 |
| val | 6 | 15,675 | 2 | 15,665 |
| test | 3 human (M4, M8, M12) + 1 synthetic | 15,675 | 0 | 15,673 |

- Every file is readable, non-empty, 16 kHz mono and has a transcript. Duration: median 4.5 s, 99.9th percentile 11.3 s, maximum 206 s.
- Files outside the audit thresholds were flagged `review` and resolved by the documented rules in `speech_audit.auto_review`
  instead of per-file listening:
  - *Clipping* (1,138 files, mild: median 0.25 % clipped samples, concentrated in a few recording sessions): accepted below 1 %, excluded at 1 % or more (32 files, all in train).
  - *Duration 1.5–15 s or speaking rate 5–30 characters/s* (26 files): the speaking rate is recomputed over the active-speech span. Between 3 and 30 characters/s the file is accepted (it only had extra silence); otherwise it is excluded (11 files: extra or wrong content, or truncated audio).
- `audit_flags` lists every automatic flag a file received. `exclusion_reason` is filled only for files that are not valid.
  Decisions in `manual_review_decisions.csv` override the rules.
- Noise used for evaluation: 29 `noise_test` files in 6 categories (AirConditioner 9, Munching 7, ShuttingDoor 8,
  CopyMachine 2, Typing 2, VacuumCleaner 1). Byte-identical noise files are detected: `noise_train/AirConditioner_2` and
  `noise_train/SqueakyChair_3` are the same recording with different labels, so both are excluded. Two evaluation files
  flagged by the speech check (see Limitations) are excluded as a precaution.

#### Manifests

Manifests are tables (CSV) that list every file with its details; the scripts read them instead of scanning folders.
They are in `data/processed/manifests/`. The large ones are git-ignored and regenerated by the scripts.

| File | Content |
|---|---|
| `speech_manifest_raw.csv` | Metadata projection: audio_path, transcript, speaker_id, official_split, duration_sec, sample_rate, is_synthetic |
| `speech_manifest.csv` | The raw manifest plus audit statistics, `quality_status` (valid/review/invalid), `audit_flags`, `auto_review` (rule decision with measured values), `exclusion_reason`, `eligible_primary` |
| `noise_manifest.csv` | noise_path, noise_category, duration_sec, sample_rate, quality_status, audit_flags, exclusion_reason, `content_md5` / `duplicate_of` (byte-identical files), provenance_note |
| `manual_review_decisions.csv` | Manual overrides of the audit: `manifest,id,decision,note` |
| `noise_speech_check.csv` | Valid noise files screened for speech with Wav2Vec2: transcript, letters per second, `speech_suspected` |
| `conditions_<split>[_pilot].csv` | One row per utterance and condition: noise file, offset, seed, target/achieved SNR, output gain, clipping flags. Every noisy waveform is regenerated from it |
| `speech_audit_summary.json` | Duration/RMS distribution, status counts, auto-review counts, flags raised, exclusion reasons |

### Repository structure

```
data/
  raw/indonesia_asr/        # HF dataset snapshot + extracted audio (not committed)
  raw/ms_snsd/              # sparse clone of MS-SNSD noise folders (not committed)
  processed/manifests/      # audit, split, pairing and SNR manifests
  processed/pilot_cache/    # optional pilot WAVs for listening (not committed)
notebooks/
  exploration.ipynb         # dataset audit and EDA
  experiments.ipynb         # listen to pilot mixtures
  kaggle/                   # one folder per Kaggle notebook, with its kernel-metadata.json:
    data/                   #   data download and audit (copy of the run's code)
    train_cnn_bilstm_ctc/   #   baseline training (copy of the run's code)
    full_test/              #   full test of the three models (copy of the run's code)
    train_cnn_bilstm_ctc_aug/   # noise-augmented training
    infer_cnn_bilstm_ctc_aug/   # test inference of the augmented model
    train_cnn_bilstm_ctc_specaug/   # SpecAugment training
    infer_cnn_bilstm_ctc_specaug/   # test inference of the SpecAugment model
src/
  data_loader.py            # download, metadata, audio loading, manifests
  audio_validation.py       # integrity, duration, silence/RMS, clipping, valid/review/invalid
  preprocessing.py          # deterministic text normalization
  noise_mixing.py           # noise selection, SNR mixing, achieved-SNR verification
  model_loader.py           # all models behind one transcribe() interface
  custom_cnn_bilstm_ctc.py  # custom model architecture
  train_custom_model.py     # training on the official train split (val for selection)
  inference.py              # predictions, runtime and configuration per model
  evaluate.py               # WER, CER, degradation, RTFx, tables and plots
  analysis.py               # error types, paired model differences, noise ranking, per speaker
  utils.py                  # config, seeds, logging, environment info, final-results guard
  check_protected.py        # sha256 check of the final results (write / verify)
  plot_training.py          # training curves from history.csv
  generalization_gap.py     # best.pt on a train subset vs. the val subset
  model_comparison.py       # size, cost, accuracy and speed of all models
  latency_benchmark.py      # batch-1 chunk latency on val audio (laptop)
  kaggle_setup.py           # data download and audit for the extension notebooks on Kaggle
  compare_aug.py            # augmented or SpecAugment vs. baseline model on the same test mixtures
  compare_experiments.py    # noise augmentation vs. SpecAugment vs. baseline (E1 vs E2)
  plot_all_models.py        # WER/CER vs SNR of all five models from the summary tables
app/                        # real-time application (python -m app.server)
  server.py                 # FastAPI server, WebSocket streaming, evaluation and history endpoints
  streaming.py              # VAD segmentation, partial and final decoding
  models.py                 # app model registry (APP_MODELS)
  recap.py                  # session files to tables and plots for the report
  static/                   # browser UI
  start_local.bat           # run the app locally
  share.bat, share.ps1      # run the app with a temporary public link (Cloudflare quick tunnel)
config/config.yaml          # all experiment settings
output/
  predictions/              # predictions and run metadata per tag (test_pilot, test, test_aug, test_specaug)
  results/                  # result tables per tag
  results/comparison/       # model comparison table
  results/experiments/      # E1 vs E2 head-to-head
  results/latency/          # latency benchmark (laptop)
  plots/                    # plots per tag
  plots/training/           # training curves
  training/                 # training record of the custom model and the generalization-gap check
  kaggle/                   # status, pilot check and configuration of the Kaggle full test
  PROTECTED_SHA256.txt      # sha256 of every final result file and of the baseline best.pt
  models/, logs/            # checkpoints and logs (not committed)
tests/                      # unit tests: normalization, SNR mixing, metrics, resume, analysis, config, guards
report/
  figures/                  # report figures (system architecture)
  shared/user_testing/      # ratings template, participant scripts, Google Form generator
```

The final reports and presentation also go in `report/`; their tables and figures come from `output/`.

### Pipeline

Run all commands from the repository root. Steps 5 and 6 were run on Kaggle for the full study (see above).

```bash
# 0. Unit tests (no data or GPU needed)
python -m pytest -q tests

# 1. Download data
python -m src.data_loader download-speech                      # all categories (~134 h of audio)
#    or: python -m src.data_loader download-speech --categories Declarative   (quick start)
python -m src.data_loader download-noise

# 2. Build raw manifests (speech + noise) and check speaker-disjoint splits
python -m src.data_loader build-manifests

# 3. Audit. Inspect the duration distribution first, then set thresholds in config.yaml
python -m src.audio_validation --target speech --summary-only
python -m src.audio_validation --target all                    # ~13 min for the full corpus
python -m src.audio_validation --target noise-speech           # screen valid noise files for speech (Wav2Vec2)
#    To override a decision, add a row to data/processed/manifests/manual_review_decisions.csv and re-run the audit.

# 4. Pilot (small training batch): 30 test utterances, all SNRs
python -m src.noise_mixing build-pairs --split test --pilot
python -m src.noise_mixing export-pilot                         # WAVs for listening
python -m src.inference --pilot --models wav2vec2 whisper
python -m src.evaluate --pilot --models wav2vec2 whisper

# 5. Train the custom model (train split; val for early stopping/checkpoint selection)
python -m src.train_custom_model [--max-hours H]
#    an interrupted run continues with --resume (after the last finished epoch)
python -m src.inference --pilot --models custom_cnn_bilstm_ctc
python -m src.evaluate --pilot
python -m src.analysis --pilot

# 6. Full comparison
python -m src.noise_mixing build-pairs --split test
python -m src.inference --allow-final-overwrite [--max-hours H] # an interrupted run continues with --resume
python -m src.evaluate --allow-final-overwrite                  # tag test is protected: refused without the flag
python -m src.analysis

# 7. Extension (course deliverables, no training; run on the laptop)
python -m src.check_protected verify                            # before and after: final results unchanged
python -m src.plot_training
python -m src.generalization_gap                              # --model custom_cnn_bilstm_ctc_aug / _specaug for E1 / E2
python -m src.model_comparison
python -m src.latency_benchmark
python -m src.epoch_tables                                      # per-epoch tables of every training run
python -m src.plot_all_models                                   # WER/CER vs SNR of all five models
```

`src.inference` and `src.evaluate` refuse to write tag `test`, which holds the final results, unless
`--allow-final-overwrite` is given. `src.train_custom_model --out-dir DIR` writes checkpoints to `DIR` (default: the
baseline folder `output/models/custom_cnn_bilstm_ctc/`); a new run refuses to start when `DIR` already holds a
`best.pt`. New training runs log `val_loss` and train WER/CER/loss on a fixed 2,000-utterance training subset
(`train_eval_*` columns in `history.csv`).

### Experimental protocol

**Noise mixing** (`src/noise_mixing.py`)
- `SNR(dB) = 10·log10(P_speech / P_noise)`. Speech power is measured over active-speech frames (25 ms / 10 ms frames within 40 dB of the loudest frame). Noise power is measured over the full added segment.
- The noise segment is cropped (or tiled if shorter) from a seeded offset. The same noise file and offset are reused for every SNR of an utterance.
- Noise categories are assigned round-robin so each category gets a similar number of utterances.
- Clipping protection (`mixing.gain_scope: utterance`): impulsive noise (Typing, CopyMachine, Munching) can push a mixture above full scale. One output gain per utterance, taken from its loudest mixture, is applied to speech and noise in all five conditions, clean included. The SNR is unchanged and the speech component is identical across conditions, so conditions differ only in noise level. In the full test, 8,581 of 15,673 utterances were attenuated (at most −27.5 dB). The gain is recorded per row.
- The achieved SNR is recalculated for every mixture and checked against a 0.1 dB tolerance (full test: maximum error 0.0000 dB, no residual clipping).
- Mixing is deterministic and on the fly. The conditions manifest stores the noise file, offset, seed, target/achieved SNR, gain and clipping flags.

**Fair comparison**
- All models use the same test utterances, noise segments, SNR targets and normalization. `evaluate.py` scores only rows present for every model.
- The pretrained models are not fine-tuned in the primary experiment. The custom model uses only the training split. The validation split is used for checkpoint selection, and the test set is not used for tuning.
- Every noisy variant stays in its utterance's official split.
- Whisper is Large-v3 as planned; the smaller fallback of plan 7.3 was not needed.

**Custom CNN-BiLSTM-CTC decisions** (frozen before training; `config.yaml` → `models.custom_cnn_bilstm_ctc`, `src/custom_cnn_bilstm_ctc.py`)
- Input: 80-bin log-Mel filterbank, 16 kHz, 25 ms window (`n_fft` 400), 10 ms hop, per-utterance normalization.
- Tokens: character vocabulary built from the normalized training transcripts; index 0 is the CTC blank.
- Acoustic model (4.4 M parameters): two 3×3 Conv2d layers (32, 32 channels; stride (2, 2) then (2, 1), BatchNorm, GELU; strided convolution instead of pooling, so time is downsampled 2×), dropout 0.2, a linear projection to 256, then a 3-layer BiLSTM (256 hidden per direction), linear output.
- Padding: packed sequences with per-utterance output lengths. Decoding: CTC greedy.
- Training: AdamW (lr 5e-4, weight decay 1e-5), one-cycle schedule, batch 16, gradient clipping 5.0, mixed precision, at most 50 epochs, early stopping after 5 epochs without improvement in CER on a fixed-seed 2,000-utterance validation subset.
- Training data are shuffled with seed 42 + epoch number. After every epoch the full training state (model, optimizer, learning-rate schedule, early-stopping counter) is saved to `last.pt`, so an interrupted run continues with `--resume` on the same data order and schedule. A resumed run was checked against an uninterrupted one: the losses agree to the fourth decimal place (GPU arithmetic is not bit-exact).
- Result ([Kaggle notebook](https://www.kaggle.com/code/darrenvincent/train-cnn-bilstm-ctc), T4, all 72,987 training utterances): early stopping after 48 epochs (8.9 min per epoch, 7.1 h), best epoch 43 with validation WER 2.32 % and CER 0.69 %. The validation sentences also occur in the training split, so these numbers are optimistic.

**Text normalization** (`preprocessing.normalize_text`, used for both references and hypotheses): NFKC, lowercase, `%` → `persen`, digits → Indonesian words (`2018` → `dua ribu delapan belas`), hyphens → spaces, accent stripping, punctuation removal, whitespace collapse. No stemming or lemmatization. Original transcripts are never modified.

**Timing:** `time.perf_counter` around model inference with CUDA synchronization. Warm-up batches and waveform generation are excluded. The hardware, the software versions and the Git commit of the code (with `git_code_changed` if `src/` or `config/` had uncommitted changes) are written to `output/predictions/run_*.json`. Predictions are saved after every batch, so a run stopped by a time limit continues with `--resume`.

### Outputs

`<tag>` is `test_pilot` (pilot) or `test` (full test).

- `output/predictions/predictions_<tag>_<model>.csv`: per-utterance hypotheses and timing; `run_<tag>_<model>.json`: model, hardware, software and code version of the run
- `output/results/<tag>/summary_by_model_condition.csv`: WER/CER with 95 % bootstrap CI, ΔWER, relative degradation, RTFx
- `output/results/<tag>/summary_by_model_noise_category.csv` and `model_rank_by_condition.csv`
- `output/results/<tag>/rtfx.csv`: RTFx per model with checkpoint and revision, precision, device, GPU, batch size, peak GPU memory and library versions
- `output/results/<tag>/accuracy_vs_speed.csv`: WER per condition against RTFx
- `output/results/<tag>/clean_mismatch_candidates.csv`: possible transcript/audio mismatches (reported, not excluded)
- `output/results/<tag>/analysis/`: error types, paired model differences, noise-category ranking, per-speaker WER, examples and the longest outputs (`src.analysis`)
- `output/plots/<tag>/`: WER and CER vs SNR, WER degradation, WER heatmap by noise category, accuracy vs speed, error types
- `output/kaggle/`: `TEST_STATUS.json`, `PILOT_CHECK.json` and the configuration of the Kaggle full test
- `data/processed/manifests/noise_speech_check.csv`: valid noise files screened for speech (letters per second that Wav2Vec2 transcribes; flagged at 4 or more)

### Limitations

- This is a practical comparison between a custom model trained on this corpus and two pretrained models used without fine-tuning, not an architecture-only comparison with identical training exposure. Fine-tuning or noise-augmented training, if done later, is reported as a separate secondary experiment.
- The speech is prompted/read, and every test sentence also occurs in the training split. The custom model has therefore seen the test sentences (spoken by other speakers), while the pretrained models have not. These results do not measure open-vocabulary or spontaneous-speech performance.
- The test split has only three human speakers, all male (M4, M8, M12). Results may not transfer to female speakers. All six clean utterances that every model gets badly wrong (`clean_mismatch_candidates.csv`) are from M8.
- The bootstrap confidence intervals treat utterances as independent although they share 3 speakers and 209 sentences, so they are optimistic. Small gaps, such as the 0.5 pp between CTC and Wav2Vec2 at 10 dB, should be read as ties.
- The references write "dimana" where the pretrained models usually write the standard "di mana" (2.4 % of utterances, about 0.4 pp clean WER for Whisper and Wav2Vec2). The normalization was fixed before any results and is not adjusted afterwards; no ranking changes.
- The noise conditions are limited to six audited MS-SNSD categories, one of which (VacuumCleaner) has a single recording. The noise is added digitally, not recorded together with the speech.
- Deviation from the plan (sections 5, 5.1, 5.2): files were not checked by listening. Automatic checks are used instead:
  - Speech-like noise is excluded by category, and speech review cases are resolved by the documented rules above.
  - Transcript/audio mismatches: `src.evaluate` lists clean utterances whose CER is at least 30 % for every model in `clean_mismatch_candidates.csv` (full test: 6 utterances, reported, not removed).
  - Speech inside the noise files: Wav2Vec2 transcribes every valid noise file (`--target noise-speech`). Wav2Vec2 also outputs letters for pure noise, so the threshold (4 letters per second) was calibrated on the 57 MS-SNSD files that certainly contain speech: it catches 91 % of them. The speech in those files is English, so counting Indonesian words does not work. Result: 11 of 112 valid noise files are flagged, 2 of them in the evaluation pool (`noise_test/AirConditioner_3` and `noise_test/Munching_6`). Rule: every flagged evaluation file is excluded as a precaution (recorded in `manual_review_decisions.csv`), leaving 29 evaluation noise files. Flagged `noise_train` files are only reported; that pool is not used in the primary experiment.
- RTFx compares practical set-ups: each model ran at a batch size and precision that fit and are efficient on the T4 (CTC fp32 batch 16, Wav2Vec2 fp32 batch 8, Whisper fp16 batch 16). Wav2Vec2 transcripts are not bit-identical between GPUs (147 of 150 pilot rows identical, same WER).

### References

- Indonesian-ASR-11-Class-Dataset, DOI [10.57967/hf/10345](https://doi.org/10.57967/hf/10345)
- C. K. A. Reddy et al., "A Scalable Noisy Speech Dataset and Online Subjective Test Framework," Interspeech 2019 (MS-SNSD)
- [indonesian-nlp/wav2vec2-large-xlsr-indonesian](https://huggingface.co/indonesian-nlp/wav2vec2-large-xlsr-indonesian)
- [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3)
- [JiWER](https://github.com/jitsi/jiwer)
