# Evaluating Noise Robustness in Indonesian ASR

A project that tests how well Indonesian speech-to-text works in noisy rooms, with an app that turns your voice
into text while you speak.

---

## About the project

- **Problem:** speech-to-text makes many more mistakes when there is background noise, like an air conditioner,
  typing or a door closing. This happens a lot in classrooms.
- **For whom:** students who want to follow a lecture as live text.
- **What we did:** built our own speech-to-text model, compared it with two ready-made models, and made a live app.

## Features

- Trains our own speech-to-text model in three versions.
- Tests five models on clean speech and on speech mixed with noise at four loudness levels.
- Measures how many words each model gets wrong, and how fast it is.
- Live app: shows text while you talk, saves sessions and checks accuracy.

## Pipeline

```text
Dataset → Add noise → Train our model → Test all models → Compare results → Live app
```

## Models

| Model | Type | Why we used it |
|---|---|---|
| Our model, basic | Built and trained by us | Starting point to compare against |
| Our model, trained with noise | Built and trained by us | To see if hearing noise during training helps |
| Our model, SpecAugment | Built and trained by us | To see if hiding small parts of the sound during training helps |
| Wav2Vec2 | Ready-made, Indonesian | A well-known free model for comparison |
| Whisper-small | Ready-made, many languages | A well-known model that is small and fast enough for live text |

We first tested the bigger Whisper Large-v3, but it is too heavy for a live app, so we use Whisper-small instead.
See [Side test: Whisper Large-v3](#side-test-whisper-large-v3).

Our model is small (4.4 million settings). It reads a picture of the sound (a spectrogram), finds patterns in it and
writes out the letters it hears.

- **Noise augmentation:** the model trains on speech mixed with noise, so it copes better with noise.
- **SpecAugment:** small parts of the sound picture are hidden during training. The model gets very accurate in
  quiet rooms, but not better in noise.
- **Inference:** using a finished model to turn speech into text, without learning anything new.

Training and testing ran on [Kaggle](https://www.kaggle.com) with a free Tesla T4 graphics card. The notebooks are
in `notebooks/kaggle/`.

| Model | Kaggle notebook |
|---|---|
| Our model, basic | [Train basic model](https://www.kaggle.com/code/darrenvincent/train-cnn-bilstm-ctc) |
| Our model, trained with noise | [Train with noise](https://www.kaggle.com/code/darrenvincent/aol-dl-train-cnn-bilstm-ctc-aug) |
| Our model, SpecAugment | [Train with SpecAugment](https://www.kaggle.com/code/darrenvincent/aol-dl-train-cnn-bilstm-ctc-specaug) |
| Wav2Vec2 | [Full test](https://www.kaggle.com/code/darrenvincent/evaluating-noise-robustness-in-indonesian-asr) |
| Whisper-small | [Test Whisper-small](https://www.kaggle.com/code/darrenvincent/aol-dl-infer-whisper-small) |
| Whisper Large-v3 (side test) | [Full test](https://www.kaggle.com/code/darrenvincent/evaluating-noise-robustness-in-indonesian-asr) |

Wav2Vec2 and Whisper are ready-made and were not trained by us, so their link is the notebook that tested them.

## Project structure

```text
Evaluating-Noise-Robustness-in-Indonesian-ASR/
├── app/                # the live app (server, web page, start scripts)
├── src/                # code to prepare data, train, test and make charts
├── config/config.yaml  # all settings in one file
├── data/processed/     # lists of audio files and noise mixes
├── notebooks/          # notebooks, including the ones run on Kaggle
├── output/             # results, charts and training history
├── report/             # figures, screenshots and user-testing files
├── tests/              # automatic checks for the code
├── README.md
└── requirements.txt    # Python packages to install
```

## How to run the app

**1. What you need:** Windows or Linux, Python 3.12, a microphone, a browser and ideally an NVIDIA graphics card (GPU).

**2. Install:** first install PyTorch for your computer from <https://pytorch.org/get-started/locally/>, then:

```bash
git clone https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR.git
cd Evaluating-Noise-Robustness-in-Indonesian-ASR
python -m venv .venv
.venv\Scripts\activate          # on Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**3. Our model:** it is already in the repo at `output/models/custom_cnn_bilstm_ctc_aug/best.pt`
(the model trained with noise, 17.7 MB). The app uses it automatically, so there is nothing to download.

**4. Start:**

```bash
app\start_local.bat             # Windows: double-click, the browser opens by itself
python -m app.server            # any computer: then open http://127.0.0.1:8000
```

**5. Use:** allow the microphone, pick a model, press record and talk. Press again to stop.

- **Live:** text appears while you talk. Copy it, download it or upload an audio file.
- **Riwayat (History):** past sessions.
- **Evaluasi (Evaluation):** paste the correct text to see which words were wrong.

**6. Share (optional):** `app\share.bat` gives a temporary link so others can use the app. It needs `cloudflared`
(`winget install Cloudflare.cloudflared`).

![Live tab](report/figures/app_live.png)

![Riwayat tab](report/figures/app_history.png)

![Evaluasi tab](report/figures/app_evaluation.png)

## Results

We count the **word error rate**: the percentage of words a model gets wrong. Lower is better. "Loud noise" means
the noise is as loud as the voice.

| Model | No noise | Loud noise | Speed |
|---|---|---|---|
| Our model, basic | 6.2 % | 78.3 % | very fast |
| Our model, trained with noise | 3.9 % | **12.4 %** | very fast |
| Our model, SpecAugment | **1.7 %** | 73.6 % | very fast |
| Wav2Vec2 | 31.1 % | 61.8 % | fast |
| Whisper-small | 19.2 % | 55.5 % | fast |

![Word error rate per noise level](output/plots/comparison/wer_vs_snr_all_models.png)

![Delay to turn 2 seconds of speech into text, per model](output/plots/comparison/latency_linear.png)

- Noise makes every model worse.
- Training with noise helps the most: errors in loud noise drop from 78 % to 12 %.
- SpecAugment is best in a quiet room but barely helps in noise.
- Whisper-small is the best ready-made model in loud noise, and it understands any sentence, unlike our model.
- Our model's scores look better than they would on new sentences: see [Limitations](#limitations).

### User testing

5 people used the app (with Whisper-small) for 3 tasks each: reading in a quiet room, reading in a noisy room, and
reading freely.

| Task | Word error rate | Delay until the final text |
|---|---|---|
| Quiet room | 14.2 % | 1.9 s |
| Noisy room | 28.2 % | 2.2 s |
| Free reading | 29.5 % | 2.1 s |
| All | 24.2 % | 2.0 s |

On a 1 to 5 scale, people rated ease of use 4.4, speed 4.6, text quality 4.2 and overall satisfaction 4.6.
Two wishes from the testers (delete several sessions at once, keep the evaluation results) are now in the app's
History page. Full results: `report/shared/user_testing/results/results.md`.

## Dataset

- **Speech:** [Indonesian-ASR-11-Class-Dataset](https://huggingface.co/datasets/Atika88/Indonesian-ASR-11-Class-Dataset)
  (CC BY 4.0: credit it when you reuse it, DOI [10.57967/hf/10345](https://doi.org/10.57967/hf/10345)). 104,500 recordings: 20 speakers each read
  209 Indonesian sentences 25 times (20 × 209 × 25). We use 104,325 recordings from 20 real speakers: 14 for training, 3 for checking and 3 for
  the test, with no overlap. Computer-generated voices (132 recordings) and 43 recordings with audio problems were left out.
- **Noise:** six everyday sounds from [MS-SNSD](https://github.com/microsoft/MS-SNSD): air conditioner, copy
  machine, eating, door closing, typing and vacuum cleaner.

## Things to know before using it

- **Our model only knows 209 sentences.** It fails on new sentences. Use Whisper for normal speech.
- **First start is slow:** Whisper and Wav2Vec2 download once (about 1 GB each, needs internet).
- **Whisper needs a GPU** to keep up with live speech.
- **Background noise is fine**, but very loud noise (as loud as your voice) causes more mistakes. Speak at a normal
  distance from the microphone.
- **Privacy:** speech is turned into text on your own computer, not by an online service. With a share link,
  the audio travels through Cloudflare to your computer. Sessions (and recordings, if
  **Simpan audio** is ticked) are saved in `output/realtime_sessions/`. Record other people only with their
  permission. Anyone with the share link can use the app while it runs.

## Limitations

- The test uses the same 209 sentences as training, only read by different people. So our model scores well in the
  test but fails on new sentences.
- Only three test speakers, all men.
- Noise was added by computer, not recorded in real rooms. Only six kinds of noise.
- Whisper and Wav2Vec2 were used as they are, without extra training.
- We use the smaller Whisper-small for speed. The bigger Whisper Large-v3 makes fewer mistakes but is too slow for
  live use.

## Future development

- Test with new sentences and more speakers, including women.
- Record real noise in real classrooms.
- Train the ready-made models further on Indonesian noisy speech.

## Side test: Whisper Large-v3

Before choosing Whisper-small, we tested the bigger Whisper Large-v3 in exactly the same way. It makes fewer
mistakes, but it is too big and too heavy for a live app, so it is not part of the main comparison.

| | Whisper Large-v3 | Whisper-small (used) |
|---|---|---|
| Size | 1.5 billion settings | 242 million settings |
| Mistakes, no noise | 4.8 % | 19.2 % |
| Mistakes, loud noise | 21.9 % | 55.5 % |
| Time for 2 seconds of speech (laptop) | about 8 seconds | about 0.5 seconds |

Large-v3 needs about 8 seconds for every 2 seconds of speech, so live text would fall further and further behind.
All its files (predictions, results and charts) are kept apart in `output/whisper_large_v3/`.
