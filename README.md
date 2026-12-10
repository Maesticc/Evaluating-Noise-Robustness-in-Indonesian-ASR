# Evaluating Noise Robustness in Indonesian ASR

Speech recognition turns spoken words into text. This project checks how well it works for Indonesian when the room
is noisy, and it includes an app that writes down what you say while you are speaking.

**Contents:** [About the project](#about-the-project) · [Project structure](#project-structure) ·
[Running the app](#running-the-app) · [Results](#results) · [Dataset](#dataset) ·
[Things to know before using it](#things-to-know-before-using-it) · [Limitations](#limitations)

## About the project

**The problem.** Speech-to-text programs make many more mistakes when there is background noise, such as an air
conditioner, typing, a copy machine or a door closing. This happens a lot in classrooms and offices.

**Who it is for.** Students who want to follow what a lecturer or teacher says as live text on a screen.

**What we built.**

- **Our own model**, trained from zero in three versions: a basic version, a version trained with noise added to
  the audio, and a version trained with parts of the audio hidden (called SpecAugment).
- **A comparison** with two well-known ready-made models: Whisper (by OpenAI) and Wav2Vec2.
- **An app** that runs on your own computer and shows the text while you talk.

This project was made for two university courses: Deep Learning (COMP6826001) and Speech Recognition (COMP6822001).

## Project structure

```
Evaluating-Noise-Robustness-in-Indonesian-ASR/
│
├── README.md
├── requirements.txt              # the Python packages you need
│
├── app/                          # the live transcription app
│   ├── server.py                 # starts the app
│   ├── models.py                 # loads Whisper, Wav2Vec2 and our model
│   ├── streaming.py              # cuts live audio into pieces and transcribes them
│   ├── recap.py                  # summarises saved sessions
│   ├── start_local.bat           # double-click to start (Windows)
│   ├── share.bat / share.ps1     # start with a temporary public link
│   └── static/                   # the web page (HTML, CSS, JavaScript)
│
├── src/                          # research code
│   ├── data_loader.py            # reads the dataset
│   ├── noise_mixing.py           # mixes noise into the speech
│   ├── custom_cnn_bilstm_ctc.py  # our model
│   ├── train_custom_model.py     # trains our model
│   ├── inference.py              # runs every model on the test audio
│   ├── evaluate.py               # computes error rates and charts
│   └── ...                       # other helper and analysis scripts
│
├── config/
│   └── config.yaml               # all settings in one file
│
├── data/processed/manifests/     # lists of audio files, splits and noise mixes
│
├── notebooks/
│   ├── exploration.ipynb         # first look at the data
│   ├── experiments.ipynb         # small test runs
│   └── kaggle/                   # notebooks that trained and tested the models on Kaggle
│
├── output/
│   ├── predictions/              # what each model wrote for every test recording
│   ├── results/                  # error-rate tables
│   ├── plots/                    # charts
│   └── training/                 # training history of our models
│
├── report/
│   ├── figures/                  # system diagram and app screenshots
│   └── shared/user_testing/      # user-testing scripts, form and rating template
│
└── tests/                        # automatic checks for the code
```

## Running the app

The app runs on your own computer. Your browser records your voice and sends it to a small program on the same
computer, which turns it into text. Nothing is sent to the internet.

**1. What you need**

- A Windows or Linux computer with Python 3.12.
- An NVIDIA graphics card (GPU) is strongly recommended. Without it, Whisper is too slow to keep up with speech.
- A microphone and an up-to-date web browser.
- An internet connection the first time, to download the ready-made models.

**2. Install**

The app is on the `dev_darren` branch. First install PyTorch for your graphics card (choose your version at
<https://pytorch.org/get-started/locally/>), then the other packages:

```bash
git clone -b dev_darren https://github.com/Maesticc/Evaluating-Noise-Robustness-in-Indonesian-ASR.git
cd Evaluating-Noise-Robustness-in-Indonesian-ASR
python -m venv .venv
.venv\Scripts\activate                 # Windows; on Linux: source .venv/bin/activate
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126   # example for CUDA 12.6
pip install -r requirements.txt
```

**3. Add our trained model (optional)**

Our own model file is not stored on GitHub because of its size. Ask the team for it and put it here:
`output/models/custom_cnn_bilstm_ctc_aug/best.pt`. Without it, the app still works with Whisper and Wav2Vec2.

**4. Start the app**

```bash
app\start_local.bat                     # Windows: double-click it, it opens the browser for you
python -m app.server                    # any computer: then open http://127.0.0.1:8000 in your browser
```

**5. Use it**

1. Allow the browser to use your microphone.
2. Pick a model, press the record button and start talking.
3. The text appears and updates while you speak. It is finalised after a short pause.
4. Press the button again to stop.

The app has three tabs:

- **Live:** the text as you speak. You can copy it, download it as a `.txt` file or upload an audio file instead.
- **Riwayat (History):** your earlier sessions, which you can replay or download.
- **Evaluasi (Evaluation):** paste the correct text to see how many words the app got wrong.

**6. Share with other people (optional)**

Run `app\share.bat` to get a temporary web link, so others can use the app from their own device while your computer
runs it. It needs the free `cloudflared` tool (`winget install Cloudflare.cloudflared`). The link stops working when
you close the script. Only share it with people you trust.

**7. Summarise test sessions (optional)**

`python -m app.recap` turns saved sessions into tables and charts in `output/realtime_recap/`, for example to
summarise a user test.

**Which model should I pick?**

| Model in the app | Best for |
|---|---|
| Whisper | Normal everyday speech. This is the main choice. |
| CNN-BiLSTM-CTC (noise aug) | A demo of our own model. Only works well on sentences from the dataset. |
| Wav2Vec2 | Comparing with a second ready-made model. |

**Screenshots**

Live tab: the text updates while the speaker talks.

![Live tab](report/figures/app_live.png)

Riwayat (History) tab: saved sessions with their timing and recording.

![Riwayat tab](report/figures/app_history.png)

Evaluasi (Evaluation) tab: wrong, missing and extra words are highlighted.

![Evaluasi tab](report/figures/app_evaluation.png)

## Results

We played every test sentence to each model, first without noise and then with noise added at four loudness
levels. We counted the **word error rate**: the percentage of words the model got wrong. Lower is better.
"Loud noise" means the noise is as loud as the voice.

| Model | Size | No noise | Loud noise | Speed |
|---|---|---|---|---|
| Our model, basic | small | 6.2 % | 78.3 % | very fast |
| Our model, trained with noise | small | 3.9 % | **12.4 %** | very fast |
| Our model, SpecAugment | small | **1.7 %** | 73.6 % | very fast |
| Wav2Vec2 (ready-made) | medium | 31.1 % | 61.8 % | fast |
| Whisper Large-v3 (ready-made) | very large | 4.8 % | 21.9 % | slower |

![Word error rate per noise level, all five models](output/plots/comparison/wer_vs_snr_all_models.png)

What this means:

- **Noise makes every model worse**, but some much more than others.
- **Training with noise helps the most.** Our small model went from getting 78 % of words wrong in loud noise to
  only 12 %.
- **SpecAugment** makes our model very accurate in a quiet room, but it barely helps when it is noisy.
- **Whisper** is the most reliable ready-made model, but it is big and slow.
- Be careful with our model's scores: it had already heard the test sentences during training (spoken by other
  people), so the scores look better than they would on new sentences. See [Limitations](#limitations).

## Dataset

- **Speech:** the [Indonesian-ASR-11-Class-Dataset](https://huggingface.co/datasets/Atika88/Indonesian-ASR-11-Class-Dataset)
  (licence CC BY 4.0, DOI [10.57967/hf/10345](https://doi.org/10.57967/hf/10345)). It contains people reading
  Indonesian sentences out loud.
  - 104,500 recordings of **213 different sentences**, each read by many people.
  - The people are split into three groups that never overlap: 28 for training, 6 for checking during training and
    3 for the final test.
  - The final test has 15,673 recordings.
- **Noise:** six everyday sounds from [MS-SNSD](https://github.com/microsoft/MS-SNSD): air conditioner, copy machine,
  eating, door closing, typing and vacuum cleaner. A computer mixed them into the test recordings at four loudness
  levels.

## Things to know before using it

- **Our own model only knows the dataset sentences.** It learned just 213 sentences, so it gets almost everything
  wrong when you say something new. Use Whisper for normal speech.
- **The first start takes longer.** Whisper and Wav2Vec2 are downloaded once (about 1 GB each). After that they load
  from your computer.
- **Whisper needs a graphics card (GPU)** to keep up with live speech.
- **Speak clearly in a quiet room**, at a normal distance from the microphone. Allow the browser to use the
  microphone when it asks.
- **Your privacy.**
  - Everything runs on your own computer. Your voice is not sent to any online service.
  - Sessions are saved on the computer that runs the app (`output/realtime_sessions/`). If **Simpan audio** (save
    audio) is ticked, the recording is saved too. Only record other people with their permission.
  - Anyone who has the share link can use the app while it is running.
- **The results only apply to this dataset** and these six kinds of noise. See [Limitations](#limitations).
- **Credit the dataset.** The speech data uses the CC BY 4.0 licence, so you must mention it when you reuse it. See
  [Dataset](#dataset).

## Limitations

- **Same sentences.** The test used the same 213 sentences as training, read by different people. That is why our
  model scores well in the test but fails on new sentences, for example in the app.
- **Few test speakers.** Only three people, all men, are in the final test.
- **Artificial noise.** The noise was added by a computer, not recorded in real noisy rooms, and only six kinds were
  used.
- **No extra training for the ready-made models.** Whisper and Wav2Vec2 were used as they are.
- **A smaller Whisper in the app.** The app uses Whisper-small, because Whisper Large-v3 is too slow for live use.
- **Speed depends on the computer.** Speed was measured on a Kaggle T4 graphics card and one laptop. Other computers
  will be faster or slower.
