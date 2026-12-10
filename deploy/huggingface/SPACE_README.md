---
title: Live Transcribe Indonesian ASR
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

Real-time Indonesian speech recognition for live lecture transcription (Whisper-small, Wav2Vec2 XLSR Indonesian and a CNN-BiLSTM-CTC trained in the project).

Runs on CPU: Wav2Vec2 and the CTC models are near real time; Whisper is slower here than on a local GPU.
Session files are temporary on this Space. Measurements for the report come from the local GPU setup.
