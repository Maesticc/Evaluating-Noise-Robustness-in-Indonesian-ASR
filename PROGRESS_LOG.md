# Progress Log

Catatan perubahan pada branch `rafif-dev`. Entri terbaru di atas.

## Template

```
### YYYY-MM-DD HH:MM
- **Branch:** <nama-branch>
- **File:** <file yang diubah>
- **Deskripsi:** <ringkasan singkat perubahan>
```

---

### 2026-12-10 01:18
- **Branch:** `rafif-dev`
- **File:** `app/models.py`, `app/server.py`, `app/static/app.js`, `config/config.yaml`, `src/custom_cnn_bilstm_ctc.py`, `.gitignore`
- **Deskripsi:** Masukan tim: Whisper-small jadi model default (revision dikunci `973afd2`), Wav2Vec2 ditambahkan sebagai pembanding (uji GPU: update p50 37 ms, RTF 0.04), checkpoint CTC dimuat dengan `weights_only=True`, `output/realtime_sessions/` masuk `.gitignore` (bisa berisi ucapan peserta). 36 tes lulus.

### 2026-12-09 20:52
- **Branch:** `rafif-dev`
- **File:** `.venv/` (lokal, tidak di-commit), `PROGRESS_LOG.md`
- **Deskripsi:** Virtual environment khusus project dengan PyTorch 2.11.0+cu126 (GPU RTX 4050), total 4.89 GB. 36 tes lulus. Uji Whisper-small di GPU (audio TTS 8.7 s): latency awal p50 779 ms, update p50 623 ms, latency final p50 1364 ms, RTF 0.40 (CPU sebelumnya: ~3100 ms, RTF 1.51).

### 2026-12-09 20:41
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`
- **Deskripsi:** Perbaikan layout responsive (HP/tablet/desktop): bingkai tidak lagi terdorong keluar layar, tampilan HP tanpa bingkai, tombol rekam dan dock menempel di bawah. Dicek dengan screenshot 390/800/1366 px.

### 2026-12-09 20:14
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `app/static/app.js`
- **Deskripsi:** Model tanpa checkpoint (CTC) dinonaktifkan di UI dan Whisper dipilih otomatis; pesan error lebih jelas.

### 2026-12-09 20:09
- **Branch:** `rafif-dev`
- **File:** `app/` (baru), `tests/test_streaming.py`, `config/config.yaml`, `requirements.txt`, `README.md`
- **Deskripsi:** Aplikasi real-time (FastAPI + WebSocket + UI web): streaming mikrofon, VAD, transkrip sementara/final, pilihan model CNN-BiLSTM-CTC dan Whisper, pengukuran latency per sesi, tab Evaluasi WER/CER, riwayat sesi. Tes streaming (5) lulus; uji end-to-end Whisper-small di CPU berhasil tapi RTF ~1.5 (perlu GPU).

### 2026-12-09 19:49
- **Branch:** `rafif-dev`
- **File:** `PROGRESS_LOG.md`
- **Deskripsi:** Membuat branch `rafif-dev` dari `main` dan menambahkan progress log untuk mencatat perubahan.
