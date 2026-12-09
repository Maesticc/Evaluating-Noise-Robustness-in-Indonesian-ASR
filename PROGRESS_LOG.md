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
