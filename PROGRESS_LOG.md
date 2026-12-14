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

### 2026-12-14 11:46
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/results/` (`session_selection.csv`, `build_results.py`, `per_task.csv`, `summary_by_task.csv`, `summary_by_participant.csv`, `errors.csv`, `questionnaire.csv`, `results.md`), `app/models.py`
- **Deskripsi:** Hasil user testing (5 peserta, Whisper, 13 Des) dan kuesioner (14 Des). Label task di app sering tidak diganti, jadi tiap take dicocokkan ke naskahnya berdasarkan isi; untuk task yang diulang dipakai take terakhir (daftar di `session_selection.csv`). Hasil: WER/CER T1 (tenang) 14,2/7,1 %, T2 (bising) 28,2/13,9 %, T3 (bebas) 29,5/15,3 %, total 24,2/12,3 %; latency awal 1531 ms, update 901 ms, final 2020 ms, RTF 0,19. Kuesioner (1-5): kemudahan 4,4, kecepatan 4,6, kualitas 4,2, kepuasan 4,6; mau memakai: Ya 1, Mungkin 3, Tidak 1. Hanya ID peserta (tanpa nama, tanpa timestamp, tanpa audio). Filter halusinasi Whisper juga menangkap varian "Terima kasih kerena menonton" (muncul di sesi P02).

### 2026-12-14 12:22
- **Branch:** `rafif-dev`
- **File:** `app/static/app.js`, `app/static/index.html`, `app/static/style.css`
- **Deskripsi:** Iterasi dari masukan user testing. (1) Masukan P02: Riwayat punya kotak centang per sesi, tombol "Hapus terpilih (n)", dan "Download terpilih (n)" untuk ZIP sesi yang dicentang. (2) Masukan P04: hasil evaluasi WER/CER disimpan ke Riwayat (menempel ke sesinya, atau sebagai entri "Evaluasi" sendiri), dengan badge WER di daftar serta WER/CER, S/D/I dan naskah referensi di detail; upload rekaman di tab Evaluasi kini juga masuk Riwayat. Perbaikan: atribut `hidden` selalu menyembunyikan elemen (sebelumnya kalah oleh gaya tombol). Dicek di browser (Edge headless): centang 2 dari 3 sesi lalu hapus, simpan evaluasi lalu buka di Riwayat. 103 tes lulus.

### 2026-12-14 13:01
- **Branch:** `rafif-dev`
- **File:** -
- **Deskripsi:** Keputusan: kerja SR (PROGRESS_LOG, hasil user testing, fitur Riwayat terbaru, filter halusinasi) tetap di `rafif-dev`; belum digabung dengan `dev_darren` dan tidak ada PR baru, karena `dev_darren` (fokus DL) menghapus dokumen kuliah dari repo. Rencana berikutnya: draft laporan SR Bab 1-8, AI Usage Log dan Declaration, opsional uji teknis kalimat dataset vs kalimat baru, opsional PR khusus kode `app/` bila tim butuh.

### 2026-12-10 20:15
- **Branch:** `rafif-dev`
- **File:** -
- **Deskripsi:** PR #6 di-merge oleh Maesticc ke `dev_darren` (merge commit `1489e60`). `rafif-dev` di-fast-forward ke `dev_darren` agar kerja berikutnya mulai dari versi terbaru; `dev_darren` di fork pribadi ikut diperbarui. `main` belum diperbarui (PR `dev_darren` -> `main` oleh tim).

### 2026-12-10 20:08
- **Branch:** `rafif-dev`
- **File:** -
- **Deskripsi:** Membuka PR #6 `rafif-dev` -> `dev_darren` (aplikasi real-time, script rekap, materi user testing). Review dan merge oleh tim.

### 2026-12-10 20:02
- **Branch:** `rafif-dev`
- **File:** (merge `origin/dev_darren`)
- **Deskripsi:** Sinkron dengan `dev_darren`: 9 commit tim (eksperimen noise aug E1, SpecAugment E2, hasil test, kurva training, tabel per-epoch, latency benchmark, dokumentasi di README) digabung ke `rafif-dev` tanpa konflik. Diverifikasi: 103 tes lulus, ketiga checkpoint CTC dimuat dan berjalan di app. Cadangan sebelum sinkron: branch lokal `backup/rafif-dev-before-sync`.

### 2026-12-10 19:53
- **Branch:** `rafif-dev`
- **File:** `app/models.py`, `tests/test_app_models.py`
- **Deskripsi:** Filter halusinasi Whisper: frasa penutup video ("Terima kasih sudah/telah menonton", "jangan lupa subscribe", "sampai jumpa di video", "subtitle oleh") selalu dihapus; "Terima kasih" yang berdiri sendiri dihapus hanya jika segmennya < 0,6 detik atau puncaknya < -35 dBFS (diam/napas). Dicek pada sesi nyata: 2 halusinasi terhapus, segmen ucapan asli tidak berubah. 1 tes baru, total 53 lulus.

### 2026-12-10 19:50
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `tests/test_app_server.py`
- **Deskripsi:** Perbaikan: pemutar rekaman di Riwayat tidak muncul karena endpoint `/api/session-audio` menolak request HEAD (405) yang dipakai untuk mengecek ada/tidaknya rekaman. Endpoint kini menerima GET dan HEAD.

### 2026-12-10 19:46
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `app/static/app.js`, `app/static/style.css`, `tests/test_app_server.py`
- **Deskripsi:** Pemutar audio di tab Riwayat untuk sesi yang disimpan dengan "Simpan audio". Endpoint `GET /api/session-audio` membuat salinan MP3 terkompresi (cache di `output/realtime_sessions/preview/`) agar ringan diputar; WAV asli tidak diubah. Perbaikan bug: dua sesi yang selesai di detik yang sama kini mendapat nama file berbeda (sebelumnya file kedua menimpa yang pertama). 1 tes baru, total 52 lulus.

### 2026-12-10 19:41
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `app/static/index.html`, `app/static/app.js`, `app/static/style.css`, `tests/test_app_server.py`
- **Deskripsi:** Fitur opsional "Simpan audio" (default mati, hanya dengan izin peserta): rekaman mikrofon sesi live disimpan sebagai WAV 16 kHz mono di samping file sesi (`output/realtime_sessions/`, tidak di-commit) dan dicatat di `audio_file`; ikut dalam ZIP "Download semua". Tujuan: perbandingan model yang adil (rekaman sama diputar ke semua model) dan analisis error. Perbaikan 2-3 sebelumnya (awal ucapan tidak hilang, resample 16 kHz) sudah dicek di browser dan aman. 1 tes baru, total 51 lulus.

### 2026-12-10 19:37
- **Branch:** `rafif-dev`
- **File:** `app/static/app.js`
- **Deskripsi:** Label perangkat di halaman Live kini menampilkan sample rate mikrofon (`mic 16 kHz` = resample oleh browser aktif; `mic 48 kHz`/`44.1 kHz` = fallback ke resample di worklet).

### 2026-12-10 19:34
- **Branch:** `rafif-dev`
- **File:** `config/config.yaml`, `app/static/app.js`
- **Deskripsi:** Tiga perbaikan audio dari review tim: (1) `vad_min_dbfs` -50 -> -65 agar suara pelan dari mic laptop tidak terpotong (simulasi: desis ruangan -70/-60/-55 dBFS tidak memicu segmen; suara pelan -48 dBFS tetap terdeteksi selama 10 dB di atas noise); (2) mikrofon direkam sejak tombol ditekan dan audio selama model dimuat disimpan lalu dikirim saat model siap, sehingga awal ucapan tidak hilang (maks. 60 detik); (3) AudioContext 16 kHz agar browser me-resample dengan filter anti-aliasing, dengan cadangan ke sample rate perangkat. Perbaikan 2-3 belum dites di browser.

### 2026-12-10 19:23
- **Branch:** `rafif-dev`
- **File:** `app/recap.py`, `tests/test_recap.py`, `README.md`, `.gitignore`
- **Deskripsi:** Script rekap hasil (`python -m app.recap`): membaca file sesi (folder atau ZIP dari tab Riwayat) dan menghasilkan sessions.csv, by_task.csv, by_model.csv, errors.csv, summary.md, serta grafik WER per peserta/task dan latency per peserta; opsional menggabungkan ekspor Google Form (`--ratings`) per ID peserta. WER/CER dihitung corpus-level. Output di `output/realtime_recap/` (tidak di-commit). 2 tes baru, total 50 lulus.

### 2026-12-10 19:16
- **Branch:** `rafif-dev`
- **File:** `app/models.py`, `app/static/app.js`
- **Deskripsi:** Atas saran tim, aplikasi hanya menampilkan satu model CTC: CNN-BiLSTM-CTC (noise aug), yang paling tahan noise di test set tim. Baseline dan SpecAugment disembunyikan (checkpoint dan config tetap, bisa ditampilkan lagi lewat `APP_MODELS`). Pilihan model: Whisper, Wav2Vec2, CNN-BiLSTM-CTC (noise aug).

### 2026-12-10 19:11
- **Branch:** `rafif-dev`
- **File:** `app/models.py`
- **Deskripsi:** Urutan pilihan model di aplikasi: Whisper, Wav2Vec2, CNN-BiLSTM-CTC, CTC + noise aug, CTC + SpecAugment.

### 2026-12-10 18:49
- **Branch:** `rafif-dev`
- **File:** `config/config.yaml`, `app/models.py`, `app/server.py`, `app/static/app.js`, `app/static/style.css`
- **Deskripsi:** Model ketiga hasil training tim dipasang: CTC + SpecAugment (sha256 7f28d650..., epoch 49, val CER 0,25 %) di `output/models/custom_cnn_bilstm_ctc_specaug/best.pt` (tidak di-commit), path di `realtime.ctc_specaug_checkpoint`. Tiga model CNN-BiLSTM-CTC hasil training tim (baseline, noise aug, SpecAugment) ditandai warna cyan di pilihan model.

### 2026-12-10 15:44
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/gform_banner.svg`, `gform_banner.png`
- **Deskripsi:** Banner header Google Form 1600x400 bergaya aplikasi (latar galaksi, ikon mikrofon lime, gelombang suara).

### 2026-12-10 15:07
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/create_google_form.gs`
- **Deskripsi:** Script Google Apps Script yang membuat kuesioner user testing sebagai Google Form: ID peserta, 4 skala 1-5 (kemudahan, kecepatan, kualitas transkripsi, kepuasan), 1 pilihan (mau memakai?), 1 esai (saran). Tanpa pengumpulan email.

### 2026-12-10 14:33
- **Branch:** `rafif-dev`
- **File:** `PROGRESS_LOG.md`
- **Deskripsi:** Fork pribadi dibuat (atas izin pemilik repo): https://github.com/Rafifdiya/Evaluating-Noise-Robustness-in-Indonesian-ASR. Remote lokal: `origin` = repo tim (Maesticc), `mine` = fork. Repo tim tetap repo utama; perubahan yang sudah final tetap masuk lewat PR ke `dev_darren`. Maesticc diundang sebagai kolaborator fork.

### 2026-12-10 12:29
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `app/static/index.html`, `app/static/app.js`, `app/static/style.css`, `tests/test_app_server.py`
- **Deskripsi:** Tombol 'Download semua' di Riwayat: semua file sesi di riwayat dikemas jadi satu ZIP (endpoint `POST /api/sessions-zip`, hanya file di folder sesi, file yang tidak ada dilewati). Diuji dengan file sesi nyata (download satuan dan ZIP berhasil); 48 tes lulus. Download yang gagal sebelumnya karena server masih versi lama (perlu restart).

### 2026-12-10 12:10
- **Branch:** `rafif-dev`
- **File:** `app/static/app.js`
- **Deskripsi:** Tombol Bersihkan kini mengembalikan status ke Idle, durasi ke 00:00, dan judul ke 'Siap merekam' (sebelumnya status tetap 'Selesai' dan durasi lama tetap tampil); diabaikan saat merekam/menyelesaikan.

### 2026-12-10 11:52
- **Branch:** `rafif-dev`
- **File:** `app/static/index.html`, `app/static/app.js`, `app/static/style.css`, `app/server.py`, `tests/test_app_server.py`
- **Deskripsi:** Halaman Riwayat: tombol per sesi untuk download file sesi JSON (pilih folder lewat dialog Simpan di Chrome/Edge, atau download biasa), ganti nama, dan hapus, plus tombol Hapus semua. Hapus hanya dari riwayat browser; file sesi di laptop tetap. Endpoint baru `GET /api/session` hanya melayani file di folder sesi (diuji, termasuk penolakan path di luar folder). Tombol animasi latar dibuat ringkas di layar < 1600 px agar tidak menutupi dock.

### 2026-12-10 11:50
- **Branch:** `rafif-dev`
- **File:** `app/models.py`, `tests/test_app_models.py`
- **Deskripsi:** Pengaman loop halusinasi Whisper di aplikasi (ditemukan saat uji coba: satu kata diulang puluhan kali dan decode 11 detik): batas token per decode sesuai durasi audio (8 token/detik, min 16) dan pengulangan kata/frasa berturut-turut dibatasi 6 kali. Kode eksperimen di src/ tidak diubah. 5 tes baru, total 46 lulus.

### 2026-12-10 11:46
- **Branch:** `rafif-dev`
- **File:** `app/static/app.js`, `app/static/style.css`
- **Deskripsi:** Tombol rekam dikunci (disabled) selama model dimuat dan selama segmen terakhir diselesaikan, sehingga klik ganda tidak lagi memulai rekaman sendiri. Saat stop, mikrofon dan tampilan langsung berhenti; finalisasi berjalan di belakang dengan status 'Menyelesaikan…'.

### 2026-12-10 11:43
- **Branch:** `rafif-dev`
- **File:** `app/start_local.bat`, `app/share.ps1`
- **Deskripsi:** Launcher memuat Whisper saat server dinyalakan (`--preload whisper`) agar sesi pertama tidak menunggu; browser dibuka otomatis setelah server siap; batas tunggu start 180 detik.

### 2026-12-10 11:34
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/scripts/P01.txt` - `P05.txt`
- **Deskripsi:** Setiap naskah peserta dibagi tiga bagian lanjutan (T1 ruang tenang, T2 ruang bising, T3 bebas), masing-masing 25-33 kata atau sekitar 10-15 detik dibaca.

### 2026-12-10 11:30
- **Branch:** `rafif-dev`
- **File:** `app/share.bat`, `app/start_local.bat`, `README.md`
- **Deskripsi:** Launcher double-click: `share.bat` (app + link publik) dan `start_local.bat` (app lokal, browser terbuka otomatis).

### 2026-12-10 11:28
- **Branch:** `rafif-dev`
- **File:** `app/share.ps1`, `README.md`, `.gitignore`, `deploy/huggingface/` (dihapus)
- **Deskripsi:** Link publik via Cloudflare quick tunnel: `.\app\share.ps1` menjalankan server dan membuka link HTTPS sementara (diuji: API dan WebSocket streaming lewat link publik berhasil). File deploy Hugging Face dihapus karena Docker Space kini berbayar dan CPU gratis tidak tersedia.

### 2026-12-10 11:24
- **Branch:** `rafif-dev`
- **File:** `deploy/huggingface/` (Dockerfile, requirements-space.txt, SPACE_README.md, build_space.ps1), `.gitignore`
- **Deskripsi:** Persiapan deploy online ke Hugging Face Spaces (Docker, CPU gratis): script menyusun folder Space dari app/src/config, checkpoint CTC opsional (-IncludeCheckpoints, via Git LFS, perlu izin tim). Folder hasil build `deploy/huggingface/dist/` tidak di-commit. Belum diunggah; build Docker belum diuji lokal (Docker tidak terpasang).

### 2026-12-10 11:23
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/scripts/P01.txt`, `P03.txt`
- **Deskripsi:** Tema naskah P01 diganti dari biologi ke otomotif (mesin empat tak) dan P03 dari fisika ke kuliner (teknik dasar memasak).

### 2026-12-10 11:21
- **Branch:** `rafif-dev`
- **File:** `report/shared/user_testing/scripts/P01.txt` - `P05.txt`
- **Deskripsi:** Lima naskah bacaan berbeda (satu per peserta, 44-47 kata, sekitar 15-20 detik dibaca) bertema materi kuliah/sekolah: biologi, sejarah, fisika, ekonomi, pemrograman. Berisi angka, nama, dan istilah untuk analisis error.

### 2026-12-10 11:15
- **Branch:** `rafif-dev`
- **File:** `config/config.yaml`, `app/models.py`, `app/server.py`
- **Deskripsi:** Checkpoint CNN-BiLSTM-CTC dari tim dipasang secara lokal (tidak di-commit): baseline (sha256 4222c1ba...) di `output/models/custom_cnn_bilstm_ctc/best.pt` dan noise-aug (ac150a69...) di `output/models/custom_cnn_bilstm_ctc_aug/best.pt`. Model `ctc_aug` (CTC + noise aug) ditambahkan ke aplikasi sebagai pilihan keempat; path diatur di `realtime.ctc_aug_checkpoint`.

### 2026-12-10 02:05
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`
- **Deskripsi:** Aurora latar diredupkan (brightness 70%).

### 2026-12-10 02:04
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`
- **Deskripsi:** Animasi latar dipercepat: aurora bergerak lebih jauh (siklus 9 dtk), bintang berkelip lebih cepat dan bergeser pelan diagonal secara terus-menerus.

### 2026-12-10 02:03
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`
- **Deskripsi:** Animasi latar kini sepenuhnya diatur tombol on/off (aturan CSS reduced-motion yang menimpa tombol dihapus); gerak aurora dan kelip bintang dipercepat agar terlihat.

### 2026-12-10 02:02
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`
- **Deskripsi:** Semua ukuran font diperbesar 12% khusus layar desktop (lebar > 1024 px) lewat variabel `--fs`; ukuran elemen UI lain dan tampilan HP/tablet tidak berubah.

### 2026-12-10 02:02
- **Branch:** `rafif-dev`
- **File:** `app/static/style.css`, `app/static/index.html`, `app/static/app.js`
- **Deskripsi:** Latar belakang lime diganti latar kosmik (bintang + aurora lime/hijau/biru, CSS saja) dan tombol on/off animasi latar di pojok kanan bawah (tersimpan di browser, default mati jika sistem diatur kurangi animasi).

### 2026-12-10 01:56
- **Branch:** `rafif-dev`
- **File:** `app/static/index.html`, `app/static/app.js`, `app/static/style.css`
- **Deskripsi:** Tombol Upload audio di halaman Live: file rekaman ditranskripsi dengan model terpilih dan hasilnya tampil di timeline, panel transkrip, statistik, dan riwayat (tetap juga tersedia di tab Evaluasi). Toolbar HP jadi grid 2x2.

### 2026-12-10 01:53
- **Branch:** `rafif-dev`
- **File:** `app/static/index.html`, `app/static/style.css`
- **Deskripsi:** Halaman dan tab Tentang dihapus dari aplikasi.

### 2026-12-10 01:51
- **Branch:** `rafif-dev`
- **File:** `report/figures/system_architecture.svg`, `report/figures/system_architecture.png`
- **Deskripsi:** Diagram arsitektur sistem aplikasi real-time (browser, server lokal, StreamingTranscriber, model ASR, endpoint evaluasi, logger sesi) untuk laporan SR; SVG bisa diedit, PNG 2880x1720.

### 2026-12-10 01:28
- **Branch:** `rafif-dev`
- **File:** `app/server.py`, `app/static/*`, `tests/test_app_server.py`, `report/shared/user_testing/protocol.md`, `report/shared/user_testing/reading_texts.md`, `README.md`, `requirements.txt`
- **Deskripsi:** Paket user testing: field ID peserta + task di app (masuk nama dan isi file sesi), skor WER/CER tersimpan ke file sesi, upload rekaman (.wav/.mp3/.flac/.ogg) lewat pipeline streaming yang sama lalu dihitung WER/CER terhadap naskah, protokol testing (task T1-T3, observasi, kuesioner 4 skala form SR) dan 4 teks bacaan. Uji upload MP3 di GPU: RTF 0.22. 41 tes lulus.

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
