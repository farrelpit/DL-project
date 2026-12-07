# First Run Findings & Audit Report — Multi-Domain Comic Speech Bubble Detection

**Tanggal Eksekusi First Run:** 2 Desember 2026 (`19:14 WIB` / `12:14 UTC`)  
**Sumber Audit:** Output cell & visualisasi tertanam di `comic_bubble_detection_pipeline.ipynb` (Fase 2 – Fase 4)  
**Status Pipeline:** `100% SELESAI` (`[PASS]` pada Cell 3.5 Audit Kelengkapan Deliverables di `/content/drive/MyDrive/DL_Comic_Detector/`)  
**Tujuan Dokumen:** Mencatat secara jujur, objektif, dan terverifikasi seluruh hasil kuantitatif, temuan ilmiah, pola error visual, serta **bug & isu metodologi kritis** dari eksekusi *First Run* sebagai dasar perbaikan (*Second Run*) maupun penyusunan Technical Report & Deployment.

---

## 1. Environment & Reproducibility Audit

| Parameter | Nilai Aktual (First Run) |
| :--- | :--- |
| **Platform** | Google Colab (`Linux-6.6.159+-x86_64`) |
| **GPU** | NVIDIA Tesla T4 (`14.56 GB VRAM`) |
| **CPU / RAM** | 2 CPU Cores / `12.67 GB` System RAM |
| **Python / PyTorch / CUDA** | Python `3.13.16` / PyTorch `2.14.1+cu130` / CUDA `13.0` / cuDNN `92800` |
| **Ultralytics / Libraries** | `ultralytics 8.4.225`, `datasets 4.8.5`, `roboflow 1.7.4`, `opencv 4.14.0`, `pandas 2.2.3` |
| **Reproducibility Lock** | `SEED = 42`, `deterministic=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `PYTHONHASHSEED=42` |
| **Storage Strategy** | Local SSD staging (`/content/dl_comic_work/`) + arsip `.tar` persisten & seluruh output di Google Drive |

---

## 2. Ringkasan Data Preparation, Harmonization, Cleaning & EDA (Fase 2)

### A. Akuisisi Mentah, Harmonisasi Kelas (`0: speech_bubble`) & Cleaning

| Domain | Sumber Dataset | Raw Images | Raw Boxes | Dropped Boxes (Harmonization) | Removed Corrupt | Removed Exact MD5 Dup | Removed Empty Label | Clean Images (`%`) | Clean Boxes (`%`) | Avg Box/Img |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | `PSImera/manga_bubbles_detect` (HF) | 2.671 | 16.758 | 0 | 0 | 0 | 322 | **2.349** (`77,4%`) | **16.758** (`89,8%`) | 7,1 |
| **Manhwa (Color)** | `manhwabubbles/manhwa-bubbles` (Roboflow) | 659 | 2.650 | 1.389 (`1.264 Bubble-text` + `125 SFX`) | 0 | 3 | 56 | **600** (`19,8%`) | **1.256** (`6,7%`) | 2,1 |
| **Western Comic (Color)** | `comic-speech-bubbles/comicbubbles` (Roboflow) | 90 | 689 | 24 (`in-story-media-text`) | 0 | 3 | 1 | **86** (`2,8%`) | **648** (`3,5%`) | 7,5 |
| **TOTAL** | **3 Domain Gabungan** | **3.420** | **20.097** | **1.413** | **0** | **6** | **379** | **3.035** (`100%`) | **18.662** (`100%`) | **6,15** |

*Catatan tambahan:*
- `14` baris anotasi poligon pada dataset mentah Manhwa berhasil dikonversi otomatis ke *tight bounding box*.
- `0` box invalid (di luar `[0, 1]` atau `w/h <= 0`) dan `0` duplikat box dalam gambar yang sama. Total `22` box ikut terbuang akibat penghapusan 6 gambar duplikat MD5 (`5` Manhwa + `17` Comic).
- **Rasio Ketimpangan Domain (Gambar):** `Manga : Manhwa : Comic = 27,31 : 6,98 : 1,00`.

### B. Audit Overlap Manhwa (`Bubble` vs `Bubble-text`)
- `Bubble-text` (`1.264` box, `47,70%` dari total box mentah Manhwa) muncul bersamaan dengan kelas container (`Bubble`, `System`, `scream`, `square`, `thought`) pada `602` gambar.
- **Metrik Containment `Bubble-text` di dalam Container:** Mean = **`0,9761`**, Median = **`1,0000`**, `Containment >= 0,70` = **`97,71%`**.
- **Metrik IoU:** Mean = **`0,4472`**, Median = **`0,4544`**.
- **Keputusan:** Pembuangan `Bubble-text` (dan `SFX`) tervalidasi secara kuantitatif maupun visual (`manhwa_overlap_check.png`), mencegah kotak *ground truth* bertumpuk (*nested boxes*).

### C. Temuan EDA Geometri Lintas Domain (`eda_bbox_distribution.png`)

| Domain | Median Area Ternormalisasi (`w × h`) | Median Pixel Aspect Ratio (`W_px / H_px`) | Vertikal (`AR < 0,85`) | Persegi (`0,85–1,15`) | Horizontal (`AR > 1,15`) | Median Box/Halaman |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | `0,0175` | **`0,83`** | **52,2%** | 25,9% | 21,9% | 7 |
| **Manhwa (Color)** | **`0,1335`** (~7,6× Manga) | **`2,41`** | ~1% | ~4% | **95,1%** | 2 |
| **Western Comic (Color)** | `0,0117` (terkecil) | **`1,52`** | 13,1% | 17,0% | **69,9%** | 7 |

- Hipotesis perbedaan geometri lintas domain **terkonfirmasi kuat**: Manga didominasi teks vertikal (`AR < 1`), sedangkan Manhwa dan Komik Barat didominasi teks horizontal (`AR > 1`). Selain itu, potongan panel Manhwa (`512×512`) membuat bubble-nya secara proporsional jauh lebih besar dan jarang (`avg 2,1 box/img`) dibandingkan halaman penuh Manga (`avg 7,1`) dan Western Comic (`avg 7,5`).

### D. Stratified Split & Train-Only Oversampling
- **Stratified Split (70/15/15, `seed=42`):** Train = **`2.124`** gambar, Validation = **`455`** gambar (`2.888` box), Test = **`456`** gambar (`2.746` box: Manga `353` img / `2.439` box, Manhwa `90` img / `193` box, Comic `13` img / `114` box).
- **Anti-Leakage MD5:** `0` overlap nama file dan `0` overlap hash MD5 antar Train/Val/Test *(catatan: lihat Temuan Kritis #1 terkait near-duplicate augmentasi offline Roboflow)*.
- **Train-Only Oversampling (`manhwa 4×`, `comic 6×`):** `train_oversampled.txt` berisi **`3.684` entri**, dan terverifikasi dipertahankan penuh oleh Ultralytics 8.4.225 tanpa deduplikasi.

---

## 3. Hasil Eksperimen Fase 3 & Evaluasi Fase 4

### A. Ringkasan Validation Set (Fase 3 — Pemilih Konfigurasi Otomatis)

| Eksperimen | Model | Dataset YAML | `imgsz` | Aug | Epochs | Best Ep | Val P | Val R | Val mAP@50 | Val mAP@50-95 | Durasi (menit) |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n.pt` | `data.yaml` | 640 | `no_aug` | 41 *(early stop)* | 26 | 0.9665 | 0.9278 | 0.9510 | 0.8444 | 25.05 |
| `exp1_augmentation` | `yolov8n.pt` | `data.yaml` | 640 | `with_aug` | 50 | 50 | 0.9682 | 0.9606 | 0.9793 | 0.8779 | **13.76\*** *(bug resume)* |
| `exp2_domain_balance` | `yolov8n.pt` | `data_oversampled.yaml` | 640 | `with_aug` | 50 | 50 | 0.9718 | 0.9557 | 0.9772 | 0.8744 | 57.45 |
| `exp3_highres` | `yolov8n.pt` | `data.yaml` | 1024 | `with_aug` | 50 | 46 | 0.9774 | 0.9574 | 0.9799 | 0.8861 | 71.53 |
| `exp4_architecture` | `yolov8s.pt` | `data.yaml` | 640 | `with_aug` | 50 | 46 | 0.9714 | 0.9650 | 0.9818 | 0.8910 | 40.81 |

> *Catatan Seleksi Otomatis:* Karena `exp1` unggul tipis pada Global Val mAP@50-95 (`0.8779` vs `exp2` `0.8744`), selektor otomatis memilih `data.yaml` (distribusi alami) untuk `exp3_highres` dan `exp4_architecture`.

### B. Evaluasi Test Set Global (`experiment_comparison.csv`)

| Eksperimen | Model | YAML | `imgsz` | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Params | Size (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n` | `data.yaml` | 640 | 0.97137 | 0.91444 | 0.94205 | 0.94935 | 0.84661 | 3.138.003 | 6.186 |
| `exp1_augmentation` | `yolov8n` | `data.yaml` | 640 | **0.97787** | 0.95084 | 0.96417 | 0.97438 | 0.88045 | 3.138.003 | 6.188 |
| `exp2_domain_balance` | `yolov8n` | `data_oversampled.yaml` | 640 | 0.97655 | 0.95193 | 0.96408 | 0.97365 | 0.88106 | 3.138.003 | 6.188 |
| `exp3_highres` | `yolov8n` | `data.yaml` | 1024 | 0.97665 | 0.95950 | 0.96800 | **0.98260** | 0.88941 | 3.138.003 | 6.236 |
| `exp4_architecture` | `yolov8s` | `data.yaml` | 640 | 0.97146 | **0.96683** | **0.96914** | 0.98216 | **0.89579** | 11.135.987 | 21.459 |

### C. Evaluasi Test Set Per-Domain (`domain_performance_comparison.csv`)

| Eksperimen | Manga mAP@50 | Manga mAP@50-95 | Manhwa mAP@50 | Manhwa mAP@50-95 | Comic mAP@50 | Comic mAP@50-95 | Macro-Domain mAP@50-95 | Domain Gap (`max-min`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 0.95019 | 0.86056 | 0.96547 | 0.74675 | 0.90370 | 0.67139 | 0.75957 | 0.18917 |
| `exp1_augmentation` | 0.97403 | 0.88997 | 0.99447 | 0.80627 | 0.98336 | 0.79803 | 0.83142 | 0.09194 |
| `exp2_domain_balance` | 0.97207 | 0.88290 | **0.99945** | **0.87414** | **0.98929** | 0.83346 | **0.86350** | **0.04944** |
| `exp3_highres` | **0.98304** | 0.90105 | 0.98757 | 0.75754 | 0.97023 | 0.82859 | 0.82906 | 0.14351 |
| `exp4_architecture` | 0.98214 | **0.90334** | 0.99790 | 0.82225 | 0.98450 | **0.85033** | 0.85864 | 0.08109 |

### D. Benchmark Komputasi Inferensi (`inference_benchmark.csv` — 50 Gambar Test Set: 21 Manga, 16 Manhwa, 13 Comic)

| Eksperimen | `imgsz` | GPU T4 Total (ms) | GPU T4 FPS | GPU Peak VRAM (MB) | CPU Total (ms) | CPU FPS | Model Size (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 640 | 14.853 | 67.33 | 176.07 | 103.274 | 9.68 | 6.186 |
| `exp1_augmentation` | 640 | **10.189** | **98.15** | 176.07 | 117.751 | 8.49 | 6.188 |
| `exp2_domain_balance` | 640 | 12.684 | 78.84 | 176.07 | **99.276** | **10.07** | 6.188 |
| `exp3_highres` | 1024 | 14.968 | 66.81 | 209.26 | 262.621 | 3.81 | 6.236 |
| `exp4_architecture` | 640 | 12.336 | 81.06 | 222.79 | 278.679 | 3.59 | 21.459 |

---

## 4. Analisis Ilmiah & Pola Error Visual (Siap untuk Bab 6 & 7)

### A. Perilaku Training & Konvergensi (`combined_loss_curves.png` & `combined_map_curves.png`)
1. **Overfitting Jelas di `exp0_baseline`:** Tanpa augmentasi, Train Box Loss anjlok ekstrem hingga `0.1359` dan Train Cls Loss hingga `0.1228`, sedangkan Validation Loss mendatar (bahkan Val Cls Loss mulai naik di epoch 30–41) hingga memicu EarlyStopping di epoch 41 (best epoch 26).
2. **Regularisasi Efektif di `exp1`–`exp4`:** Seluruh skenario dengan augmentasi (`mosaic=1.0`, `degrees=10`, `scale=0.5`, HSV jitter) menunjukkan keselarasan rapat antara Train Loss dan Val Loss serta peningkatan mAP yang konsisten hingga epoch 46–50 (termasuk lompatan akurasi bersih setelah `close_mosaic=10` di epoch 41). Lonjakan loss sementara pada epoch 3–4 (`exp1` & `exp4`) selama fase warmup segera stabil pada epoch 5–6.

### B. Trade-Off Lintas Skenario Eksperimen
1. **Dampak Augmentasi (`exp0 → exp1`):** Lonjakan mAP@50-95 global `+0,0338` (`0.8466 → 0.8805`), Manhwa `+0,0595`, dan Western Comic **`+0,1266`** (`0.6714 → 0.7980`), memangkas *domain gap* sebesar **51%** (`0.1892 → 0.0919`).
2. **Kekuatan Train-Only Oversampling (`exp1 → exp2`) & Jebakan Metrik Global:**
   - Metrik Global Validation menyembunyikan kekuatan `exp2` karena 89% box berasal dari Manga.
   - Pada evaluasi terstratifikasi, `exp2` melambungkan Manhwa (`+0,0679` ke `0.8741`) dan Comic (`+0,0354` ke `0.8335`) dengan kompromi sangat kecil pada Manga (`-0,0071`), menghasilkan **Macro-Domain mAP@50-95 tertinggi (`0.8635`)** dan **Domain Gap terkecil (`0.0494`)** di antara seluruh 5 model—bahkan mengungguli `YOLOv8s` (`0.8586`) dari sisi pemerataan lintas domain, dengan kecepatan CPU **2,8× lebih cepat** (`99,3 ms` vs `278,7 ms`).
3. **Kontra-Intuitif Resolusi Tinggi (`exp1 → exp3`, `1024px`):**
   - Efektif pada Manga (`0.9011`) dan Comic (`0.8286`) yang memiliki bubble kecil dan padat, tetapi **menurunkan performa Manhwa (`0.8063 → 0.7575`, turun `-0,0487`)** karena gambar mentah Manhwa hanya `512×512` dengan bubble sangat besar—upscaling 2× memperburuk ketajaman tepi & keseimbangan skala fitur, sekaligus melipatgandakan latency CPU (2,2× lebih lambat) dan waktu training (71,5 menit).
4. **Kapasitas Arsitektur (`exp1 → exp4`, `YOLOv8s`):**
   - Meraih **Global Test mAP@50-95 tertinggi (`0.8958`)**, Manga tertinggi (`0.9033`), dan Comic tertinggi (`0.8503`), dengan latency GPU T4 masih sangat rendah (`12,3 ms` / 81 FPS), namun jauh lebih berat di CPU (`278,7 ms` / 3,6 FPS) dan 3,5× lebih besar (`21,5 MB`).

### C. Analisis Error Visual (`exp4_architecture`, `conf=0.25`, `IoU>=0.50`)

| Domain | Test Images | Total GT | Total Pred | TP | FP | FN | Total Error | Mean Err/Img | Precision@0.5 | Recall@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga** | 353 | 2.439 | 2.492 | 2.376 | 116 | 63 | 179 | 0.51 | 0.9535 | 0.9742 |
| **Manhwa** | 90 | 193 | 207 | 193 | 14 | **0** | 14 | 0.16 | 0.9324 | **1.0000** |
| **Western Comic** | 13 | 114 | 120 | 112 | 8 | 2 | 10 | 0.77 | 0.9333 | 0.9825 |

**Pola kegagalan utama pada 15 sampel error terburuk (`error_samples/`):**
- **Manga:**
  - `manga_01390` (Err=13: 3 FP, 10 FN): Adegan pasar/jalan padat—banyak GT PSImera sebenarnya berupa **papan nama toko / spanduk teks vertikal non-dialog**.
  - `manga_01532` (Err=8: 1 FP, 7 FN): **Halaman Daftar Isi berbahasa Korea ("너의 이름은")** yang ikut masuk di dataset PSImera dengan teks judul diberi kotak GT.
  - `manga_02378` (Err=5: 2 FP, 3 FN): Sampul/judul chapter bergaya tipografi (`FIGHT 13`) pada latar bergaris.
  - `manga_02312` (Err=4: 0 FP, 4 FN) & `manga_01387` (Err=4: 3 FP, 1 FN): Teks narasi kecil tanpa bingkai di tepi panel dan halaman ultra-padat (`22` bubble, 21/22 terdeteksi).
- **Manhwa (`0 FN`, seluruhnya FP):**
  - `manhwa_00234` (Err=2 FP) & `manhwa_00003` (Err=1 FP): Model mendeteksi **watermark/banner scanlator** (`READ AT RIZZCOMIC.COM`, `CREEPYSCANS.COM`) sebagai bubble.
  - `manhwa_00347` (Err=2 FP): Model mendeteksi **teriakan kerumunan/SFX** (`Kyaaaa~!!`, `Waaaah~!`) pada confidence rendah (`0.29–0.37`).
  - `manhwa_00200` (Err=2 FP): Dua sub-box kecil ber-confidence rendah (`0.42`) di tepi bergerigi bubble utama.
  - `manhwa_00409` (Err=2 FP): Halaman terbalik tempat **teks dialog mengambang tanpa bingkai bubble** ikut diprediksi model.
- **Western Comic (`8 FP, 2 FN`):**
  - `comic_00002` (Err=4: 3 FP, 1 FN), `comic_00034` (Err=3 FP), `comic_00053` (Err=1 FP), `comic_00059` (Err=1 FP): Mayoritas FP berasal dari **catatan kaki editor/penerbit** di bagian bawah halaman dan teks diegetik (`in-story-media-text` yang sebelumnya dibuang saat harmonisasi).

---

## 5. Temuan Kritis, Bug & Limitasi (Wajib Ditindaklanjuti)

### 1. [KRITIS] Indikasi *Near-Duplicate Data Leakage* dari Offline Augmentation Bawaan Roboflow (Terutama Manhwa)
- **Bukti Visual Langsung:**
  - Di `manhwa_overlap_check.png`, **Sample 1, 2, dan 3 adalah 3 versi rotasi/flip dari screenshot identik (`Screenshot-2025-10-14-205116`)**, begitu pula **Sample 4 dan 5 (`Screenshot-2025-10-15-134435`)**.
  - Di `eda_groundtruth_samples.png` dan `error_samples`, banyak gambar Manhwa (`manhwa_00186`, `manhwa_00119`, `manhwa_00234`, `manhwa_00409`) tampak terbalik/miring `512×512` dengan sudut rotasi hitam (dan `manga_00589` pada PSImera tampak ter-mirror horizontal).
- **Akar Masalah:** Dataset mentah Roboflow `manhwa-bubbles` yang terunduh (`659` gambar, padahal base uniknya ~`281` gambar) **sudah mengandung *offline augmentation* bawaan** (penamaan khas `.rf.<hash>`). Karena gambar hasil rotasi/flip memiliki hash MD5 berbeda, deduplikasi MD5 di Cell 1.3 tidak mendeteksinya, sehingga `Stratified Split` di Cell 1.5a memecah varian augmentasi dari screenshot yang sama ke Train, Val, dan Test.
- **Dampak:** Skor Manhwa mAP@50 yang nyaris sempurna (`0.99945`, `0 FN`) di First Run **berpotensi terinflasi oleh kebocoran near-duplicate**, sekaligus membuat Test Set Manhwa berisi gambar terbalik/miring buatan Roboflow (bukan tampilan komik nyata).
- **Rekomendasi Perbaikan (*Second Run*):**
  1. Deduplikasi / filter *offline augmentation* bawaan (atau lakukan **Group Stratified Split** berdasarkan *base filename* sebelum `.rf.<hash>` serta *perceptual hash* / pHash untuk Manga & Manhwa).
  2. Jika *Second Run* tidak dilakukan, wajib mengaudit & melaporkan persentase overlap *base filename* secara transparan serta membuktikan generalisasi lewat **uji Out-of-Distribution (OOD)** di Fase 6.

### 2. [BUG LOG] Durasi Training `exp1_augmentation` Tercatat `13.76 menit` (Tidak Valid)
- **Akar Masalah:** `exp1_augmentation` terputus sekitar epoch 32 lalu dilanjutkan via `[RESUME]` untuk epoch 33–50 (`18 epoch = 0,224 jam ≈ 13,44 menit`). Karena `training_meta.json` masih mencatat `training_time_sec = 0.0` sebelum *disconnect*, `prev_sec` terbaca `0.0`, sehingga durasi `13.76 menit` di `experiment_comparison.csv` **hanya menghitung 18 epoch terakhir** (estimasi total 50 epoch asli ≈ `37–40 menit`).
- **Rekomendasi Perbaikan:**
  - Ambil durasi aktual dari `exp1_augmentation/results.csv` (kolom `time`) atau perbaiki fungsi `run_yolo_experiment` agar saat resume menjumlahkan waktu epoch sebelumnya dari `results.csv` (bukan hanya mengandalkan `training_meta.json`).

### 3. [TRANSPARANSI NON-BLACK-BOX] Override `optimizer='auto'` terhadap `lr0=0.01`
- Log training semua eksperimen menunjukkan:
  > `'optimizer=auto' found, ignoring 'lr0=0.01' and determining best 'optimizer' and 'lr0' automatically -> AdamW(lr=0.002, momentum=0.9, weight_decay=0.0005)`
- Untuk laporan Bab 3 & Bab 5, wajib melaporkan optimizer dan learning rate aktual (**`AdamW`, `lr0=0.002`, `momentum=0.9`**)—atau jika melakukan *Second Run*, tetapkan `optimizer` secara eksplisit agar konfigurasi 100% sesuai spesifikasi.
- Selain itu, pada `exp0_baseline`, Ultralytics v8.4 tetap mengaktifkan default `erasing=0.4` dan `albumentations` minor (`Blur/MedianBlur/ToGray/CLAHE p=0.01`) meskipun augmentasi geometris/mosaic/HSV sudah `0.0`.

### 4. [MINOR] Glitch Dokumentasi Arsitektur, Ukuran Test Comic & Kebersihan Notebook
- **`model_architecture_summary.txt` (Cell 26):** Tercatat `Trainable Parameters: 0 | Gradients: 0` (karena model diperiksa saat mode eval sebelum `.train()`), `Activation Functions: {'SiLU': 1}` (modul SiLU di-share antar blok), dan blok `[Ultralytics Official Summary]` kosong karena `model.info()` memakai logger bukan `stdout`. Untuk Bab 3 laporan, gunakan angka aktual training `nc=1`:
  - `YOLOv8n (nc=1)`: `129` layers (`73` fused), **`3.011.043` params**, **`8,2 GFLOPs`** @640 (`8,6` fused).
  - `YOLOv8s (nc=1)`: `129` layers (`72` fused), **`11.135.987` params**, **`28,6 GFLOPs`** @640 (`28,4` fused).
- **Ukuran Test Set Western Comic sangat kecil (`13 gambar`, `114 box`):** Evaluasi pada 13 halaman memiliki varians statistik tinggi; wajib dicatat sebagai limitasi di Bab 7/8.
- **Kebersihan `.ipynb`:** Cell 3 & Cell 4 (`# TESTING`) masih menampilkan status lama (`BELUM ADA`), sedangkan Cell 18 (`1.4a`), Cell 21 (`1.5a`), dan Cell 22 (`1.5b`) belum menyimpan output cell di file notebook.

---

## 6. File Spesifik di Google Drive yang Perlu Dicek / Diambil

Jika ingin menindaklanjuti hasil First Run tanpa mengunduh seluruh Drive (`/content/drive/MyDrive/DL_Comic_Detector/`), cukup periksa 4 item berikut:
1. **`outputs/experiments/exp1_augmentation/results.csv`** — verifikasi kolom `time` untuk durasi asli 50 epoch `exp1`.
2. **`outputs/eda/eda_summary.json` & `data/split_manifest.csv`** — sumber angka pasti Bab 2 (karena output Cell 1.4a & 1.5a kosong di `.ipynb`).
3. **Daftar nama file di `data/raw/roboflow_manhwa/`** — verifikasi jumlah gambar unik vs augmentasi `.rf.` serta persentase overlap lintas split.
4. **Bobot model (`weights/best.pt`)** — `exp4_architecture` (`21,5 MB`, akurasi global tertinggi & cepat di GPU) vs `exp2_domain_balance` (`6,2 MB`, Macro-Domain tertinggi, Domain Gap terkecil, & 2,8× lebih cepat di CPU).
