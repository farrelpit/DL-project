# ManwgaSpeechBubble Run Findings & Final Audit Report — Comic Speech Bubble Detection

**Tanggal Selesai Eksekusi & Evaluasi:** 13 Desember 2026 (`01:40 UTC` / `08:40 WIB`)  
**Sumber Audit:** Artefak nyata 100% dari Google Drive (`/content/drive/MyDrive/DL_Comic_Detector/`), disinkronkan ke `manwga_outputs/` (`environment_info*.txt`, `eda/*.json`, `analysis/*.csv`, `analysis/*.png`, `experiments/*/training_meta.json`, dan inspeksi visual `error_samples/`)  
**Status Pipeline:** `100% SELESAI` — seluruh 5 eksperimen (`exp0`–`exp4`), Evaluasi Test Set (`Cell 3.1`), Benchmark GPU vs CPU (`Cell 3.2`), Kurva Gabungan (`Cell 3.3`), dan Visual Error Analysis 15 sampel (`Cell 3.4`) lengkap dan konsisten.  
**Peran Dokumen:** ***Source of Truth* resmi untuk run `ManwgaSpeechBubble` (`manwga_v1`)**, menjadi acuan langsung untuk pembaruan **Fase 5 (Aplikasi Web)**, **Fase 6 (Real-World OOD Evaluation & User Testing)**, dan **Fase 7 (Technical Report 10 Bab)**. *(Artefak run 3-dataset sebelumnya tetap terarsip aman di Drive pada `archive_legacy_multidomain/` dan terdokumentasi di `THIRD_RUN_FINDINGS.md`.)*

---

## 1. Environment & Reproducibility Audit (Part 1 & Part 2 Identik)

| Parameter | Nilai Aktual (`part1` & `part2`) |
| :--- | :--- |
| **Platform** | Google Colab (`Linux-6.6.159+-x86_64-with-glibc2.39`) |
| **GPU** | NVIDIA Tesla T4 (`14.56 GB VRAM`, Driver `580.82.07`) |
| **CPU / RAM** | 2 CPU Cores / `12.67 GB` System RAM |
| **Python / PyTorch / CUDA** | Python `3.13.18` / PyTorch `2.14.1+cu130` / CUDA `13.0` / cuDNN `92900` |
| **Ultralytics / Libraries** | `ultralytics 8.4.235`, `roboflow 1.7.5` *(part1)*, `opencv 4.14.0`, `pandas 2.2.3`, `numpy 2.4.6`, `Pillow 13.0.0`, `matplotlib 3.10.0`, `seaborn 0.13.2`, `PyYAML 6.0.4` |
| **Reproducibility Lock** | `SEED = 42`, `deterministic=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `PYTHONHASHSEED=42` |
| **Pembagian Eksekusi Paralel** | **Part 1:** Preprocessing, EDA, `exp0_baseline`, `exp3_highres`, & Evaluasi Akhir (`Cell 3.1`–`3.5`) \| **Part 2:** `exp1_augmentation`, `exp2_color_invariant` *(auto-resumed)*, & `exp4_architecture` |
| **Optimizer Aktual (Ultralytics Auto)** | `MuSGD` dengan `actual_lr0 = 0.03` *(otomatis dipilih Ultralytics `8.4.235` dari `lr0_requested = 0.01`; konsisten di ke-5 eksperimen)* |

---

## 2. Ringkasan Data Preparation, Label Harmonization & EDA (Fase 2)

### A. Akuisisi & Harmonisasi 8 Kelas → 1 Kelas (`0: speech_bubble`)
Sumber tunggal: Roboflow `comicstrans/manwgaspeechbubble:v1` (format YOLOv8, mempertahankan **native split bawaan Roboflow** tanpa *re-split* maupun deduplikasi prefix `.rf.` untuk mencegah *data leakage* dan *false dedup*).

| Split (Native Roboflow) | Raw Images | Skipped Empty | **Clean Images (`%`)** | Raw Boxes | Dropped Boxes (`{3,4,5}`) | **Clean Boxes (`%`)** | Avg Box/Img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** *(pre-aug 3×)* | 23.976 | 1.004 | **22.972** (`95,04%`) | 118.714 | 22.885 | **95.829** (`95,04%`) | 4,17 |
| **Valid** *(asli)* | 907 | 51 | **856** (`3,54%`) | 4.450 | 904 | **3.546** (`3,52%`) | 4,14 |
| **Test** *(asli)* | 358 | 14 | **344** (`1,42%`) | 1.824 | 370 | **1.454** (`1,44%`) | 4,23 |
| **TOTAL** | **25.241** | **1.069** | **24.172** (`100%`) | **124.988** | **24.159** (`19,33%`) | **100.829** (`80,67%`) | **4,17** |

- **Integritas Data:** `0` gambar korup, `0` label hilang, `0` kelas tak dikenal, `0` koordinat invalid/keluar `[0, 1]`, `0` baris rusak.
- **Distribusi 8 Kelas Mentah (`harmonization_audit.json`):**
  - **Disimpan → `0: speech_bubble` (`100.829` box / `80,67%`):** kelas `7` (`speech-bubble`: `46.632`), `1` (`30.168`), `0` (`9.687`), `2` (`9.195`), `6` (`5.147`).
  - **Dibuang (`24.159` box / `19,33%`):** kelas `5` (SFX: `20.065`), `3` (logo/judul/teks melayang: `2.937`), `4` (teks mikro *noisy*: `1.157`).

### B. Dataset Tambahan Khusus `exp2_color_invariant` (`data/manwga_color_aug/`)
Dibangun khusus pada **Train Set saja** (`seed=42`; `val` & `test` tetap mengarah ke `manwga_clean` murni — *zero test leakage*):
- **Color Inversion (`255 - img`):** `3.446` gambar (`15,0%`) — simulasi *dark/black speech bubbles*.
- **Random BGR Tinting (`[0.45, 1.0]`):** `4.594` gambar (`20,0%`) — simulasi *colored solid bubbles*.
- **Original (`manwga_clean`):** `14.932` gambar (`65,0%`).

### C. Temuan Kunci EDA (`eda_summary.json`)
1. **Resolusi Seragam 100% pada `640 × 640 px`:** Seluruh `24.172` gambar (`train`, `valid`, `test`) memiliki lebar dan tinggi tepat `640 × 640 px` (`std = 0.0`, `aspect_ratio = 1.0`).
2. **Distribusi Ukuran Bubble (COCO Size Buckets):**
   - **Large (`≥ 96² px`):** `71,36%` (`train 71,45%`, `valid 69,60%`, `test 70,01%`)
   - **Medium (`32²–96² px`):** `28,51%` (`train 28,42%`, `valid 30,37%`, `test 29,85%`)
   - **Small (`< 32² px`):** hanya **`0,12%`** (`test 0,14%`)
   - Median luas ternormalisasi konsisten di semua split (`train 0,0329`, `valid 0,0313`, `test 0,0314`), median *aspect ratio* `~1,05`, dengan komposisi orientasi seimbang (**Horizontal `41,75%`**, **Persegi `32,22%`**, **Vertikal `26,02%`**) dan median `3` box/halaman (`mean 4,17`, `max 22`).
3. **Temuan Penting — Pergeseran Warna (*Color Shift*) Train vs Val/Test:**
   - **Train:** `75,00%` gambar hitam-putih (`mean_hsv_saturation = 10,57`)
   - **Valid:** `49,42%` hitam-putih (`mean_hsv_saturation = 21,88`) — ~50,6% berwarna
   - **Test:** `55,23%` hitam-putih (`mean_hsv_saturation = 19,54`) — ~44,8% berwarna
   - *Implikasi:* Valid/Test memiliki proporsi halaman berwarna **~2× lebih tinggi** daripada Train, menjelaskan secara langsung mengapa augmentasi HSV + geometris di `exp1` memberikan lonjakan generalisasi yang besar.

---

## 3. Hasil Eksperimen Fase 3 & Evaluasi Test Set Fase 4

### A. Ringkasan Training & Validation Set (`training_meta.json`, `856` gambar Val)

| Eksperimen | Model | Dataset | Aug (`flipud=0.0`) | `imgsz` | Epochs | Best Ep | Val P | Val R | Val mAP@50 | Val mAP@50-95 | Durasi (menit) | Worker |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `exp0_baseline` | `yolov8n` | `manwga_clean` | `no_aug` | 640 | 33 *(early stop)* | 18 | 0.97276 | 0.95488 | 0.97241 | 0.81375 | 139.00 | `part1` |
| `exp1_augmentation` | `yolov8n` | `manwga_clean` | `with_aug` | 640 | 50 | 47 | 0.97164 | 0.97631 | 0.98495 | 0.84325 | 273.30 | `part2` |
| `exp2_color_invariant` | `yolov8n` | `manwga_color_aug` | `with_aug` | 640 | 50 *(resumed)* | 48 | 0.97423 | 0.97010 | 0.98536 | 0.84235 | 283.89 | `part2` |
| `exp3_highres` | `yolov8n` | `manwga_clean` | `with_aug` | 1024 | 50 | 43 | **0.97681** | **0.97800** | 0.98511 | 0.84611 | 666.75 | `part1` |
| **`exp4_architecture`** | **`yolov8s`** | **`manwga_clean`** | **`with_aug`** | **640** | **50** | **45** | 0.97465 | 0.97349 | **0.98601** | **0.84926** | 313.78 | `part2` |

*Total komputasi training 5 eksperimen = `1.676,72 menit` (~`27,95 jam` GPU T4). Selektor otomatis Validation Set (tanpa menyentuh Test Set) memilih `exp1_augmentation` (`manwga_clean`, `with_aug`, Val mAP@50-95 `0.84325`) sedikit di atas `exp2_color_invariant` (`0.84235`) sebagai dasar untuk `exp3` dan `exp4`.*

### B. Evaluasi Resmi Test Set (`experiment_comparison.csv` — `344` gambar bersih, `1.454` box)

| Eksperimen | Model | Dataset | `imgsz` | Precision | Recall | F1-Score | **mAP@50** | **mAP@50-95** | Δ mAP@50-95 vs Exp0 | Size (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n` | `manwga_clean` | 640 | 0.97939 | 0.96080 | 0.97000 | 0.97528 | 0.81219 | — | 6.205 |
| **`exp1_augmentation`** *(Fast Best)* | `yolov8n` | `manwga_clean` | 640 | 0.97925 | 0.97376 | 0.97650 | 0.98653 | 0.84018 | **`+0.02799`** | 6.208 |
| `exp2_color_invariant` | `yolov8n` | `manwga_color_aug` | 640 | 0.97930 | 0.96768 | 0.97345 | 0.98553 | 0.83783 | `+0.02564` | 6.208 |
| `exp3_highres` | `yolov8n` | `manwga_clean` | 1024 | 0.97466 | **0.97873** | 0.97669 | 0.98389 | 0.83978 | `+0.02759` | 6.285 |
| **`exp4_architecture`** *(Overall Best)* | **`yolov8s`** | **`manwga_clean`** | **640** | **0.98132** | 0.97799 | **0.97965** | **0.98731** | **0.84513** | **`+0.03294`** | 21.479 |

### C. Benchmark Komputasi Inferensi (`inference_benchmark.csv` — 50 Gambar Test Set)

| Eksperimen | Model (`imgsz`) | GFLOPs | GPU T4 Total (`ms`) | GPU FPS | Peak VRAM (`MB`) | CPU 2-Core Total (`ms`) | CPU FPS | Size (`MB`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n` (640) | 8.19 | 10.155 | 98.47 | 64.90 | 127.539 | 7.84 | 6.205 |
| `exp1_augmentation` | `yolov8n` (640) | 8.19 | 8.992 | 111.21 | 64.90 | 158.763 | 6.30 | 6.208 |
| `exp2_color_invariant` | `yolov8n` (640) | 8.19 | **8.440** | **118.48** | 64.90 | **124.170** | **8.05** | 6.208 |
| `exp3_highres` | `yolov8n` (1024) | 20.97 | 14.499 | 68.97 | 97.21 | 354.948 | 2.82 | 6.285 |
| `exp4_architecture` | `yolov8s` (640) | 28.64 | 11.227 | 89.07 | 110.51 | 363.697 | 2.75 | 21.479 |

---

## 4. Analisis Perilaku Training, Trade-Off & Visual Error Analysis (Bahan Bab 7)

### A. Analisis Kurva Training (`combined_loss_curves.png` & `combined_map_curves.png`)
1. **Bukti Kuantitatif Overfitting pada `exp0_baseline`:** Tanpa augmentasi online, Train Box Loss turun tajam hingga `< 0,20` dan Train Cls Loss `< 0,15`, sementara Val Box Loss stagnan di `~0,60` dan Val DFL mulai merangkak naik ke `~0,89` → memicu *early stopping* di epoch 33 (`best @ epoch 18`, Test mAP@50-95 `0,81219`).
2. **Efek Regularisasi Augmentasi & `close_mosaic=10`:** Seluruh model beraugmentasi (`exp1`–`exp4`) menunjukkan penurunan Val Loss yang stabil tanpa divergensi. Penurunan tajam Train Loss pada epoch 41 adalah efek `close_mosaic=10` (mematikan Mosaic pada 10 epoch terakhir) untuk memoles akurasi lokalisasi *bounding box* (`best epoch` berada di rentang epoch 43–48).
3. **Mengapa `exp3_highres` (`1024px`) Tidak Mengalahkan `exp1` (`640px`) di Test Set:**
   - Meskipun meraih Recall tertinggi (`0,97873`) dan Val mAP@50-95 sedikit lebih tinggi (`0,84611` vs `0,84325`), pada Test Set `exp3` justru sedikit tertinggal dari `exp1` (`0,83978` vs `0,84018`) dengan Precision terendah (`0,97466`).
   - **Akar Masalah Terbukti oleh EDA:** 100% gambar dataset beresolusi asli `640 × 640 px` dan hanya `0,12%` objek termasuk kategori *small*. Melakukan *upsampling* ke `1024 × 1024` tidak menambah detail spasial baru, tetapi melipatgandakan biaya GFLOPs (`2,56×`), waktu training (`666,75` vs `273,30` menit = `2,44×`), dan latency CPU (`2,24×`).
4. **Analisis `exp2_color_invariant` (`manwga_color_aug`):**
   - Pada Test Set bersih (`manwga_clean`), `exp2` mencatat mAP@50-95 `0,83783` (`-0,00235` dibanding `exp1` `0,84018`).
   - *Interpretasi:* Augmentasi offline 15% inversi penuh + 20% pewarnaan acak sedikit menggeser distribusi warna Train Set terhadap Test Set in-distribution, namun tetap mempertahankan akurasi tinggi (`mAP@50 = 0,98553`) dan berpotensi memberikan keunggulan ketahanan (*robustness*) pada *speech bubble* gelap/berwarna ekstrem di data **Out-of-Distribution (OOD)** Fase 6.
5. **Mengapa `exp4_architecture` (`YOLOv8s @ 640px`) Menang Mutlak:**
   - Menambah kapasitas parameter (`3,01M → 11,14M`) pada resolusi native `640px` menghasilkan Val Box/Cls/DFL Loss terendah di seluruh kurva dan Test Set terbaik di hampir semua metrik (**mAP@50 `0,98731`**, **mAP@50-95 `0,84513`**, **F1 `0,97965`**, **Precision `0,98132`**), dengan waktu training kurang dari separuh `exp3` (`313,78` vs `666,75` menit) dan inferensi GPU lebih cepat (`11,23 ms` vs `14,50 ms`).

### B. Visual Error Analysis pada Model Terbaik (`exp4_architecture` @ `conf=0.25, IoU=0.50`)
Dari `error_analysis_log.csv` (`344` gambar Test Set, `1.454` GT box):
- **Hasil Global:** `TP = 1.436`, `FP = 78`, `FN = 18` (`Total Error = 96`) → Micro Precision **`0,9485`**, Micro Recall **`0,9876`**, Micro F1 **`0,9677`**.
- **Halaman Sempurna (`0 error`):** **`262 / 344` halaman (`76,16%`)** terdeteksi **100% sempurna tanpa satu pun FP maupun FN**.
- **Dominasi Tipe Error:** `81,25%` error adalah **False Positive (`78`)** dan hanya `18,75%` **False Negative (`18`)**; bahkan halaman terburuk (#1) hanya memiliki `total_error = 4`.
- **Inspeksi Visual Top-6 Error Samples (`error_samples/err_rank01`–`06`):**
  1. **Unlabeled Real Dialogue / Chat Bubbles (Annotation Noise):** Pada `err_rank06` (`-311-.jpg`), model mendeteksi bubble dialog nyata `"CITI ASKED ...!?"` (`conf=0.92`) yang terlewat oleh anotator dataset; pada `err_rank04` (`-1266-.jpg`), model mendeteksi balon pesan ponsel `"I'll wait by the ticket gate tomorrow"` (`conf=0.65`) — secara praktis keduanya *berguna* untuk aplikasi penerjemah.
  2. **Merged-Bubble Granularity Mismatch (Pseudo-FN):** Pada `err_rank02` (`-857-.jpg`, `0 FP, 3 FN`), ketiga "FN" bukan teks yang terlewat, melainkan 3 pasang *connected/joined bubbles* yang dianotasi sebagai 2 kotak terpisah di GT tetapi dideteksi model sebagai 1 kotak gabungan utuh (`conf=0.92–0.95`).
  3. **Border / Cropped Empty Panels & Editorial Captions:** Pada `err_rank01` (`-1087-.jpg`), 3 FP (`0.31`, `0.51`, `0.55`) muncul di potongan tepi atas halaman; pada `err_rank06`, teks penutup `"To be continued"` (`0.61`) di tepi bawah. Pola ini dimitigasi langsung di aplikasi Fase 5 melalui **Confidence Default `0.30`–`0.35`**, **Edge-Banner Filter**, dan fail-safe **Skip Empty OCR** (tidak meng-inpaint area kosong).
  4. **Tiny Decorative Chatter & Overlapping SFX Sub-Bubbles:** Pada `err_rank03` (`-1336-.jpg`), 2 FN adalah gelembung coretan latar tanpa huruf (`~~~`); pada `err_rank04` (`0.78 "CLICK"`) & `err_rank05` (`0.77`), sub-bubble kecil yang menempel/bersarang pada bubble utama dimitigasi oleh **Nested-Box Containment Suppression (`IoS ≥ 0.80`)**.

---

## 5. Rekomendasi Model untuk Deployment Aplikasi Fase 5 (`app/models/`)

Berdasarkan bukti empiris akurasi vs *latency* di atas:

| Peran di Aplikasi | Eksperimen Sumber di Drive | File Target (`app/models/`) | Alasan Empiris |
| :--- | :--- | :--- | :--- |
| **1. Default — Accuracy Mode** | `exp4_architecture/weights/best.pt` (`YOLOv8s @ 640px`, `21.48 MB`) | `manwga_exp4_yolov8s_best.pt` *(atau `exp4_yolov8s_best.pt`)* | Pemenang mutlak Test Set (**mAP@50-95 `0.8451`**, **mAP@50 `0.9873`**, **F1 `0.9797`**), Recall `98,76%` @ `conf=0.25`. |
| **2. Fast CPU Mode** | `exp1_augmentation/weights/best.pt` (`YOLOv8n @ 640px`, `6.21 MB`) | `manwga_exp1_yolov8n_best.pt` *(atau `exp1_yolov8n_best.pt`)* | Akurasi terbaik ke-2 (**mAP@50-95 `0.8402`**, selisih hanya `-0,0049` dari `exp4`), **3,5× lebih kecil** & **~2,3× lebih cepat di CPU**. |
| **3. Opsional — Color-Invariant OOD Mode** | `exp2_color_invariant/weights/best.pt` (`YOLOv8n @ 640px`, `6.21 MB`) | `manwga_exp2_color_yolov8n_best.pt` | Sangat cepat di CPU (`124 ms` Colab) & dilatih dengan 15% inversi + 20% tint warna — ideal untuk perbandingan uji ketahanan *dark/colored webtoon* di **Fase 6 OOD Evaluation**. |

---

## 6. Eksperimen Lanjutan `exp5_dark_multidomain_ft` — Remediasi Terarah Bubble Hitam & Multi-Domain

### A. Latar Belakang Diagnosis OOD
Pada pengujian langsung aplikasi Fase 5 terhadap halaman webtoon/komik dunia nyata (termasuk `debug/debug_overlay.png`), ditemukan *failure mode* kritis pada model `ManwgaSpeechBubble` murni (`exp4_architecture` maupun `exp2_color_invariant`):
- `exp4` (`manwga_clean`) gagal mendeteksi bubble hitam **tanpa border (*borderless*)** dan ***smoky/kabut*** (skor Naver smoky dark `0.00` & `0.16`) serta anjlok pada halaman komik Barat ber-*aspect ratio* asli (`Comic mAP@50-95 = 0.2074`).
- `exp2` (`manwga_color_aug`) yang memakai inversi global `255 - img` masih lemah pada bubble hitam *borderless* di latar gelap karena inversi global selalu menciptakan cincin border putih artifisial.

### B. Desain Remediasi (`exp5_dark_bubble_finetune.ipynb`)
- **Warm-Start Fine-Tuning:** Dimulai dari `exp4_architecture/weights/best.pt` (`YOLOv8s`), **`optimizer='AdamW'` eksplisit**, `lr0=0.001`, `lrf=0.05`, `cos_lr=True`, `epochs=25`, `flipud=0.0`, `SEED=42` (`54,82 menit` di Tesla T4, `best @ epoch 25`, Combined Val `mAP@50-95 = 0.8548`).
- **Hybrid Train Set (`6.951` entri, `0` MD5 leakage terhadap `1.894` hash unik seluruh Val/Test kedua benchmark):**
  - `2.400` replay asli `manwga_clean/train` (*anti-forgetting*)
  - `1.386` `PSImera Manga` (1×) + `1.026` `Manhwa-Bubbles` (6×) + `360` `ComicBubbles` (6×) dari `archive_legacy_multidomain/train`
  - `1.779` sampel **Local Bubble-Only Dark/Smoky/Colored Synthesis** (*connected-component interior masking* — hanya menggelapkan isi bubble tanpa border putih artifisial & tanpa mengubah latar panel).

### C. Hasil Evaluasi Head-to-Head 3-Benchmark (`outputs/analysis/exp5_comparison.csv`)

| Model | Manwga Test `mAP@50` | Manwga Test `mAP@50-95` | Legacy Global `50-95` | Legacy Manga | Legacy Manhwa | Legacy Comic | Legacy **Macro-Domain** | **Domain Gap** ↓ | **Dark Stress Recall** | **Dark Stress `mAP@50`** | **Dark Stress `mAP@50-95`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manwga_exp4_v8s` *(Before)* | **0.9873** | **0.8451** | 0.6115 | 0.6234 | 0.7455 | 0.2074 | 0.5254 | 0.5381 | 0.6625 | 0.7210 | 0.3535 |
| `manwga_exp2_color_v8n` | 0.9855 | 0.8378 | 0.5953 | 0.6038 | 0.7335 | 0.2168 | 0.5180 | 0.5168 | 0.7895 | 0.8280 | 0.4094 |
| `legacy_3rd_exp4_v8s` *(Old 2.3k)* | 0.8057 | 0.5059 | 0.8871 | 0.8921 | 0.7866 | **0.8508** | 0.8432 | 0.1055 | 0.6928 | 0.7630 | 0.5465 |
| **`exp5_dark_multidomain_v8s`** | **0.9862** | 0.8258 | **0.8942** | **0.8998** | **0.8071** | 0.8259 | **0.8443** | **0.0927** | **0.9626** | **0.9839** | **0.8645** |

- **Benchmark Inferensi (`exp5_inference_benchmark.csv`, `21.46 MB`):** GPU T4 **`10.75 ms`** (`93.04 FPS`, VRAM `110.5 MB`) | CPU 2-Core **`342.91 ms`** (`2.92 FPS`).
- **Kesimpulan Final Model Produksi:** **`exp5_dark_multidomain_ft` (`manwga_exp5_dark_yolov8s_best.pt`)** ditetapkan sebagai **Model Default Utama Aplikasi Fase 5** karena mempertahankan `Manwga mAP@50 = 0.9862` (`-0.0011` saja), melampaui Third Run pada benchmark multi-domain aslinya (**Macro `0.8443`**, **Manhwa `0.8071`**, **Domain Gap terendah `0.0927`**), sekaligus melonjakkan **Dark/Smoky Stress Test `mAP@50-95` dari `0.3535 → 0.8645` (`+0.5110` / 2,45× lipat)** dan **Recall dari `66,25% → 96,26%` (`+30,01%`)**.
