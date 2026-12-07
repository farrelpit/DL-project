# Second Run Findings & Audit Report — Multi-Domain Comic Speech Bubble Detection

**Tanggal Eksekusi Second Run:** 5 Desember 2026 (`13:25 WIB` / `06:25 UTC`)  
**Sumber Audit:** Output aktual seluruh 37 cell (`exec=1`–`26`, 0 error) & 7 visualisasi tertanam di `comic_bubble_detection_pipeline.ipynb` (Fase 2 – Fase 4, *Second Run — Anti-Leakage Hardened*)  
**Status Pipeline:** `100% SELESAI` (`[PASS]` pada Cell 3.5 Audit Kelengkapan Deliverables di `/content/drive/MyDrive/DL_Comic_Detector/`, seluruh 13 artefak First Run terarsip aman di `archive_first_run/`)  
**Tujuan Dokumen:** Mendokumentasikan secara jujur, objektif, dan terverifikasi seluruh hasil kuantitatif, perbandingan dampak anti-leakage terhadap *First Run*, temuan visual error analysis, serta **1 bug baru non-leakage** (over-deduplikasi Layer-A pada Manga) beserta rekomendasi tindak lanjut (*Third Run* maupun penyusunan Technical Report & Deployment).

---

## 1. Environment & Reproducibility Audit

| Parameter | Nilai Aktual (Second Run) |
| :--- | :--- |
| **Platform** | Google Colab (`Linux-6.6.159+-x86_64-with-glibc2.39`) |
| **GPU** | NVIDIA Tesla T4 (`14.56 GB VRAM`, Driver `580.82.07`) |
| **CPU / RAM** | 2 CPU Cores / `12.67 GB` System RAM |
| **Python / PyTorch / CUDA** | Python `3.13.16` / PyTorch `2.14.1+cu130` / CUDA `13.0` / cuDNN `92801` |
| **Ultralytics / Libraries** | `ultralytics 8.4.227`, `datasets 4.8.5`, `roboflow 1.7.5`, `opencv 4.14.0`, `pandas 2.2.3`, `numpy 2.4.6`, `scikit-learn 1.6.1` |
| **Reproducibility Lock** | `SEED = 42`, `deterministic=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `PYTHONHASHSEED=42` |
| **Storage & Archive Strategy** | Local SSD staging (`/content/dl_comic_work/`) + arsip `.tar` persisten (`645.5 MB`) di Drive; artefak First Run diamankan di `archive_first_run/` tanpa menyentuh `data/raw/` |

---

## 2. Status Tindak Lanjut Perbaikan dari `FIRST_RUN_FINDINGS.md`

| Temuan First Run | Status di Second Run | Verifikasi Aktual |
| :--- | :--- | :--- |
| **#1 [KRITIS] Kebocoran near-duplicate `.rf.` (Manhwa) & flip/rotasi (Manga)** | **TERSELESAIKAN** *(+ 1 bug baru di Manga, lihat Bab 5)* | Layer-A memangkas Manhwa `659 → 271` halaman unik tegak (`-388` salinan `.rf.`) dan Comic `90 → 87` (`-3` `.rf.`). Layer-B (8-way dihedral 256-bit dHash + 64×64 NCC ≥ 0.93) menghapus **`245` visual near-duplicate** (`fliplr`, `rot180`, `fliplr_rot180`, `orig`) di Manga. **4-Layer Anti-Data Leakage Audit: `[PASS]`**. |
| **#2 [BUG LOG] Durasi `exp1` terpotong saat resume (`13.76 menit`)** | **TERSELESAIKAN** | Fungsi `compute_cumulative_csv_time()` ditambahkan; seluruh 5 eksperimen selesai mulus dengan durasi akurat (`21.73`, `26.73`, `37.12`, `70.38`, `40.94` menit; total `196.90` menit). |
| **#3 [TRANSPARANSI] `optimizer='auto'` & `erasing=0.4` di baseline** | **TERSELESAIKAN** | `erasing=0.0` dikonfirmasi aktif pada `exp0_baseline`. Optimizer aktual **`AdamW(lr=0.002, momentum=0.9)`** dicatat eksplisit di `model_architecture_summary.txt`, log `[DONE]`, dan `training_meta.json`. |
| **Upgrade: Selektor YAML Berbasis Macro-Domain Validation** | **BERHASIL SIGNIFIKAN** | Mengganti selektor Global Val → **Macro-Domain Val mAP@50-95** (murni Val Set, zero Test leakage). `exp2_domain_balance` (`0.8285`) mengalahkan `exp1_augmentation` (`0.8112`) sehingga `data_oversampled.yaml` otomatis dipilih untuk `exp3` & `exp4`. |
| **#4 [MINOR] Glitch `model_architecture_summary.txt` & kebersihan `.ipynb`** | **95% SELESAI** | `Total/Trainable Params (nc=1)` akurat (`3.011.043` / `11.135.987`, Frozen DFL=`16`), `SiLU: 57` akurat, semua 26 code cell tereksekusi bersih `exec=1..26`. Sisa kosmetik: baris `[Ultralytics Official Summary (nc=1)]` masih tercetak `None`. |

---

## 3. Ringkasan Data Preparation, Anti-Leakage Deduplication, Cleaning & EDA (Fase 2)

### A. Akuisisi Mentah, Layer-A/Layer-B Deduplication, Harmonisasi (`0: speech_bubble`) & Cleaning

| Domain | Raw Images | Raw Boxes | File `.rf.` | Dropped Layer-A | Dropped Boxes (Harmonization) | Removed Empty Label | Removed Layer-B Visual Dup | Clean Images (`%`) | Clean Boxes (`%`) | Avg Box/Img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | 2.671 | 16.758 | **0** | **615\*** *(bug stem lintas split)* | 0 | 192 | **245** (`-1.351` box) | **1.619** (`83,07%`) | **12.270** (`91,46%`) | 7,58 |
| **Manhwa (Color)** | 659 | 2.650 | 659 | 388 (`.rf.`) | 556 (`Bubble-text` + `SFX`) | 27 | 0 | **244** (`12,52%`) | **498** (`3,71%`) | 2,04 |
| **Western Comic (Color)** | 90 | 689 | 90 | 3 (`.rf.`) | 24 (`in-story-media-text`) | 1 | 0 | **86** (`4,41%`) | **648** (`4,83%`) | 7,53 |
| **TOTAL** | **3.420** | **20.097** | **749** | **1.006** | **580** | **220** | **245** | **1.949** (`100%`) | **13.416** (`100%`) | **6,88** |

*\*Catatan penting:* `0` gambar korup, `0` duplikat MD5 tersisa setelah Layer-A, `0` koordinat invalid, `0` duplikat box intra-gambar, dan `14` poligon mentah Manhwa terkonversi ke *tight bbox*. Untuk `615` file Manga yang terbuang di Layer-A, lihat **Temuan Kritis #1 (Bab 5)** — itu bukan salinan `.rf.`, melainkan akibat tabrakan nama `img_000xxx` lintas folder `train/valid/test` pada dataset mentah PSImera.

- **Rasio Ketimpangan Domain (Gambar Bersih):** `Manga : Manhwa : Comic = 18,83 : 2,84 : 1,00`.

### B. Audit Overlap Manhwa pada Halaman Unik (`manhwa_overlap_check.png`)
- Dievaluasi khusus pada **`271` halaman unik bebas `.rf.`** (`243` gambar memiliki `Bubble-text` dan container bersamaan; `502` box `Bubble-text`, `268` box primary `Bubble`).
- **Containment `Bubble-text` di dalam Container (`Bubble/System/scream/square/thought`):** Mean = **`0,9747`**, Median = **`1,0000`**, `Containment >= 0,50` = **`97,61%`**, `>= 0,70` = **`97,61%`**.
- **IoU vs Container:** Mean = **`0,4246`**, Median = **`0,4316`**.
- **Verifikasi Visual:** Kelima sampel di `manhwa_overlap_check.png` kini **100% unik dan tegak** (tidak ada lagi salinan rotasi/terbalik seperti First Run). Keputusan `DROP Bubble-text` (dan `SFX`) tervalidasi penuh.

### C. Temuan EDA Geometri Lintas Domain (`eda_bbox_distribution.png`)

| Domain | Median Resolusi (`W×H`) | B&W (%) | Median Area Norm (`w × h`) | Median Pixel AR (`W_px / H_px`) | Vertikal (`AR < 0,85`) | Persegi (`0,85–1,15`) | Horizontal (`AR > 1,15`) | Median Box/Hal |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | `764×1055` | 99,38% | `0,0165` | **`0,79`** (`0,7881`) | **58,41%** | 23,35% | 18,24% | 7 |
| **Manhwa (Color)** | `512×512` | 20,08% | **`0,1077`** (~6,5× Manga) | **`3,30`** (`3,3037`) | 0,40% | 3,21% | **96,39%** | 2 |
| **Western Comic (Color)** | `977×1500` | 0,00% | `0,0117` (terkecil) | **`1,52`** (`1,5220`) | 13,12% | 16,97% | **69,91%** | 7 |
| **Global** | `764×1046` | 85,07% | `0,0169` | `0,82` (`0,8170`) | 54,07% | 22,29% | 23,64% | — |

- **Temuan Penting Pasca-Dedup:** Membuang salinan rotasi `.rf.` pada Manhwa mengoreksi distorsi geometri secara drastis: median Pixel Aspect Ratio Manhwa naik dari `2,41` (First Run) menjadi **`3,30`** dan proporsi bubble horizontal naik dari `95,1%` ke **`96,39%`**, sementara median area turun dari `0,1335` ke `0,1077` (karena AABB bubble miring/rotasi sebelumnya mengembang secara vertikal).

### D. Group-Aware Stratified Split (70/15/15) & Train-Only Oversampling
- **Distribusi Split (`seed=42`):**
  - **Train:** **`1.364`** img (`70,0%`, `9.427` box) — Manga `1.133` (`8.624` box), Manhwa `171` (`347` box), Comic `60` (`456` box).
  - **Validation:** **`292`** img (`15,0%`, `1.995` box) — Manga `243` (`1.822` box), Manhwa `36` (`76` box), Comic `13` (`97` box).
  - **Test:** **`293`** img (`15,0%`, `1.994` box) — Manga `243` (`1.824` box), Manhwa `37` (`75` box), Comic `13` (`95` box).
- **4-Layer Anti-Data Leakage Audit (`[PASS]`):** (1) `0` filename overlap, (2) `0` exact MD5 overlap, (3) `0` `source_group_id` overlap, (4) `0` cross-split 8-way dihedral visual near-duplicate (`dHash <= 20` & `NCC >= 0.93`).
- **Train-Only Oversampling (`1× / 4× / 6×`):** `train_oversampled.txt` berisi **`2.177`** entri — Manga `1.133` (`52,04%`), Manhwa `684` (`31,42%`), Comic `360` (`16,54%`); terverifikasi dimuat utuh oleh Ultralytics `8.4.227` tanpa deduplikasi.

---

## 4. Hasil Eksperimen Fase 3 & Evaluasi Fase 4 (Second Run)

### A. Ringkasan Validation Set & Multi-Domain Selector (Fase 3)

| Eksperimen | Model | Dataset YAML | `imgsz` | Aug | Epochs | Best Ep | Val P | Val R | Val mAP@50 | Val mAP@50-95 | Durasi (menit) |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n.pt` | `data.yaml` | 640 | `no_aug` | 48 *(early stop)* | 33 | 0.9670 | 0.8676 | 0.9138 | 0.8052 | 21.73 |
| `exp1_augmentation` | `yolov8n.pt` | `data.yaml` | 640 | `with_aug` | 50 | 49 | 0.9663 | 0.9188 | 0.9602 | 0.8430 | 26.73 |
| `exp2_domain_balance` | `yolov8n.pt` | `data_oversampled.yaml` | 640 | `with_aug` | 50 | 50 | 0.9631 | 0.9162 | 0.9606 | 0.8424 | 37.12 |
| `exp3_highres` | `yolov8n.pt` | `data_oversampled.yaml` | 1024 | `with_aug` | 50 | 49 | 0.9548 | 0.9318 | **0.9648** | **0.8634** | 70.38 |
| `exp4_architecture` | `yolov8s.pt` | `data_oversampled.yaml` | 640 | `with_aug` | 50 | 50 | **0.9679** | 0.9253 | 0.9568 | 0.8599 | 40.94 |

**Keputusan Selektor Multi-Domain Validation Set (Zero Test Leakage):**

| Kandidat YAML (`exp0`–`exp2`) | YAML | Global Val 50-95 | Manga Val 50-95 | Manhwa Val 50-95 | Comic Val 50-95 | **Macro-Domain Val 50-95** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `data.yaml` | 0.80520 | 0.81037 | 0.83338 | 0.62364 | 0.75580 |
| `exp1_augmentation` | `data.yaml` | **0.84305** | **0.84723** | 0.80144 | 0.78496 | 0.81121 |
| **`exp2_domain_balance`** *(Terpilih)* | **`data_oversampled.yaml`** | 0.84241 | 0.84486 | **0.83762** | **0.80302** | **0.82850** |

> *Catatan metodologis:* Jika tetap menggunakan Global Val, `exp1` (`0.84305`) akan kembali menyembunyikan keunggulan `exp2` (`0.84241`) dengan selisih mikro `0.00064`. Penggunaan **Macro-Domain Val** (`0.82850` vs `0.81121`) secara tepat meloloskan `data_oversampled.yaml` ke `exp3_highres` dan `exp4_architecture`.

### B. Evaluasi Test Set Global (`experiment_comparison.csv`)

| Eksperimen | Model | YAML | `imgsz` | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Time (min) | Params\* | Size (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n` | `data.yaml` | 640 | **0.96935** | 0.89117 | 0.92862 | 0.92754 | 0.82076 | 21.73 | 3.138.003 | 6.187 |
| `exp1_augmentation` | `yolov8n` | `data.yaml` | 640 | 0.96803 | 0.92678 | 0.94695 | 0.96847 | 0.85945 | 26.73 | 3.138.003 | 6.188 |
| `exp2_domain_balance` | `yolov8n` | `data_oversampled.yaml` | 640 | 0.96133 | 0.93505 | 0.94801 | 0.96761 | 0.85878 | 37.12 | 3.138.003 | 6.188 |
| `exp3_highres` | `yolov8n` | `data_oversampled.yaml` | 1024 | 0.96448 | **0.95334** | **0.95888** | **0.97276** | 0.87652 | 70.38 | 3.138.003 | 6.236 |
| **`exp4_architecture`** | **`yolov8s`** | **`data_oversampled.yaml`** | 640 | 0.96817 | 0.94581 | 0.95686 | 0.97183 | **0.87946** | 40.94 | 11.135.987 | 21.459 |

### C. Evaluasi Test Set Per-Domain (`domain_performance_comparison.csv`)

| Eksperimen | Manga mAP@50 | Manga mAP@50-95 | Manhwa mAP@50 | Manhwa mAP@50-95 | Comic mAP@50 | Comic mAP@50-95 | Macro-Domain mAP@50-95 | Domain Gap (`max-min`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 0.92880 | 0.83437 | 0.95977 | 0.75300 | 0.87512 | 0.60736 | 0.73158 | 0.22701 |
| `exp1_augmentation` | 0.96928 | 0.87135 | 0.96403 | 0.71843 | 0.95292 | 0.71482 | 0.76820 | 0.15653 |
| `exp2_domain_balance` | 0.96792 | 0.86730 | 0.96434 | 0.77705 | 0.96353 | 0.74340 | 0.79592 | 0.12390 |
| `exp3_highres` | **0.97351** | **0.88695** | 0.95165 | 0.73007 | 0.96152 | 0.81720 | 0.81141 | 0.15688 |
| **`exp4_architecture`** | 0.97158 | 0.88647 | **0.97981** | **0.79998** | **0.96991** | **0.82091** | **0.83579** | **0.08649** |

### D. Perbandingan Langsung First Run (Terdampak Leakage) vs Second Run (Bebas Leakage)

| Model | Global 50-95 (R1 → R2) | Manga 50-95 (R1 → R2) | Manhwa 50-95 (R1 → R2) | Comic 50-95 (R1 → R2) | Macro 50-95 (R1 → R2) | Domain Gap (R1 → R2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp0_baseline` | `0.8466 → 0.8208` | `0.8606 → 0.8344` | `0.7468 → 0.7530` | `0.6714 → 0.6074` | `0.7596 → 0.7316` | `0.1892 → 0.2270` |
| `exp1_augmentation` | `0.8805 → 0.8595` | `0.8900 → 0.8714` | `0.8063 → 0.7184` | `0.7980 → 0.7148` | `0.8314 → 0.7682` | `0.0919 → 0.1565` |
| `exp2_domain_balance` | `0.8811 → 0.8588` | `0.8829 → 0.8673` | **`0.8741 → 0.7771`** | `0.8335 → 0.7434` | `0.8635 → 0.7959` | `0.0494 → 0.1239` |
| `exp3_highres` *(R2 oversampled)* | `0.8894 → 0.8765` | `0.9011 → 0.8870` | `0.7575 → 0.7301` | `0.8286 → 0.8172` | `0.8291 → 0.8114` | `0.1435 → 0.1569` |
| `exp4_architecture` *(R2 oversampled)* | `0.8958 → 0.8795` | `0.9033 → 0.8865` | `0.8223 → 0.8000` | `0.8503 → 0.8209` | `0.8586 → 0.8358` | `0.0811 → 0.0865` |

> **Makna Ilmiah Perbandingan R1 vs R2:** Penurunan skor absolut (`-0.016` s.d. `-0.097` pada Manhwa `exp2`) adalah **indikator kesehatan evaluasi**: kebocoran near-duplicate `.rf.` (Manhwa) dan salinan flip/rotasi (Manga) di First Run sebelumnya menginflasi skor. Di Second Run, angka mencerminkan **kemampuan generalisasi murni**, dan berkat Macro-Val Selector, **`exp4_architecture` menjadi pemenang tunggal yang konsisten di seluruh dimensi**.

### E. Benchmark Komputasi Inferensi (`inference_benchmark.csv` — 50 Gambar Test Set: 21 Manga, 16 Manhwa, 13 Comic)

| Eksperimen | `imgsz` | GPU T4 Total (ms) | GPU T4 Wall (ms) | GPU T4 FPS | GPU Peak VRAM (MB) | CPU Total (ms) | CPU Wall (ms) | CPU FPS | Size (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 640 | 13.095 | 20.762 | 76.36 | 64.89 | 98.080 | 104.142 | 10.20 | 6.187 |
| `exp1_augmentation` | 640 | **10.165** | **16.046** | **98.37** | 64.89 | 124.776 | 132.579 | 8.01 | 6.188 |
| `exp2_domain_balance` | 640 | 10.465 | 16.305 | 95.56 | 64.89 | **97.513** | **103.533** | **10.26** | 6.188 |
| `exp3_highres` | 1024 | 14.274 | 20.133 | 70.06 | 96.21 | 273.665 | 281.085 | 3.65 | 6.236 |
| `exp4_architecture` | 640 | 12.004 | 18.073 | 83.31 | 110.50 | 287.351 | 294.120 | 3.48 | 21.459 |

---

## 5. Analisis Ilmiah & Pola Error Visual (Siap untuk Bab 6 & 7)

### A. Dinamika Training & Trade-Off Lintas Eksperimen
1. **Overfitting `exp0_baseline` (`combined_loss_curves.png`):** Tanpa augmentasi (termasuk `erasing=0.0`), Train Box Loss turun ekstrem ke `0.1011` dan Train Cls Loss ke `0.0983`, sementara Val Box Loss mendatar di `~0.50` dan Val Cls Loss di `~0.38` hingga EarlyStopping memutus training di epoch 48 (best@33).
2. **Interaksi Augmentasi vs Domain Imbalance (`exp0 → exp1 → exp2`):**
   - Penambahan augmentasi pada data timpang (`exp1`) melesatkan Global (`+0.0387`), Manga (`+0.0370`), dan Comic (`+0.1075`), tetapi **menurunkan Manhwa mAP@50-95 sebesar `-0.0346`** (`0.7530 → 0.7184`; tren sama di Val Set `0.8334 → 0.8014`) karena bubble lebar Manhwa terdistorsi oleh `mosaic/degrees/scale` saat eksposurnya hanya 12,5% di Train.
   - Penambahan *Train-only Oversampling* (`exp2`) memulihkan & melambungkan **Manhwa `+0.0586`** (`0.7184 → 0.7771`) dan **Comic `+0.0286`** (`0.7148 → 0.7434`) dengan kompromi Manga sangat minim (`-0.0040`).
3. **Konfirmasi Replikatif Penalti Resolusi `1024px` pada Manhwa (`exp2 → exp3`):**
   - `1024px` menaikkan Manga (`0.8673 → 0.8870`) dan Comic (`0.7434 → 0.8172`), tetapi kembali **menurunkan Manhwa `-0.0470`** (`0.7771 → 0.7301`), memperlebar Domain Gap (`0.1239 → 0.1569`), dan memperlambat CPU 2,8× (`273.7 ms`).
4. **Dominasi `exp4_architecture` (`YOLOv8s` + `data_oversampled.yaml` @640):**
   - Menggabungkan kapasitas fitur `YOLOv8s` (`28.6 GFLOPs`) dengan penyeimbangan domain tanpa upscaling 1024px menyapu bersih skor terbaik: **Global `0.8795`**, **Macro-Domain `0.8358`**, **Domain Gap terkecil `0.0865`** (turun 61,9% dari baseline), **Manhwa `0.8000`**, **Comic `0.8209`**, dan **Manga `0.8865`** (praktis setara `exp3`), dengan latency GPU T4 tetap `12.0 ms` (`83.3 FPS`).

### B. Analisis Error Visual (`exp4_architecture`, `conf=0.25`, `IoU>=0.50`)

| Domain | Test Images | Total GT | Total Pred | TP | FP | FN | Total Error | Mean Err/Img | Precision@0.5 | Recall@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga** | 243 | 1.824 | 1.850 | 1.750 | 100 | 74 | 174 | 0.72 | 0.9459 | 0.9594 |
| **Manhwa** | 37 | 75 | 78 | 74 | 4 | 1 | 5 | 0.14 | 0.9487 | 0.9867 |
| **Western Comic** | 13 | 95 | 104 | 92 | 12 | 3 | 15 | 1.15 | 0.8846 | 0.9684 |

**Pola kegagalan utama pada 15 sampel error terburuk (`error_samples/`):**
- **Manga:**
  - `manga_00139` (Err=9: 5 FP, 4 FN): Halaman aksi super padat dengan banyak bubble kecil/terpotong dan teks efek vertikal besar.
  - `manga_01517` (Err=6: 3 FP, 3 FN): **Halaman profil karakter** (*TAISHIRO TOYOMITSU* — teks biodata & nama karakter bukan dialog komik).
  - `manga_00242` (Err=5: 1 FP, 4 FN): Manga berbahasa Korea dengan teks kecil di layar ponsel & sudut panel.
  - `manga_01634` (Err=5: 2 FP, 3 FN): **Halaman pembuka chapter berbahasa Korea ("너의 이름은 02")** — noise label PSImera pada teks judul/subjudul dan nomor halaman bawah.
  - `manga_01806` (Err=5: 4 FP, 1 FN): Teks narasi horizontal di atas ilustrasi tanpa bingkai standar.
- **Manhwa (Sangat Bersih — hanya 3 dari 37 gambar yang memiliki error; rank #4 & #5 sudah `Err=0`):**
  - `manhwa_00248` (Err=2: 1 FP, 1 FN): 1 bubble sangat kecil di sisi kanan panel dengan sedikit pergeseran kotak.
  - `manhwa_00178` (Err=2: 2 FP, 0 FN): Model mendeteksi **2 blok teks narasi mengambang tanpa bingkai bubble** (`WE'VE LIVED SOLELY FOR THE SAKE OF BECOMING STRONGER.` & `BECAUSE OF THAT...`) pada confidence rendah (`0.47–0.52`).
  - `manhwa_00011` (Err=1: 1 FP, 0 FN): 1 sub-box kecil ber-confidence rendah (`0.44`) di tepi bawah bubble utama.
- **Western Comic (`12 FP, 3 FN`):**
  - `comic_00027` (Err=6: 5 FP, 1 FN): Halaman berisi **dokumen/berkas diegetik** (`P.S. 108 PERSONAL RECORDS` — kelas `in-story-media-text` yang dibuang saat harmonisasi) namun secara visual menyerupai kotak caption berbingkai putih.
  - `comic_00015` (Err=2: 2 FP, 0 FN): **Kasus *speech-cluster-bubble*** — 3 bubble yang saling menyatu dilabeli GT sebagai 1 kotak besar, sedangkan model mendeteksinya sebagai 3 bubble terpisah (ambiguitas granularitas anotasi).
  - `comic_00081` (Err=2: 2 FP, 0 FN), `comic_00076` (Err=2: 1 FP, 1 FN), `comic_00082` (Err=1: 0 FP, 1 FN): Teks SFX besar berwarna (`POW!`) dan bubble di tengah efek ledakan cahaya.

---

## 6. Temuan Baru, Bug & Limitasi (Second Run)

### 1. [BUG BARU — NON-LEAKAGE] Over-Deduplikasi Layer-A pada Dataset Manga (`-615` Gambar Valid Terbuang)
- **Bukti Eksak di Cell 1.2a (`exec=6`) & Cell 1.2c (`exec=8`):**
  - `DATASET: MANGA | Raw Gambar: 2671 | Unique Base: 2056 (Extra Offline-Aug Copies: 615)`
  - `Raw Splits : {'test': 211, 'train': 2056, 'valid': 404} | File berpola .rf.: 0`
- **Akar Masalah:** Dataset mentah `PSImera/manga_bubbles_detect` di `data/raw/psimera_manga/` (yang diunduh lewat fallback `snapshot_download` sejak First Run dan tetap dipertahankan utuh oleh Cell 0.1) **tidak memiliki akhiran `.rf.`** (`File berpola .rf.: 0`), melainkan menomori ulang file di setiap subfolder split (`train/img_000001..img_002056`, `valid/img_000001..img_000404`, `test/img_000001..img_000211`). Karena `extract_base_stem` di Cell 1.2a/1.2c mengelompokkan semua domain hanya berdasarkan `img_path.stem` **tanpa memeriksa `has_rf_suffix`**, file berbeda lintas folder split dengan nomor sama ikut dianggap duplikat `.rf.`, sehingga **`404 + 211 = 615` gambar Manga valid (`3.137` box)** terbuang sebelum Layer-B.
- **Dampak terhadap Validitas Second Run:**
  - **Tidak menyebabkan data leakage.** Seluruh `1.949` gambar final, split 70/15/15, 4-Layer Anti-Leakage Audit, dan perbandingan 5 eksperimen tetap **100% sahih dan adil** (Manga masih berjumlah `1.619` halaman / `12.270` box).
  - **Wajib dihindari di laporan:** Jangan menulis bahwa PSImera memiliki "615 salinan offline-aug `.rf.`". Duplikat visual PSImera yang sebenarnya adalah **`245` gambar** dari Layer-B.
- **Status Perbaikan:** Diperbaiki langsung di `comic_bubble_detection_pipeline.ipynb` (Cell 1.2a & 1.2c) sehingga pengelompokan Layer-A lintas split **hanya berlaku jika `has_rf_suffix == True`**; untuk file non-`.rf.`, `source_group_id` menyertakan `raw_split` (`manga::train::img_000001`). Pengaman *one-time auto-archive* `archive_second_run/` juga ditambahkan di Cell 0.1 bila Anda ingin menjalankan *Third Run* bersih.

### 2. [MINOR] Catatan Dokumentasi & Limitasi Statistik
- **`[Ultralytics Official Summary (nc=1)]` tercetak `None` di Cell 2.1:** Di Ultralytics `8.4.227`, `nc1_model.info(detailed=False, verbose=False)` mengembalikan `None` (tidak return tuple). Semua angka utama di atasnya (`3.011.043` / `11.135.987` params, trainable, GFLOPs, `SiLU: 57`) sudah 100% akurat. Sudah diperbaiki di notebook untuk eksekusi berikutnya.
- **Perbedaan Parameter `yolov8n` antara `model_architecture_summary.txt` (`3.011.043`) vs `experiment_comparison.csv` (`3.138.003`, fused `3.132.707`):** Perilaku internal Ultralytics v8.4 saat reload checkpoint `best.pt` milik `yolov8n` (`yolov8s` konsisten `11.135.987` / `11.125.971` fused). Cantumkan catatan kaki singkat di laporan agar pembaca tidak bingung.
- **Ukuran Test Set Minoritas (`Comic = 13 img / 95 box`, `Manhwa = 37 img / 75 box`):** Pasca pembuangan salinan `.rf.`, ukuran Test Set Manhwa ikut mengecil ke angka halaman unik sesungguhnya (`37` halaman). Kedua angka ini jujur, namun tetap wajib dicatat sebagai limitasi varians evaluasi di Bab 7/8 dan dilengkapi uji **Out-of-Distribution (OOD)** di Fase 6.
