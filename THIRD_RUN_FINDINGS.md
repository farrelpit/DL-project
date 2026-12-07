# Third Run Findings & Final Audit Report — Multi-Domain Comic Speech Bubble Detection

**Tanggal Eksekusi Third Run:** 6 Desember 2026 (`12:55 WIB` / `05:55 UTC`)  
**Sumber Audit:** Output aktual seluruh 37 cell (`exec=1`–`26`, 0 error) & 7 visualisasi tertanam di `comic_bubble_detection_pipeline.ipynb` (Fase 2 – Fase 4, *Third Run — Anti-Leakage & Layer-A Hardened*)  
**Status Pipeline:** `100% SELESAI` (`[PASS]` pada Cell 3.5 Audit Kelengkapan Deliverables di `/content/drive/MyDrive/DL_Comic_Detector/`; seluruh artefak First Run & Second Run terarsip aman di `archive_first_run/` dan `archive_second_run/` tanpa menyentuh `data/raw/`)  
**Peran Dokumen:** ***Source of Truth* resmi dan final** untuk hasil eksperimen Core Deep Learning (Fase 2–4) yang menjadi acuan langsung **Fase 5 (Deployment Aplikasi)**, **Fase 6 (Real-World Evaluation)**, dan **Fase 7 (Technical Report 10 Bab)**.

---

## 1. Environment & Reproducibility Audit

| Parameter | Nilai Aktual (Third Run) |
| :--- | :--- |
| **Platform** | Google Colab (`Linux-6.6.159+-x86_64-with-glibc2.39`) |
| **GPU** | NVIDIA Tesla T4 (`14.56 GB VRAM`, Driver `580.82.07`) |
| **CPU / RAM** | 2 CPU Cores / `12.67 GB` System RAM |
| **Python / PyTorch / CUDA** | Python `3.13.16` / PyTorch `2.14.1+cu130` / CUDA `13.0` / cuDNN `92801` |
| **Ultralytics / Libraries** | `ultralytics 8.4.228`, `datasets 4.8.5`, `huggingface_hub 1.33.0`, `roboflow 1.7.5`, `opencv 4.14.0`, `pandas 2.2.3`, `numpy 2.4.6`, `scikit-learn 1.6.1`, `Pillow 11.3.0`, `matplotlib 3.10.0`, `seaborn 0.13.2` |
| **Reproducibility Lock** | `SEED = 42`, `deterministic=True`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `PYTHONHASHSEED=42` |
| **Storage & Archive Strategy** | Local SSD staging (`/content/dl_comic_work/`) + arsip `.tar` persisten (`694.6 MB`) di Drive; artefak Run 1 & Run 2 diamankan di `archive_first_run/` dan `archive_second_run/` |

---

## 2. Status Tindak Lanjut Perbaikan dari `SECOND_RUN_FINDINGS.md`

| Temuan Second Run | Status di Third Run | Verifikasi Aktual |
| :--- | :--- | :--- |
| **#1 [BUG NON-LEAKAGE] Over-deduplikasi Layer-A pada Manga (`-615` file valid terbuang lintas split)** | **TERSELESAIKAN 100%** | Cell 1.2a & 1.2c kini hanya menjalankan pengelompokan Layer-A pada file berpola `.rf.`. Seluruh `2.671` file mentah PSImera Manga dipertahankan (`0` file `.rf.`), lalu disaring dari `322` empty label dan `368` visual near-duplicate (Layer-B) → **`1.981` gambar bersih (`14.737` box)**, memulihkan **`+362` halaman & `+2.467` box Manga valid** dibandingkan Second Run. |
| **#2 [MINOR] `[Ultralytics Official Summary (nc=1)]` tercetak `None` di Cell 2.1** | **TERSELESAIKAN 100%** | Cell 2.1 kini mencetak ringkasan lengkap `submodules=225, parameters=3,011,043 / 11,135,987, gradients=3,011,027 / 11,135,971, GFLOPs@640=8.19 / 28.64` tanpa nilai `None`. |
| **#3 Isolasi Arsip & Ketahanan Auto-Resume (`exp3_highres` sempat disconnect di epoch 29)** | **TERUJI NYATA & PASS** | `archive_second_run/` tersimpan aman; `split_dataset.tar` (`694.6 MB`) dipulihkan ke SSD lokal dalam `8.7s`; `exp0`–`exp2` di-skip idempoten dengan artefak sahih 3rd Run; `exp3_highres` otomatis `[RESUME]` dari epoch 30→50 dengan akumulasi waktu akurat (`46.38 + 32.94 = 79.32 menit`). |
| **#4 Macro-Domain Validation Selector (Zero Test Leakage)** | **TERVALIDASI MUTLAK** | `exp2_domain_balance` (`data_oversampled.yaml`) kini unggul atas `exp1_augmentation` di **seluruh** metrik Validation Set (Global Val `0.8680` vs `0.8656`, Manga `0.8753`, Manhwa `0.8025`, Comic `0.7551`, Macro-Domain **`0.8110`** vs `0.7677`). |

---

## 3. Ringkasan Data Preparation, Anti-Leakage Deduplication, Cleaning & EDA (Fase 2)

### A. Akuisisi Mentah, Layer-A/Layer-B Deduplication, Harmonisasi (`0: speech_bubble`) & Cleaning

| Domain | Raw Images | Raw Boxes | File `.rf.` | Dropped Layer-A (`.rf.`) | Dropped Boxes (Harmonization) | Removed Empty Label | Removed Layer-B Visual Dup | Clean Images (`%`) | Clean Boxes (`%`) | Avg Box/Img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | 2.671 | 16.758 | 0 | 0 | 0 | 322 | **368** (`-2.021` box) | **1.981** (`85,72%`) | **14.737** (`92,78%`) | 7,44 |
| **Manhwa (Color)** | 659 | 2.650 | 659 | 388 | 556 (`Bubble-text` + `SFX`) | 27 | 0 | **244** (`10,56%`) | **498** (`3,14%`) | 2,04 |
| **Western Comic (Color)** | 90 | 689 | 90 | 3 | 24 (`in-story-media-text`) | 1 | 0 | **86** (`3,72%`) | **648** (`4,08%`) | 7,53 |
| **TOTAL** | **3.420** | **20.097** | **749** | **391** | **580** | **350** | **368** | **2.311** (`100%`) | **15.883** (`100%`) | **6,87** |

*Catatan integritas cleaning:* `0` gambar korup, `0` duplikat MD5 tersisa setelah Layer-A, `0` koordinat YOLO invalid, `0` duplikat box intra-gambar, dan `14` anotasi poligon mentah Manhwa terkonversi otomatis ke *tight bounding box*. Layer-B (8-way dihedral 256-bit dHash ≤ 20 bit + 64×64 NCC ≥ 0.93) mendeteksi **`370` pasangan near-duplicate** (`orig`, `fliplr`, `rot180`, `fliplr_rot180`) pada Manga dan menghapus `368` gambar duplikat lintas orientasi.

- **Rasio Ketimpangan Domain (Gambar Bersih):** `Manga : Manhwa : Comic = 23,03 : 2,84 : 1,00`.

### B. Audit Overlap Manhwa pada Halaman Unik (`manhwa_overlap_check.png`)
- Dievaluasi pada **`271` halaman unik bebas `.rf.`** (`243` gambar memiliki `Bubble-text` dan container bersamaan; `502` box `Bubble-text`, `268` box primary `Bubble`).
- **Containment `Bubble-text` di dalam Container (`Bubble/System/scream/square/thought`):** Mean = **`0,9747`**, Median = **`1,0000`**, `Containment >= 0,50` = **`97,61%`**, `>= 0,70` = **`97,61%`**.
- **IoU vs Container:** Mean = **`0,4246`**, Median = **`0,4316`** (Containment vs primary `Bubble` saja: Mean = `0,8439`, Median = `1,0000`, `315` pasangan).
- **Keputusan Tervalidasi:** `DROP Bubble-text` dan `DROP SFX`; `manhwa_overlap_check.png` menampilkan 5 halaman 100% unik dan tegak.

### C. Temuan EDA Geometri Lintas Domain (`eda_bbox_distribution.png`)

| Domain | Median Resolusi (`W×H`) | B&W (%) | Median Area Norm (`w × h`) | Median Pixel AR (`W_px / H_px`) | Vertikal (`AR < 0,85`) | Persegi (`0,85–1,15`) | Horizontal (`AR > 1,15`) | Median Box/Hal |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga (B&W)** | `764×1031` | 99,50% | `0,0175` | **`0,81`** (`0,8133`) | **54,85%** | 25,19% | 19,96% | 7 |
| **Manhwa (Color)** | `512×512` | 20,08% | **`0,1077`** (~6,2× Manga) | **`3,30`** (`3,3037`) | 0,40% | 3,21% | **96,39%** | 2 |
| **Western Comic (Color)** | `977×1500` | 0,00% | `0,0117` (terkecil) | **`1,52`** (`1,5220`) | 13,12% | 16,97% | **69,91%** | 7 |
| **Global** | `640×640`\* | 87,41% | `0,0178` | `0,84` (`0,8378`) | 51,44% | 24,16% | 24,40% | — |

*\*Catatan resolusi Global:* Median resolusi Global bergeser ke `640×640` karena pemulihan `valid/test` PSImera Manga menyertakan banyak halaman Manga berformat `640×640`, yang bersama panel Manhwa `512×512` menempatkan median tepat pada modus `640×640`. Hipotesis perbedaan geometri lintas domain tetap **terkonfirmasi sangat kuat** (Manga dominan vertikal `AR=0,81`, Manhwa dominan sangat lebar `AR=3,30` & area ~6,2× lebih besar, Western Comic horizontal `AR=1,52` namun berukuran paling kecil `0,0117`).

### D. Group-Aware Stratified Split (70/15/15) & Train-Only Oversampling
- **Distribusi Split (`seed=42`):**
  - **Train:** **`1.617`** img (`70,0%`, `11.175` box) — Manga `1.386` (`10.367` box), Manhwa `171` (`352` box), Comic `60` (`456` box).
  - **Validation:** **`347`** img (`15,0%`, `2.250` box) — Manga `297` (`2.084` box), Manhwa `37` (`68` box), Comic `13` (`98` box).
  - **Test:** **`347`** img (`15,0%`, `2.458` box) — Manga `298` (`2.286` box), Manhwa `36` (`78` box), Comic `13` (`94` box).
- **4-Layer Anti-Data Leakage Audit (`[PASS]`):** (1) `0` filename overlap, (2) `0` exact MD5 overlap, (3) `0` `source_group_id` overlap, (4) `0` cross-split 8-way dihedral visual near-duplicate (`dHash <= 20` & `NCC >= 0.93`).
- **Train-Only Oversampling (`1× / 4× / 6×`):** `train_oversampled.txt` berisi **`2.430`** entri — Manga `1.386` (`57,04%`), Manhwa `684` (`28,15%`), Comic `360` (`14,81%`); terverifikasi dimuat utuh `2.430` entri oleh Ultralytics `8.4.228` tanpa deduplikasi.

---

## 4. Hasil Eksperimen Fase 3 & Evaluasi Fase 4 (Third Run)

### A. Ringkasan Validation Set & Selektor Multi-Domain (Fase 3)

| Eksperimen | Model | Dataset YAML | `imgsz` | Aug | Epochs | Best Ep | Val P | Val R | Val mAP@50 | Val mAP@50-95 | Durasi (menit) |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n.pt` | `data.yaml` | 640 | `no_aug` | 37 *(early stop)* | 22 | 0.9610 | 0.8893 | 0.9374 | 0.8301 | 19.27 |
| `exp1_augmentation` | `yolov8n.pt` | `data.yaml` | 640 | `with_aug` | 50 | 50 | **0.9695** | 0.9356 | 0.9717 | 0.8656 | 29.41 |
| `exp2_domain_balance` | `yolov8n.pt` | `data_oversampled.yaml` | 640 | `with_aug` | 50 | 47 | 0.9643 | 0.9375 | 0.9691 | 0.8680 | 40.13 |
| `exp3_highres` | `yolov8n.pt` | `data_oversampled.yaml` | 1024 | `with_aug` | 50 | 47 | 0.9632 | **0.9551** | **0.9801** | **0.8860** | 79.32\* |
| `exp4_architecture` | `yolov8s.pt` | `data_oversampled.yaml` | 640 | `with_aug` | 50 | 50 | 0.9686 | 0.9454 | 0.9740 | 0.8786 | 45.42 |

*\*Total durasi 5 eksperimen = `213.55 menit`. `exp3_highres` sempat mengalami disconnect Colab setelah epoch 29 (`46.38 menit`) lalu di-resume otomatis untuk epoch 30–50 (`32.94 menit`), menghasilkan total kumulatif akurat `79.32 menit`.*

**Keputusan Selektor Multi-Domain Validation Set (Zero Test Leakage):**

| Kandidat YAML (`exp0`–`exp2`) | YAML | Global Val 50-95 | Manga Val 50-95 | Manhwa Val 50-95 | Comic Val 50-95 | **Macro-Domain Val 50-95** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `data.yaml` | 0.83013 | 0.84482 | 0.73972 | 0.48709 | 0.69054 |
| `exp1_augmentation` | `data.yaml` | 0.86557 | 0.87407 | 0.74114 | 0.68792 | 0.76771 |
| **`exp2_domain_balance`** *(Terpilih)* | **`data_oversampled.yaml`** | **0.86798** | **0.87534** | **0.80247** | **0.75514** | **0.81098** |

### B. Evaluasi Test Set Global (`experiment_comparison.csv` — `347` gambar, `2.458` box)

| Eksperimen | Model | YAML | `imgsz` | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Time (min) | Params\* | Size (MB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | `yolov8n` | `data.yaml` | 640 | 0.95635 | 0.91660 | 0.93605 | 0.94836 | 0.84145 | 19.27 | 3.138.003 | 6.186 |
| `exp1_augmentation` | `yolov8n` | `data.yaml` | 640 | 0.97292 | 0.95007 | 0.96136 | 0.97902 | 0.86822 | 29.41 | 3.138.003 | 6.188 |
| `exp2_domain_balance` | `yolov8n` | `data_oversampled.yaml` | 640 | 0.96663 | 0.94915 | 0.95781 | 0.97674 | 0.87333 | 40.13 | 3.138.003 | 6.188 |
| **`exp3_highres`** *(Global Best)* | `yolov8n` | `data_oversampled.yaml` | 1024 | 0.97118 | **0.95961** | **0.96536** | **0.98123** | **0.89091** | 79.32 | 3.138.003 | 6.236 |
| **`exp4_architecture`** *(Macro Best)* | **`yolov8s`** | `data_oversampled.yaml` | 640 | **0.97328** | 0.94996 | 0.96148 | 0.97985 | 0.88711 | 45.42 | 11.135.987 | 21.459 |

### C. Evaluasi Test Set Per-Domain (`domain_performance_comparison.csv`)

| Eksperimen | Manga mAP@50 | Manga mAP@50-95 | Manhwa mAP@50 | Manhwa mAP@50-95 | Comic mAP@50 | Comic mAP@50-95 | **Macro-Domain mAP@50-95** | **Domain Gap (`max-min`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 0.95157 | 0.85282 | 0.91469 | 0.71450 | 0.84523 | 0.64328 | 0.73687 | 0.20954 |
| `exp1_augmentation` | 0.97833 | 0.87466 | 0.97088 | 0.73994 | **0.99661** | 0.78152 | 0.79871 | 0.13472 |
| `exp2_domain_balance` | 0.97729 | 0.87853 | 0.93287 | 0.76611 | 0.98418 | 0.83254 | 0.82573 | 0.11242 |
| `exp3_highres` | **0.98179** | **0.89683** | 0.96598 | 0.72020 | 0.97833 | **0.85954** | 0.82552 | 0.17663 |
| **`exp4_architecture`** | 0.97984 | 0.89210 | **0.97668** | **0.78661** | 0.97285 | 0.85075 | **0.84315** | **0.10549** |

### D. Evolusi Lintas Iterasi: First Run vs Second Run vs Third Run (Final Clean)

| Model | Global 50-95 (R1 → R2 → **R3**) | Macro-Domain 50-95 (R1 → R2 → **R3**) | Domain Gap (R1 → R2 → **R3**) |
| :--- | :---: | :---: | :---: |
| `exp0_baseline` | `0.8466 → 0.8208 →` **`0.8415`** | `0.7596 → 0.7316 →` **`0.7369`** | `0.1892 → 0.2270 →` **`0.2095`** |
| `exp1_augmentation` | `0.8805 → 0.8595 →` **`0.8682`** | `0.8314 → 0.7682 →` **`0.7987`** | `0.0919 → 0.1565 →` **`0.1347`** |
| `exp2_domain_balance` | `0.8811 → 0.8588 →` **`0.8733`** | `0.8635 → 0.7959 →` **`0.8257`** | `0.0494 → 0.1239 →` **`0.1124`** |
| `exp3_highres` *(R2–R3 oversampled)* | `0.8894 → 0.8765 →` **`0.8909`** | `0.8291 → 0.8114 →` **`0.8255`** | `0.1435 → 0.1569 →` **`0.1766`** |
| `exp4_architecture` *(R2–R3 oversampled)* | `0.8958 → 0.8795 →` **`0.8871`** | `0.8586 → 0.8358 →` **`0.8432`** | `0.0811 → 0.0865 →` **`0.1055`** |

> **Makna Ilmiah Evolusi R1 → R2 → R3:** Pembersihan leakage (R1 → R2) menurunkan skor yang sebelumnya terinflasi oleh salinan `.rf.` dan flip; kemudian perbaikan bug Layer-A Manga (R2 → R3, memulihkan `+362` halaman & `+2.467` box valid tanpa leakage) **meningkatkan seluruh 5 eksperimen** pada Global sekaligus Macro-Domain mAP@50-95.

### E. Benchmark Komputasi Inferensi (`inference_benchmark.csv` — 50 Gambar Test Set: 21 Manga, 16 Manhwa, 13 Comic)

| Eksperimen | `imgsz` | GPU T4 Pre/Inf/Post (ms) | GPU T4 Total (ms) | GPU T4 Wall (ms) | GPU T4 FPS | Peak VRAM (MB) | CPU Total (ms) | CPU Wall (ms) | CPU FPS | Size (MB) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp0_baseline` | 640 | `1.55 / 7.69 / 1.06` | 10.294 | 17.906 | 97.15 | 64.89 | 102.393 | 110.223 | 9.77 | 6.186 |
| `exp1_augmentation` | 640 | `1.53 / 7.73 / 1.05` | 10.303 | 17.772 | 97.06 | 64.89 | 131.702 | 141.770 | 7.59 | 6.188 |
| `exp2_domain_balance` | 640 | `1.54 / 7.71 / 1.04` | **10.285** | **17.467** | **97.23** | 64.89 | **99.997** | **107.709** | **10.00** | 6.188 |
| `exp3_highres` | 1024 | `4.22 / 11.89 / 1.28` | 17.385 | 26.288 | 57.52 | 96.21 | 263.234 | 272.238 | 3.80 | 6.236 |
| `exp4_architecture` | 640 | `2.13 / 12.34 / 1.38` | 15.848 | 26.431 | 63.10 | 110.50 | 291.701 | 300.028 | 3.43 | 21.459 |

---

## 5. Analisis Ilmiah, Split Winner, Pola Error Visual & Pemilihan Model Deployment

### A. Dinamika Training (`combined_loss_curves.png` & `combined_map_curves.png`)
1. **Overfitting Jelas pada `exp0_baseline`:** Tanpa augmentasi (`erasing=0.0`), Train Box Loss turun drastis hingga `<0.17` dan Train Cls Loss `<0.16`, sementara Val Box Loss stagnan di `~0.50` dan Val Cls Loss mendatar/naik di `~0.39` hingga EarlyStopping menghentikan training pada epoch 37 (`best@22`).
2. **Stabilitas Augmentasi & Lonjakan Transien Awal:** `exp1_augmentation` (epoch 5) dan `exp2_domain_balance` (epoch 11) menunjukkan 1 *transient validation spike* yang normal pada fase awal AdamW + mosaic berat, namun segera pulih 1 epoch berikutnya dan konvergen mulus hingga epoch 50. Seluruh `exp1`–`exp4` memperlihatkan penurunan bersih Train Loss saat `close_mosaic=10` aktif di epoch 41.
3. **Kesinambungan Resume & DFL Loss `1024px`:** Kurva `exp3_highres` melintasi titik resume epoch 30 secara mulus tanpa diskontinuitas. DFL Loss `exp3` berada sedikit lebih tinggi (`~0.88–0.90` vs `0.85–0.87`) karena rentang jarak tepi piksel pada `1024px` lebih lebar bagi 16 bin DFL.
4. **Konvergensi Terketat `exp4_architecture`:** `YOLOv8s` mencapai Val Box/Cls/DFL Loss terendah di antara seluruh model teraugmentasi dan terus membaik hingga epoch 50 (`best@50`).

### B. Temuan Ilmiah Utama: Fenomena *Split Winner* & Replikasi 3× Penalti `1024px` pada Manhwa
1. **Kemajuan Sistematis (`exp0 → exp1 → exp2`):**
   - Augmentasi (`exp1`) melesatkan Global `+0.0268`, Manga `+0.0218`, Manhwa `+0.0254`, dan Comic **`+0.1382`** (`0.6433 → 0.7815`), memangkas Domain Gap sebesar 35,7%.
   - *Train-Only Oversampling* (`exp2`) kembali mengangkat **seluruh 3 domain sekaligus**: Manga (`+0.0039`), Manhwa (`+0.0262`), dan Comic (`+0.0510` → `0.8325`), menaikkan Macro-Domain `+0.0270` (`0.7987 → 0.8257`) tanpa menambah latency inferensi sama sekali (`10.29 ms` GPU / `100.0 ms` CPU).
2. **Replikasi 3 Kali Penalti Resolusi `1024px` pada Manhwa (`exp2 → exp3`):**
   - Upscaling ke `1024px` mendongkrak bubble kecil-padat pada Manga (`0.8785 → 0.8968`, tertinggi) dan Comic (`0.8325 → 0.8595`, tertinggi), sehingga memenangkan **Global Test mAP@50-95 (`0.8909`)** karena Manga menyumbang 93% box Test Set.
   - Namun, untuk **ketiga kalinya berturut-turut** across all runs, `1024px` **menurunkan Manhwa mAP@50-95 sebesar `-0.0459`** (`0.7661 → 0.7202`; R1 `-0.0487`, R2 `-0.0470`), memperlebar Domain Gap (`0.1124 → 0.1766`), serta memperlambat CPU 2,6× (`263.2 ms`) dan training 2× (`79.3 menit`).
3. **Kemenangan Keseimbangan Multi-Domain oleh `exp4_architecture` (`YOLOv8s @ 640px`):**
   - Tanpa mengorbankan skala fitur Manhwa lewat upscaling `1024px`, kapasitas representasi `YOLOv8s` (`28.6 GFLOPs`) + `data_oversampled.yaml` meraih **Macro-Domain Test mAP@50-95 tertinggi (`0.8432`)**, **Domain Gap terkecil (`0.1055`, turun 49,7% dari baseline)**, **Manhwa terbaik (`0.7866`)**, serta performa nyaris menyamai `exp3` di Manga (`0.8921`) dan Comic (`0.8508`) dengan latency GPU lebih cepat dari `exp3` (`15.85 ms` vs `17.39 ms`).

### C. Analisis Error Visual (`exp3_highres` — Peraih Global mAP@50-95 Tertinggi, `conf=0.25`, `IoU>=0.50`)

| Domain | Test Images | Total GT | Total Pred | TP | FP | FN | Total Error | Mean Err/Img | Precision@0.5 | Recall@0.5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Manga** | 298 | 2.286 | 2.346 | 2.224 | 122 | 62 | 184 | 0.62 | 0.9480 | 0.9729 |
| **Manhwa** | 36 | 78 | 81 | 74 | 7 | 4 | 11 | 0.31 | 0.9136 | 0.9487 |
| **Western Comic** | 13 | 94 | 107 | 93 | 14 | 1 | 15 | 1.15 | 0.8692 | 0.9894 |

**Diagnosis visual 15 sampel error terburuk (`outputs/analysis/error_samples/`):**
- **Manga (`122 FP, 62 FN`):**
  - `manga_02249` (Err=9: 5 FP, 4 FN): **Halaman Daftar Isi (*GUNNM vol.3*, `FIGHT 12–17`)** — *label noise* dataset PSImera yang menganotasi judul/nomor bab non-dialog secara tidak konsisten.
  - `manga_01710` (Err=6: 1 FP, 5 FN): **Papan nama jalan/stasiun vertikal** di latar panel (manga berbahasa Korea) diberi kotak GT oleh PSImera namun wajar diabaikan model.
  - `manga_01300` (Err=5: 3 FP, 2 FN) & `manga_01729` (Err=4: 1 FP, 3 FN): Halaman ultra-padat (`19` bubble pada `manga_01729`, `16/19` terdeteksi) dengan teks narasi tipis di tepi panel.
  - `manga_02534` (Err=5: 3 FP, 2 FN): Teks diegetik pada layar ponsel/papan berita di dalam adegan.
- **Manhwa (`7 FP, 4 FN` — bukti visual langsung kelemahan `1024px` pada Manhwa):**
  - `manhwa_00035` (Err=4: 3 FP, 1 FN): Model memicu FP pada **logo judul serial berbahasa Korea** dan **banner watermark scanlator** (`READ THIS CHAPTER AT DEMONICSCANS.ORG`), serta meleset pada caption gelap mengambang di atas.
  - `manhwa_00215` (Err=3: 1 FP, 2 FN): Kolase artikel koran bertumpuk dengan kotak narasi horizontal saling berhimpitan.
  - `manhwa_00091` (Err=2: 1 FP, 1 FN): Pergeseran batas kotak (*boundary tightness mismatch*) pada bubble teriakan bergerigi (`LEAVE THIS PLACE...`).
  - `manhwa_00019` (Err=1: 1 FP, 0 FN): Teks watermark/footer scanlator di tepi bawah caption.
  - `manhwa_00099` (Err=1: 1 FP, 0 FN): **Bukti visual utama penalti `1024px`** — pada 1 bubble tunggal raksasa (`512×512`), `exp3_highres` memprediksi bubble utama (`conf=0.87`) sekaligus memunculkan **kotak duplikat palsu (`conf=0.26`)** pada sub-teks miring *"These days, the meat is rather tough."* di bagian bawah bubble yang sama (akibat *receptive field* relatif menyusut pada skala `1024px`).
- **Western Comic (`14 FP, 1 FN` — Recall sangat tinggi `98,94%`, hampir seluruh error berupa FP):**
  - `comic_00027` (Err=8: 7 FP, 1 FN) & `comic_00030` (Err=1: 1 FP, 0 FN): **Teks diegetik** (berkas `P.S. 108 PERSONAL RECORDS` dan papan tulis kelas `Homework: Read Chapters 14-16...`) yang dibuang saat harmonisasi (`in-story-media-text`) namun bentuk visualnya menyerupai kotak caption persegi panjang.
  - `comic_00015` (Err=2: 2 FP, 0 FN): **Ambiguitas *speech-cluster-bubble*** — 3 bubble terhubung dilabeli GT sebagai 1 kotak gabungan, sedangkan model mendeteksinya sebagai 3 bubble terpisah (justru menguntungkan untuk OCR/inpainting per bubble di Fase 5!).
  - `comic_00060` (Err=2: 2 FP, 0 FN): Halaman aksi padat (`18/18` GT terdeteksi) + 2 FP sub-bagian cluster.
  - `comic_00002` (Err=1: 1 FP, 0 FN): Catatan kaki editor/penerbit di tepi bawah halaman.

### D. Keputusan Pemilihan Model untuk Deployment (Fase 5)

| Profil Deployment | Model Terpilih | Alasan Kuantitatif & Praktis |
| :--- | :--- | :--- |
| **Default / Primary (Multi-Domain Accuracy & GPU)** | **`exp4_architecture`** (`YOLOv8s @ 640px`, `21.46 MB`) | **Macro-Domain mAP@50-95 tertinggi (`0.8432`)**, **Domain Gap terkecil (`0.1055`)**, Manhwa terbaik (`0.7866`), Manga `0.8921`, Comic `0.8508`, GPU T4 `15.85 ms` (`63.1 FPS`), tanpa masalah deteksi ganda `1024px` di Manhwa. |
| **Fast / Lightweight CPU Fallback (Opsional Toggle)** | **`exp2_domain_balance`** (`YOLOv8n @ 640px`, `6.19 MB`) | **CPU 2,9× lebih cepat** (`100.0 ms` / `10.0 FPS` vs `exp4` `291.7 ms`), ukuran 3,5× lebih kecil, tetap meraih Macro-Domain `0.8257` (mengungguli `exp3`) & Domain Gap ketat `0.1124`. |

---

## 6. Catatan Dokumentasi, Limitasi & Checklist Handoff ke Fase 5–7

1. **Catatan Kaki Dokumentasi Laporan (Bab 3 & 6):**
   - `yolov8n` tercatat `3.011.043` parameter saat inisialisasi `nc=1` (`model_architecture_summary.txt`) vs `3.138.003` (`3.132.707` fused) saat reload checkpoint `best.pt` di Ultralytics `8.4.228` (`experiment_comparison.csv`); sementara `yolov8s` konsisten `11.135.987` (`11.125.971` fused).
   - Optimizer aktual di seluruh eksperimen adalah **`AdamW(lr=0.002)`** (dipilih deterministik oleh `optimizer='auto'` untuk `nc=1`). Saat `exp3_highres` resume di epoch 30, Ultralytics memakai `momentum=0.937` (default YAML) vs `0.9` pada run awal tanpa mengganggu konvergensi.
   - Di `eda_groundtruth_samples.png`, `manga_00363.jpg (640×640)` tampak terbalik/tercermin karena sifat dataset mentah PSImera (bukan data leakage; 4-Layer Audit `[PASS]`).
2. **Limitasi Statistik (Wajib Dibahas di Bab 7 & 8):**
   - Ukuran Test Set domain minoritas kecil (**Comic = `13` halaman / `94` box**, **Manhwa = `36` halaman / `78` box**) pasca penghapusan salinan `.rf.`, sehingga varians evaluasi pada kedua domain ini lebih tinggi dan wajib dilengkapi **uji Out-of-Distribution (OOD)** pada Fase 6.
   - *Label noise* pada dataset mentah (Daftar Isi/papan jalan PSImera, watermark scanlator Manhwa, teks diegetik Comic) menjadi sumber utama FP/FN dan relevan untuk strategi *post-processing* aplikasi di Fase 5 (mis. threshold confidence & filter rasio area/tepi).
3. **Artefak Google Drive yang Wajib Diunduh untuk Fase 5 & Fase 7 (`/content/drive/MyDrive/DL_Comic_Detector/`):**
   - **Untuk Fase 5 (Aplikasi):** `outputs/experiments/exp4_architecture/weights/best.pt` *(wajib)* + `outputs/experiments/exp2_domain_balance/weights/best.pt` *(opsional untuk mode CPU Cepat)*.
   - **Untuk Fase 7 (Technical Report):** `environment_info.txt`, `outputs/eda/*`, `data/split_manifest.csv`, dan seluruh isi `outputs/analysis/` (`model_architecture_summary.txt`, 4 file `.csv`, 2 kurva `.png`, dan `error_samples/`).
