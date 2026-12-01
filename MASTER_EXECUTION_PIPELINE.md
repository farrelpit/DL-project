# Master Execution Prompt — Multi-Domain Comic Speech Bubble Detection (Google Colab)

Ini adalah proyek final mata kuliah Deep Learning yang mewajibkan eksperimen terstruktur, transparansi arsitektur (non-black-box), dan seluruh data/metrik berasal 100% dari hasil eksekusi nyata tanpa angka dummy.

## Konteks & Peran
Bertindaklah sebagai Deep Learning Engineer. Bantu saya menyusun dan mengeksekusi **1 buah Google Colab Notebook (`comic_bubble_detection_pipeline.ipynb`)** secara modular dan *reproducible* untuk tugas *Object Detection* multi-domain (**Speech Bubble Detection** pada Manga hitam-putih, Manhwa berwarna, dan Komik Barat berwarna) menggunakan PyTorch & Ultralytics YOLO.

## Sumber Dataset yang Digunakan
1. **Manga:** Hugging Face `PSImera/manga_bubbles_detect` (~2.671 gambar, 1 kelas `location-of-bubbles`).
2. **Manhwa:** Roboflow Universe `manhwabubbles/manhwa-bubbles` (~281 gambar / versi terbaru format YOLOv8, kelas meliputi `Bubble`, `Bubble-text`, `square`, `scream`, `SFX`).
3. **Komik Barat:** Roboflow Universe `comic-speech-bubbles/comicbubbles` (~90 gambar format YOLOv8, 11 subtipe bubble).

## Struktur Folder & Output File (Google Drive)
Seluruh kode wajib mengikuti struktur path berikut secara konsisten:

```text
/content/drive/MyDrive/DL_Comic_Detector/
├── comic_bubble_detection_pipeline.ipynb     # 1 Master Notebook untuk seluruh Fase 2–4
├── environment_info.txt                      # Info GPU, CUDA, PyTorch, Ultralytics, seed
├── data/
│   ├── raw/
│   │   ├── psimera_manga/                    # Export dari Hugging Face
│   │   ├── roboflow_manhwa/                  # Export YOLOv8 dari Roboflow
│   │   └── roboflow_comic/                   # Export YOLOv8 dari Roboflow
│   ├── merged_clean/                         # Hasil harmonisasi kelas (0: speech_bubble) & cleaning
│   ├── split/                                # Hasil Stratified Split 70/15/15 (train/val/test)
│   ├── split_manifest.csv                    # Daftar file, domain, dan split (anti-leakage)
│   ├── train_oversampled.txt                 # Daftar path train dengan oversampling manhwa & comic
│   ├── data.yaml                             # Config dataset gabungan (distribusi alami)
│   ├── data_oversampled.yaml                 # Config dataset dengan train oversampling domain minoritas
│   ├── data_test_manga.yaml                  # Config evaluasi khusus Test Set Manga
│   ├── data_test_manhwa.yaml                 # Config evaluasi khusus Test Set Manhwa
│   └── data_test_comic.yaml                  # Config evaluasi khusus Test Set Comic
└── outputs/
    ├── eda/                                  # Artefak untuk Laporan Bab 2
    │   ├── harmonization_audit.json          # Log jumlah kelas/box disimpan vs dibuang per dataset
    │   ├── manhwa_overlap_check.png          # 5 sampel visual cek tumpang tindih Bubble vs Bubble-text
    │   ├── eda_summary.json                  # Statistik gambar, box, resolusi, dan rasio per domain
    │   ├── eda_domain_distribution.png       # Grafik perbandingan jumlah gambar & box antar domain
    │   ├── eda_bbox_distribution.png         # Distribusi luas & rasio aspek box (Manga vs Manhwa vs Comic)
    │   └── eda_groundtruth_samples.png       # Grid 3x3 GT box (3 Manga, 3 Manhwa, 3 Comic)
    ├── experiments/                          # Artefak untuk Laporan Bab 3, 5, 6
    │   ├── exp0_baseline/                    # weights/best.pt, results.csv, args.yaml, kurva bawaan
    │   ├── exp1_augmentation/                # (struktur identik)
    │   ├── exp2_domain_balance/              # (struktur identik)
    │   ├── exp3_highres/                     # (struktur identik)
    │   └── exp4_architecture/                # (struktur identik)
    └── analysis/                             # Artefak untuk Laporan Bab 6 & 7
        ├── model_architecture_summary.txt    # Ringkasan Backbone/Neck/Head, parameter, GFLOPs, loss
        ├── experiment_comparison.csv         # Tabel global Test Set: P, R, mAP@50, mAP@50-95, waktu, MB
        ├── domain_performance_comparison.csv # Tabel mAP per domain (Manga vs Manhwa vs Comic) tiap exp
        ├── combined_loss_curves.png          # Grafik Train vs Val Loss (Box, Cls, DFL) semua eksperimen
        ├── combined_map_curves.png           # Grafik Val mAP@50 & mAP@50-95 semua eksperimen
        ├── inference_benchmark.csv           # Latency (ms/img) GPU T4 vs CPU & ukuran model (MB)
        ├── error_analysis_log.csv            # Log TP, FP, FN per gambar Test Set + label domain
        └── error_samples/                    # 15 gambar error terburuk (5 Manga, 5 Manhwa, 5 Comic)
```

## Aturan Keras Eksekusi
1. **Persistent Storage:** Seluruh proses simpan/muat dataset, checkpoint YOLO (`project=`), log, dan grafik wajib diarahkan ke `/content/drive/MyDrive/DL_Comic_Detector/`.
2. **Idempotent / Resumable:** Setiap blok eksperimen wajib mengecek apakah `weights/best.pt` sudah ada di Drive agar tidak mengulang training dari nol saat runtime Colab *disconnect*.
3. **Reproducibility:** Kunci *random seed* (`seed=42`, `deterministic=True`) di seluruh tahap split dan training, serta catat spesifikasi hardware (`nvidia-smi`, versi Python/PyTorch/CUDA/Ultralytics) ke `environment_info.txt`.
4. **Anti-Data Leakage:** Penanganan *domain imbalance* (*oversampling*) **HANYA boleh dilakukan pada Train Set setelah proses split selesai**. Validation Set dan Test Set harus tetap murni tanpa duplikasi.
5. **Integritas Data:** Dilarang keras membuat angka metrik *dummy* atau mengarang hasil; seluruh tabel dan grafik wajib di-generate otomatis dari file log hasil eksekusi nyata.

---

## BAGIAN 1 — Fase 2: Multi-Domain Acquisition, Label Harmonization, Cleaning, EDA & Stratified Split
Tulis kode Python terstruktur (dipisah per sel Colab yang jelas) untuk menjalankan tahapan berikut:

1. **Akuisisi 3 Dataset ke `data/raw/`:**
   * **PSImera:** Unduh via `datasets.load_dataset("PSImera/manga_bubbles_detect")`. Inspeksi struktur kolom dan format koordinat *bounding box* pada sampel pertama sebelum mengekspor gambar + label ke format YOLO normalized `[class_id, x_center, y_center, width, height]` di `data/raw/psimera_manga/`.
   * **Manhwa-Bubbles & ComicBubbles:** Sediakan blok unduh via library `roboflow` (dengan placeholder `ROBOFLOW_API_KEY` yang dibaca dari Colab Secrets/`userdata`) serta opsi fallback membaca file `.zip` manual dari Drive jika sudah diunggah. Ekstrak ke `data/raw/roboflow_manhwa/` dan `data/raw/roboflow_comic/`.

2. **Inspeksi Konflik Kelas & Label Harmonization (`0: speech_bubble`):**
   * Cetak daftar lengkap kelas (`names`) dan jumlah *bounding box* per kelas dari ketiga dataset mentah.
   * **Audit Overlap Manhwa:** Plot 5 gambar sampel dari `Manhwa-Bubbles` ke `outputs/eda/manhwa_overlap_check.png` dengan warna berbeda antara kelas `Bubble` dan `Bubble-text`, lalu hitung rasio *containment/IoU* antar keduanya. Jika `Bubble-text` secara konsisten berada di dalam `Bubble`, buang `Bubble-text` agar tidak menciptakan kotak *ground truth* bertumpuk.
   * **Aturan Remapping ke 1 Kelas (`0: speech_bubble`):**
     * `PSImera`: semua box → `0`.
     * `Manhwa-Bubbles`: simpan & map `Bubble`, `square`, `scream` → `0`; buang `SFX` (dan buang `Bubble-text` jika terkonfirmasi tumpang tindih).
     * `ComicBubbles`: simpan & map semua kelas bubble dialog/narasi/pikiran → `0`; buang kelas non-bubble (jika ada seperti `SFX`, `panel`, `character`).
   * **Domain Prefixing:** Salin seluruh gambar & label hasil harmonisasi ke `data/merged_clean/` dengan awalan nama file wajib: `manga_`, `manhwa_`, dan `comic_`.
   * Simpan log jumlah gambar/box yang dipertahankan dan dibuang per dataset ke `outputs/eda/harmonization_audit.json`.

3. **Cleaning & Validasi Integritas:**
   * Deteksi dan hapus: (a) gambar korup/tidak dapat dibuka, (b) gambar duplikat berdasarkan hash MD5, (c) file label kosong setelah filter, dan (d) koordinat YOLO di luar rentang `[0, 1]` atau `width/height <= 0`.
   * Cetak ringkasan jumlah gambar & box sebelum vs sesudah cleaning per domain.

4. **Exploratory Data Analysis (EDA) Multi-Domain:**
   * Hitung statistik global dan per domain (`manga`, `manhwa`, `comic`): jumlah gambar, jumlah box, rata-rata box/gambar, distribusi resolusi gambar, serta distribusi ukuran area & *aspect ratio* box (untuk membuktikan perbedaan bentuk bubble vertikal manga vs horizontal manhwa/komik). Simpan ke `outputs/eda/eda_summary.json`.
   * Generate 3 visualisasi:
     * `outputs/eda/eda_domain_distribution.png` (bar chart ketimpangan jumlah gambar & box antar domain).
     * `outputs/eda/eda_bbox_distribution.png` (histogram/KDE luas area & *aspect ratio* box per domain).
     * `outputs/eda/eda_groundtruth_samples.png` (grid 3×3 sampel dengan kotak GT: baris 1 Manga, baris 2 Manhwa, baris 3 Comic).

5. **Stratified Split & Konfigurasi YAML:**
   * Lakukan **Stratified Split** per domain (`seed=42`) dengan rasio **70% Train / 15% Validation / 15% Test** agar setiap domain terwakili secara proporsional di semua split. Simpan peta pembagian ke `data/split_manifest.csv`.
   * Generate 5 file konfigurasi:
     * `data/data.yaml`: Train/Val/Test gabungan (distribusi alami).
     * `data/train_oversampled.txt` & `data/data_oversampled.yaml`: Khusus pada **Train Set**, gandakan referensi path gambar `manhwa_` (4×) dan `comic_` (6×) untuk menyeimbangkan paparan domain minoritas saat training, sementara Val dan Test tetap identik dengan `data.yaml`.
     * `data/data_test_manga.yaml`, `data/data_test_manhwa.yaml`, `data/data_test_comic.yaml`: Masing-masing mengarah hanya ke subset Test Set per domain untuk evaluasi terstratifikasi.

---

## BAGIAN 2 — Fase 3: Model Construction & Eksperimen Terstruktur
1. **Dokumentasi Arsitektur (Non-Black-Box):**
   * Muat `yolov8n.pt` dan `yolov8s.pt`, lalu ekstrak dan simpan jumlah layer, total parameter, GFLOPs, ringkasan komponen Backbone/Neck/Detection Head, serta komponen *loss function* (Box CIoU, DFL, Cls BCE) ke `outputs/analysis/model_architecture_summary.txt`.

2. **Eksekusi 5 Skenario Eksperimen (1 Baseline + 4 Variasi Terkontrol):**
   Jalankan masing-masing selama `50 epochs` (`patience=15`, `seed=42`, `deterministic=True`, `save=True`) dan arahkan output ke `outputs/experiments/<nama_eksperimen>/`:

   | Folder Eksperimen | Model | Dataset YAML | Konfigurasi Utama | Variabel yang Diuji |
   | :--- | :--- | :--- | :--- | :--- |
   | `exp0_baseline` | `yolov8n.pt` | `data.yaml` | `imgsz=640`, `batch=16`, `lr0=0.01`, `mosaic=0.0`, `degrees=0.0`, `fliplr=0.0`, `hsv_h=0.0`, `hsv_s=0.0`, `hsv_v=0.0` | Baseline murni tanpa augmentasi tambahan & distribusi domain alami |
   | `exp1_augmentation` | `yolov8n.pt` | `data.yaml` | `imgsz=640`, `batch=16`, `lr0=0.01`, `mosaic=1.0`, `degrees=10.0`, `scale=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4` | Efek Data Augmentation (geometris + warna HSV untuk menjembatani B&W vs berwarna) |
   | `exp2_domain_balance` | `yolov8n.pt` | `data_oversampled.yaml` | `imgsz=640`, `batch=16`, `lr0=0.01`, + setting augmentasi terbaik dari `exp0`/`exp1` | Efek *Train-only Oversampling* terhadap performa domain minoritas (Manhwa & Comic) |
   | `exp3_highres` | `yolov8n.pt` | YAML terbaik (`exp0`–`exp2`) | `imgsz=1024`, `batch=8`, + setting augmentasi terbaik | Efek resolusi input tinggi terhadap deteksi bubble/teks berukuran kecil |
   | `exp4_architecture` | `yolov8s.pt` | YAML terbaik (`exp0`–`exp2`) | `imgsz=640`, `batch=16`, + setting augmentasi terbaik | Trade-off kapasitas arsitektur lebih besar vs kecepatan inferensi |

   *Pastikan skrip juga mencatat durasi training aktual (menit) tiap eksperimen.*

---

## BAGIAN 3 — Fase 4: Evaluasi Global & Per-Domain, Training Analysis & Error Analysis
Tulis skrip analisis terpadu yang membaca seluruh `results.csv` dan `weights/best.pt` dari eksperimen yang selesai:

1. **Evaluasi Test Set Global & Per-Domain (Stratified Evaluation):**
   * Evaluasi `best.pt` dari setiap eksperimen pada: (a) Test Set Gabungan (`data.yaml`, `split='test'`), (b) Test Set Manga (`data_test_manga.yaml`), (c) Test Set Manhwa (`data_test_manhwa.yaml`), dan (d) Test Set Comic (`data_test_comic.yaml`).
   * Simpan metrik global (**Precision, Recall, mAP@50, mAP@50-95, Training Time, Parameters, Model Size MB**) ke `outputs/analysis/experiment_comparison.csv`.
   * Simpan perbandingan metrik **per domain** antar eksperimen ke `outputs/analysis/domain_performance_comparison.csv` untuk melihat secara objektif apakah peningkatan mAP terjadi merata atau hanya didominasi Manga.

2. **Benchmark Komputasi (GPU vs CPU):**
   * Jalankan *warmup* + benchmark inferensi pada 50 gambar Test Set (campuran 3 domain) untuk setiap model `best.pt` pada **GPU (T4)** dan **CPU** (catat rata-rata `preprocess`, `inference`, `postprocess`, dan total latency dalam ms/gambar). Simpan ke `outputs/analysis/inference_benchmark.csv`.

3. **Visualisasi Kurva Training Gabungan:**
   * Baca seluruh `results.csv` menggunakan `pandas` & `matplotlib` untuk membuat:
     * `outputs/analysis/combined_loss_curves.png`: Subplot perbandingan *Train vs Val Loss* (Box, Cls, DFL) per epoch antar eksperimen untuk mendiagnosis *overfitting/underfitting/konvergensi*.
     * `outputs/analysis/combined_map_curves.png`: Grafik perkembangan *Val mAP@50* dan *Val mAP@50-95* per epoch seluruh eksperimen dalam satu kanvas.

4. **Automated Visual Error Analysis Multi-Domain (Model Terbaik):**
   * Jalankan inferensi model terbaik pada seluruh Test Set (`conf=0.25`, `iou=0.50`).
   * Hitung **TP, FP, FN** per gambar menggunakan pencocokan `IoU >= 0.50`, lalu simpan ke `outputs/analysis/error_analysis_log.csv` (wajib menyertakan kolom `filename`, `domain`, `gt_count`, `pred_count`, `tp`, `fp`, `fn`, `total_error`).
   * Ambil **15 gambar dengan `total_error` tertinggi secara seimbang antar domain** (5 terburuk dari Manga, 5 dari Manhwa, 5 dari Comic), lalu simpan visualisasinya ke `outputs/analysis/error_samples/` dengan kotak **Ground Truth warna Hijau** dan **Prediksi Model warna Merah (+ skor confidence)** agar pola kegagalan tiap gaya komik dapat dianalisis secara visual di laporan.

---

## Instruksi Eksekusi
Kerjakan bertahap. Buatkan kode lengkap untuk **Setup Awal + BAGIAN 1** dulu, tunggu konfirmasi saya sebelum lanjut ke **BAGIAN 2** dan **BAGIAN 3**.