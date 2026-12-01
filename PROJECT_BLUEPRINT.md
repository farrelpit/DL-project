# Project Blueprint & End-to-End Goal — Multi-Domain Comic Translator System

Dokumen ini mendefinisikan visi menyeluruh, arsitektur *end-to-end*, ruang lingkup teknis, dan target *deployment* untuk Final Project **COMP6826001 — Deep Learning**.

---

## 0. Peta Dokumen Proyek (Konteks untuk AI)
Proyek ini dipecah menjadi dua dokumen utama agar eksekusi eksperimen model dan pengembangan aplikasi tetap terpisah secara bersih:

| Dokumen | Cakupan Fase | Peran & Instruksi untuk AI |
| :--- | :--- | :--- |
| **`PROJECT_BLUEPRINT.md`** *(Dokumen ini)* | **Fase 1 – Fase 7** *(End-to-End)* | Referensi utama arsitektur sistem utuh, pembagian tanggung jawab *Core DL vs Modul Pendukung*, target *deployment* aplikasi, evaluasi dunia nyata, dan daftar deliverables laporan. |
| **`MASTER_EXECUTION_PIPELINE.md`** *(Master Execution Prompt — Multi-Domain Comic Speech Bubble Detection)* | **Fase 2, Fase 3, Fase 4** *(Google Colab Only)* | Spesifikasi eksekusi teknis mendalam untuk **1 Master Notebook (`comic_bubble_detection_pipeline.ipynb`)**: akuisisi 3 dataset, *label harmonization*, EDA, *stratified split*, 5 skenario training YOLO, evaluasi global/per-domain, benchmark komputasi, dan *visual error analysis*. |

> **Aturan Batasan Konteks untuk AI:**
> * Saat mengerjakan **Fase 2–4**, ikuti spesifikasi teknis dan struktur folder Google Drive di **`MASTER_EXECUTION_PIPELINE.md`**. Jangan memasukkan kode UI/backend aplikasi (Fase 5) ke dalam notebook Colab tersebut.
> * Saat mengerjakan **Fase 5 (Deployment Aplikasi)** dan **Fase 7 (Technical Report)**, gunakan artefak nyata hasil eksekusi **`MASTER_EXECUTION_PIPELINE.md`** (`best.pt`, `eda_summary.json`, `experiment_comparison.csv`, `domain_performance_comparison.csv`, grafik, dll.) sebagai satu-satunya *source of truth* tanpa mengarang angka metrik.

---

## 1. Real-World Problem & Tujuan Akhir
* **Target User / Stakeholder:** Pembaca komik digital lintas bahasa (manga Jepang, manhwa Korea, manhua Mandarin, dan komik Barat Inggris) yang membaca rilis bahasa asli (*raw*) sebelum terjemahan resmi tersedia.
* **Permasalahan Nyata:** Menerjemahkan komik secara manual (screenshot → unggah ke penerjemah → baca terpisah) memutus alur membaca. Sementara itu, alat penerjemah layar sederhana sering menimpa teks terjemahan di atas teks asli (*double text*), sehingga tampilan berantakan dan sulit dibaca.
* **Tujuan Akhir Proyek:** Membangun **Working Deep Learning Comic Translator Application** secara *end-to-end* yang menerima halaman komik, mendeteksi lokasi *speech bubble* lintas gaya gambar (hitam-putih maupun berwarna), menghapus teks asli secara bersih di dalam *bubble*, menerjemahkan teks ke bahasa target, dan merender ulang teks terjemahan secara rapi di posisi aslinya.

---

## 2. Pembagian Scope Teknis (Core DL vs Modul Pendukung)
Agar proyek tetap realistis sekaligus memenuhi syarat teknis Deep Learning (bukan sekadar *black-box pretrained inference*), tanggung jawab sistem dibagi menjadi dua lapisan:

### A. Core Deep Learning Component — *(Diatur penuh oleh `MASTER_EXECUTION_PIPELINE.md`)*
* **Tugas:** Multi-Domain Speech Bubble Detection (*Object Detection*).
* **Dataset:** Gabungan terharmonisasi (`0: speech_bubble`) dari 3 domain:
  1. **Manga (B&W):** `PSImera/manga_bubbles_detect` (~2.671 gambar)
  2. **Manhwa (Berwarna):** `manhwabubbles/manhwa-bubbles` (~281 gambar)
  3. **Komik Barat (Berwarna):** `comic-speech-bubbles/comicbubbles` (~90 gambar)
* **Eksperimen:** 1 Baseline (`YOLOv8n`) + 4 variasi terkontrol (Data Augmentation, *Train-only Oversampling* untuk *domain imbalance*, High-Resolution `1024px`, dan Perbandingan Arsitektur `YOLOv8s`).
* **Lokasi Eksekusi:** Google Colab GPU T4 → seluruh artefak disimpan di `/content/drive/MyDrive/DL_Comic_Detector/`.

### B. Modul Pendukung Aplikasi — *(Diintegrasikan pada Fase 5 / Deployment)*
Digunakan di luar notebook eksperimen untuk melengkapi alur penerjemahan pada aplikasi akhir:
* **OCR (Vision-to-Text):** `manga-ocr` (khusus teks vertikal Jepang) dan/atau `PaddleOCR` / `EasyOCR` (multi-bahasa: Inggris, Korea, Mandarin, Jepang).
* **Machine Translation (NLP):** Model lokal ringan (`Helsinki-NLP/MarianMT` atau `NLLB-200`) atau API penerjemah untuk menerjemahkan hasil OCR ke Bahasa Indonesia / Inggris.
* **Text Removal (Inpainting):** Masking area teks di dalam *bounding box* + penghapusan bersih menggunakan `OpenCV Inpainting` (Telea/Navier-Stokes) untuk *bubble* berlatar polos, atau `LaMa Inpainting` (opsional) untuk latar kompleks.
* **Smart Text Rendering:** Penempatan teks terjemahan di dalam koordinat *bubble* menggunakan `Pillow (PIL)` dengan *auto word-wrap*, *auto font-size scaling*, dan pemusatan (*center alignment*) agar tidak keluar dari batas *bubble* maupun menimpa teks lama.

---

## 3. Arsitektur Sistem & Titik Integrasi (Handoff Boundary)

### End-to-End Inference Pipeline
```text
[User Input: Upload Halaman Komik / Paste Screenshot (Ctrl+V)]
                             │
                             ▼
              [Preprocessing & Resize Gambar]
                             │
                             ▼
   ╔══════════════════════════════════════════════════════╗
   ║ Core DL Model: Trained Speech Bubble Detector        ║
   ║ (best.pt — Artefak dari MASTER_EXECUTION_PIPELINE.md)║
   ╚══════════════════════════════════════════════════════╝
        └── Menghasilkan koordinat bounding box [x1, y1, x2, y2]
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
[Crop ROI per Bubble → OCR]       [Text Masking & Inpainting]
 (Ekstrak teks bahasa asli)       (Hapus teks asli dari bubble)
             │                               │
             ▼                               │
   [Machine Translation]                     │
 (Terjemahkan ke bahasa target)              │
             │                               │
             └───────────────┬───────────────┘
                             ▼
            [Smart Text Rendering (PIL/Pillow)]
     (Word-wrap + auto font-size + center di dalam bubble)
                             │
                             ▼
      [User Output: Halaman Komik Terjemahan + Mode Compare]
```

### Kontrak Handoff Artefak (Dari `MASTER_EXECUTION_PIPELINE.md` ke Fase Berikutnya)
| Artefak dari `MASTER_EXECUTION_PIPELINE.md` | Konsumen Hilir | Kegunaan |
| :--- | :--- | :--- |
| `outputs/experiments/<best_exp>/weights/best.pt` | **Fase 5 (Aplikasi)** | Bobot detektor *speech bubble* utama yang dimuat backend FastAPI (dipilih berdasarkan *trade-off* mAP lintas domain vs latency). |
| `outputs/eda/*` & `data/split_manifest.csv` | **Fase 7 (Laporan Bab 2)** | Bukti kuantitatif distribusi domain, *label harmonization*, cleaning, dan split bebas *data leakage*. |
| `outputs/analysis/model_architecture_summary.txt` & `args.yaml` | **Fase 7 (Laporan Bab 3 & 5)** | Dokumentasi arsitektur non-black-box, loss function, dan konfigurasi eksperimen. |
| `experiment_comparison.csv`, `domain_performance_comparison.csv`, `combined_*_curves.png` | **Fase 7 (Laporan Bab 6 & 7)** | Tabel hasil resmi Test Set, analisis perilaku training (*overfitting/konvergensi*), dan *trade-off* antar skenario. |
| `inference_benchmark.csv` & `error_samples/` | **Fase 7 (Laporan Bab 7 & 8)** | Analisis pola error visual lintas gaya komik serta dasar evaluasi kelayakan komputasi (GPU vs CPU). |

---

## 4. Target Implementasi Aplikasi (Fase 5 — MVP vs Stretch Goal)
* **Target Utama / MVP (Wajib Selesai):** **Interactive Web Application**
  * **Arsitektur:** Backend **Python (FastAPI)** yang memuat model `best.pt` dan pipeline OCR–Inpainting–Translation, dihubungkan ke Frontend Web (**React + Tailwind CSS** atau **Gradio/Streamlit** untuk prototipe cepat).
  * **Fitur Minimal MVP:**
    1. Upload gambar halaman komik (`.jpg`/`.png`/`.webp`) atau *paste* screenshot langsung dari clipboard (`Ctrl+V`).
    2. Pilihan bahasa sumber (Jepang / Korea / Mandarin / Inggris) & bahasa target (Indonesia / Inggris).
    3. Toggle tampilan **Before / After** dan opsi **Debug Overlay** (menampilkan *bounding box* + *confidence score* hasil deteksi model untuk keperluan demo dan evaluasi).
    4. Tombol unduh hasil halaman terjemahan dan indikator waktu proses (*latency*).
  * **Opsi Deployment:** Dapat dijalankan secara lokal (*localhost*) maupun di-*deploy* ke platform gratis seperti **Hugging Face Spaces** (CPU/ZeroGPU) atau **Render/Vercel** agar mudah diakses saat demo dan *user testing*.
* **Stretch Goal (Opsional jika MVP & Laporan 100% Aman):**
  * **Desktop Capture / Overlay Companion:** Skrip desktop ringan (*hotkey snipping* area layar atau deteksi layar diam saat membaca) yang mengirim tangkapan layar ke endpoint FastAPI lalu menampilkan hasil terjemahan langsung sebagai *overlay* di posisi layar yang sama.

---

## 5. Roadmap Eksekusi Menyeluruh

| Fase | Fokus Utama | Environment | Dokumen Acuan | Output Utama |
| :--- | :--- | :--- | :--- | :--- |
| **Fase 1** | Perumusan Masalah, Scope & Desain Arsitektur | Dokumentasi | `PROJECT_BLUEPRINT.md` | Blueprint proyek & pembagian tugas tim |
| **Fase 2** | Akuisisi 3 Dataset, Label Harmonization, Cleaning, EDA & Stratified Split | Google Colab | **`MASTER_EXECUTION_PIPELINE.md` (Bagian 1)** | `merged_clean/`, `split_manifest.csv`, grafik & JSON EDA |
| **Fase 3** | Model Construction & 5 Skenario Eksperimen Terstruktur | Google Colab (GPU T4) | **`MASTER_EXECUTION_PIPELINE.md` (Bagian 2)** | `best.pt` tiap eksperimen, `results.csv`, ringkasan arsitektur |
| **Fase 4** | Evaluasi Global & Per-Domain, Training Analysis & Visual Error Analysis | Google Colab | **`MASTER_EXECUTION_PIPELINE.md` (Bagian 3)** | Tabel komparasi mAP, kurva loss gabungan, benchmark GPU vs CPU, 15 gambar error |
| **Fase 5** | Integrasi Pipeline & Deployment Working Application | Lokal / FastAPI + Frontend / HF Spaces | `PROJECT_BLUEPRINT.md` | Aplikasi web penerjemah komik *end-to-end* yang berjalan stabil |
| **Fase 6** | Real-World Evaluation & User Testing | Aplikasi Live | `PROJECT_BLUEPRINT.md` | Benchmark *end-to-end latency*, uji *robustness* OOD, hasil survei 5–10 user |
| **Fase 7** | Penyusunan Technical Report (10 Bab) & AI Usage Log | Docs / PDF | `PROJECT_BLUEPRINT.md` + artefak `outputs/` | Technical Report final + paket pengumpulan Exam Apps |

---

## 6. Rencana Real-World Evaluation & User Testing (Fase 6)
Setelah aplikasi berjalan, sistem wajib diuji pada kondisi penggunaan nyata:
1. **Benchmark Komputasi End-to-End:** Mengukur *latency* per komponen (Detection vs OCR vs Translation vs Inpainting/Rendering) serta total waktu per halaman pada GPU vs CPU, penggunaan RAM/VRAM, dan ukuran file model.
2. **Uji Robustness (Out-of-Distribution):** Menguji aplikasi menggunakan 5–10 halaman komik nyata di luar dataset (misal: *webtoon* panjang *full-color*, manga hasil scan buram, bubble bertumpuk, teks miring/vertikal, dan *sound effects/SFX*).
3. **User Testing:** Melibatkan 5–10 pembaca komik sebagai responden untuk mencoba aplikasi langsung dan mengisi evaluasi terstruktur (skala 1–5 + komentar kualitatif) terkait:
   * Kemudahan penggunaan (*usability*) dan kelancaran *workflow*.
   * Kebersihan penghapusan teks lama (*inpainting*) dan kerapian posisi teks baru.
   * Kecepatan respons sistem terhadap ekspektasi saat membaca.
   * Batasan praktis yang dirasakan user di dunia nyata.

---

## 7. Deliverables Final & Kriteria Sukses

### Dua Deliverable Wajib
1. **Working Deep Learning Application/System:** Aplikasi penerjemah komik yang fungsional penuh (bukan mockup statis), menggunakan model detektor hasil *training* sendiri (`best.pt`), lengkap dengan panduan instalasi/akses demo.
2. **Technical Report (10 Bab Wajib):**
   1. *Introduction*
   2. *Dataset and Data Preparation*
   3. *Deep Learning Fundamentals and Model*
   4. *System Design and Implementation*
   5. *Experimental Methodology*
   6. *Results*
   7. *Analysis and Discussion*
   8. *Real-World Evaluation*
   9. *Conclusion*
   10. *AI Usage Declaration & AI Usage Log*

### Checklist Kelulusan Kriteria Rubrik (100%)
- [ ] **Data Preparation & Experimental Workflow (20%):** Harmonisasi 3 dataset terdokumentasi, bebas *data leakage*, 1 baseline + minimal 2 eksperimen terkontrol berjalan *reproducible* *(via `MASTER_EXECUTION_PIPELINE.md`)*.
- [ ] **Deep Learning Model Construction (20%):** Arsitektur, *loss function*, *hyperparameter*, dan strategi *fine-tuning* dijelaskan secara mendalam *(via `MASTER_EXECUTION_PIPELINE.md`)*.
- [ ] **Model Behavior & Performance Analysis (20%):** Analisis kurva *train/val loss*, perbandingan mAP global & per domain, *trade-off* komputasi, dan analisis pola kesalahan visual *(via `MASTER_EXECUTION_PIPELINE.md`)*.
- [ ] **Real-World Suitability & Limitations (15%):** Evaluasi *robustness*, biaya komputasi, skalabilitas, kelemahan praktis, serta bukti *user testing*.
- [ ] **Working Deep Learning Application (15%):** Aplikasi berjalan stabil *end-to-end* dari input halaman komik hingga output terjemahan bersih tanpa teks ganda.
- [ ] **AI Usage, Verification & Reflection (10%):** Log penggunaan AI transparan (alat, tujuan, komponen, cara verifikasi, temuan kesalahan AI), dengan 100% angka metrik dan hasil berasal dari eksperimen nyata.