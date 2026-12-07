# Phase 5 System Design & Implementation Blueprint — Multi-Domain Comic Translator Application

**Proyek:** Final Project `COMP6826001 — Deep Learning`  
**Acuan Utama:** `PROJECT_BLUEPRINT.md` (Fase 5 & 6) & `THIRD_RUN_FINDINGS.md` (Model Final Hasil Training)  
**Target Deliverable:** Working End-to-End Deep Learning Web Application (bukan mockup statis) yang memuat model detektor hasil training sendiri (`best.pt`), berjalan stabil di **lokal (Windows CPU)** maupun siap di-*deploy* ke **Hugging Face Spaces (Docker CPU/ZeroGPU)** untuk demo & *User Testing* Fase 6.

---

## 1. Tujuan & Kriteria Sukses Fase 5 (Selaras Rubrik COMP6826001)

Mengacu pada Rubrik Final Project (*Working Deep Learning Application — 15%* & *Real-World Suitability — 15%*), aplikasi wajib memenuhi 6 syarat utama:
1. **End-to-End Real Inference:** Menerima input halaman komik (upload file `.jpg/.png/.webp` atau *paste* `Ctrl+V`), menjalankan detektor *speech bubble* hasil training sendiri (`best.pt`), menghapus teks lama tanpa menimpa teks ganda (*double text*), menerjemahkan teks ke bahasa target, dan merender ulang secara rapi.
2. **Transparansi Model & Debug Mode:** Menyediakan tampilan **Before / After Slider**, **Debug Overlay** (*bounding box*, *confidence score*, nomor urutan baca), serta panel **Bubble Inspector** untuk melihat hasil OCR → terjemahan per *bubble*.
3. **Pemilihan Model Berbasis Bukti Eksperimen (`THIRD_RUN_FINDINGS.md`):**
   - **Default — Accuracy / Multi-Domain Mode:** `exp4_architecture` (`YOLOv8s @ 640px`, `21.46 MB`) — pemenang **Macro-Domain Test mAP@50-95 (`0.8432`)**, **Domain Gap terkecil (`0.1055`)**, dan Manhwa terbaik (`0.7866`).
   - **Opsional Toggle — Fast CPU Mode:** `exp2_domain_balance` (`YOLOv8n @ 640px`, `6.19 MB`) — **2,9× lebih cepat di CPU** (`100.0 ms` vs `291.7 ms`), tetap meraih Macro-Domain `0.8257` & Domain Gap `0.1124`.
4. **Post-Processing Berbasis Temuan Error Analysis 3rd Run:** Mengatasi pola FP nyata (sub-box ber-confidence rendah, watermark/banner scanlator di tepi halaman) melalui *confidence slider*, *nested-box containment suppression*, dan *edge-banner filter* opsional.
5. **Telemetri Komputasi Real-Time (Jembatan Langsung ke Fase 6):** Setiap inferensi mencatat durasi aktual per komponen (`detect_ms`, `ocr_ms`, `translate_ms`, `inpaint_ms`, `render_ms`, `total_ms`) dan penggunaan memori agar siap diekspor untuk Bab 8 (*Real-World Evaluation*).
6. **Siap User Testing (5–10 Responden):** Dapat dijalankan lokal dalam 1 perintah sekaligus dikemas dengan `Dockerfile` untuk *deployment* gratis di Hugging Face Spaces (URL publik tanpa instalasi di sisi responden).

---

## 2. Arsitektur End-to-End Sistem

### A. Pilihan Tech Stack (Realistis untuk Lingkungan Lokal & Cloud)
Berdasarkan audit environment lokal (`Windows`, `Python 3.10.5`, `Node.js/npm` tersedia, `torch CPU-only` tanpa CUDA lokal):

| Lapisan | Teknologi Terpilih | Alasan Teknis |
| :--- | :--- | :--- |
| **Backend API** | **Python + FastAPI + Uvicorn** | Sesuai `PROJECT_BLUEPRINT.md`, bersih memisahkan inference engine & UI, otomatis memiliki Swagger UI (`/docs`), mendukung *lazy model loading* & telemetri terstruktur. |
| **Frontend Web** | **React (Vite + TypeScript) + Tailwind CSS** | Responsif, mendukung *clipboard paste* (`Ctrl+V`), *interactive Before/After split slider*, *Debug Overlay*, dan *inline edit* teks terjemahan. Hasil build (`dist/`) dapat langsung disajikan oleh FastAPI di port yang sama (`1 server`, nol konflik CORS). |
| **Core DL Detector** | **Ultralytics YOLOv8 (`exp4` / `exp2` `best.pt`)** | 100% bobot hasil training sendiri dari Fase 3 (`Third Run`), berjalan sangat cepat bahkan di CPU (`100–292 ms/halaman`). |
| **OCR Engine** | **Dual Adapter: `manga-ocr` (JP) + `EasyOCR` (KR/ZH/EN)** | `manga-ocr` unggul mutlak pada teks vertikal manga Jepang + *furigana*; `EasyOCR` berjalan murni di atas PyTorch (stabil di Windows & Linux Docker tanpa konflik DLL seperti PaddlePaddle) dan mendukung Korea, Mandarin, Inggris. |
| **Translation Engine** | **Primary: `deep-translator` (Batch Google) + Optional Local DL: `MarianMT`** | *Batch translation* menerjemahkan seluruh bubble dalam 1 panggilan cepat (`~200–400 ms`, ringan RAM) dengan *in-memory cache*; opsi *offline* `Helsinki-NLP/MarianMT` (via `transformers`) disiapkan untuk pembuktian NLP lokal tanpa internet. |
| **Inpainting (Text Removal)** | **Background-Aware Text Masking + OpenCV Telea (`cv2.INPAINT_TELEA`)** | Cepat di CPU (`~5–15 ms/bubble`), tidak merusak bingkai *bubble* maupun latar berwarna/gelap pada Manhwa & Komik Barat (jauh lebih rapi dibanding kotak putih polos). |
| **Smart Text Rendering** | **Pillow (`PIL`) + Bundled Comic Font (`.ttf`)** | *Elliptical inner padding*, *auto-contrast* (tinta hitam pada bubble terang, tinta putih pada bubble gelap), dan *binary-search font scaling + word-wrap* otomatis agar teks Indonesia yang lebih panjang tetap muat rapi. |

### B. Diagram Alur Inferensi & Data Flow

```text
[Frontend Web: Upload File / Paste Ctrl+V + Pilih Bahasa & Model]
                              │
                              ▼  POST /api/translate (multipart/form-data)
┌─────────────────────────────────────────────────────────────────────────┐
│                       FastAPI Backend Orchestrator                      │
│                                                                         │
│  [1. Core DL Detector — YOLOv8 best.pt (exp4 / exp2)]       (~100–290ms)│
│      ├─ Inference imgsz=640, conf=slider (default 0.30)                 │
│      ├─ Nested-Box Containment Suppression (IoS >= 0.80)                │
│      ├─ Edge-Banner Watermark Filter (opsional, tepi 4% atas/bawah)     │
│      └─ Reading-Order Sorter (RTL utk Manga JP | LTR utk KR/ZH/EN)      │
│                              │                                          │
│              ┌───────────────┴───────────────┐                          │
│              ▼                               ▼                          │
│  [2. Per-Bubble OCR Service]      [4. Bubble-Aware Inpainting]          │
│   ├─ JP  -> manga-ocr              ├─ Estimasi warna latar tepi dalam   │
│   └─ KR/ZH/EN -> EasyOCR           ├─ Masking stroke teks (jaga border) │
│      (crop padding + kontras)      └─ OpenCV Telea Inpainting           │
│              │                               │                          │
│              ▼                               │                          │
│  [3. Batch Translation Service]              │                          │
│   ├─ Gabung seluruh teks bubble              │                          │
│   ├─ Terjemahkan ke ID / EN                  │                          │
│   └─ Cache lokal per (src, tgt, txt)         │                          │
│              │                               │                          │
│              └───────────────┬───────────────┘                          │
│                              ▼                                          │
│  [5. Smart Text Renderer (Pillow)]                                      │
│   ├─ Auto-contrast ink (luminance bg < 128 -> teks putih + outline)     │
│   ├─ Safe elliptical inset (margin 12–15% agar tidak tabrak tepi oval)  │
│   └─ Binary-search font size + word-wrap + center alignment             │
│                              │                                          │
│                              ▼                                          │
│  [6. Telemetry & Response Builder]                                      │
│   └─ JSON: translated_img, inpainted_img, debug_img, bubbles[],         │
│            latency_breakdown (detect/ocr/translate/inpaint/render ms)   │
└─────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
[Frontend UI: Before/After Slider | Debug Overlay | Bubble Quick-Edit | Telemetry]
```

---

## 3. Desain Teknis Mendalam per Modul

### Modul 1 — Core DL Detector & Post-Processing (`backend/services/detector.py`)
Dirancang khusus menggunakan temuan error visual di `THIRD_RUN_FINDINGS.md`:
- **Model Registry:** Memindai `app/models/` saat startup. Jika `exp4_yolov8s_best.pt` dan `exp2_yolov8n_best.pt` keduanya tersedia, UI mengaktifkan pemilih model (*Accuracy Mode* vs *Fast CPU Mode*); jika baru satu yang ada, sistem otomatis menjadikannya default.
- **Confidence Default `0.30` (Slider `0.15`–`0.85`):** Berdasarkan analisis error 3rd Run, sebagian besar FP sub-box & SFX muncul pada confidence rendah (`0.26–0.44`). Menjadikan `0.30` sebagai default menjaga recall tetap tinggi (`>95%`) sambil menekan FP.
- **Nested-Box Suppression (Containment NMS):** Jika kotak `B` ber-confidence lebih rendah berada `≥ 80%` di dalam kotak `A`, `B` dibuang agar tidak terjadi *double-inpainting* dan *double-text*.
- **Edge-Banner Filter (Toggleable, default ON):** Membuang deteksi sangat pipih (`AR > 5.0` atau tinggi `< 4%` tinggi halaman) yang menempel di `4%` tepi paling atas atau paling bawah halaman—secara langsung memitigasi FP banner scanlator (`DEMONICSCANS.ORG`) dan catatan kaki penerbit (`comic_00002`).
- **Reading-Order Sorting:**
  - Mode **Manga (`ja`):** Kelompokkan baris berdasarkan koordinat `y_center` (toleransi overlap vertikal), lalu urutkan **kanan-ke-kiri** (`x_center` menurun) di tiap kelompok baris.
  - Mode **Manhwa / Comic (`ko`, `en`, `zh`):** Urutkan **atas-ke-bawah**, lalu **kiri-ke-kanan**.

### Modul 2 — OCR Multi-Bahasa (`backend/services/ocr.py`)
- **Lazy Singleton Initialization:** Model `manga-ocr` dan `EasyOCR` baru dimuat saat bahasa terkait pertama kali diminta (menjaga startup server `< 3 detik` dan menghemat RAM).
- **Routing Bahasa:**
  - `ja` (Jepang / Manga): **`manga-ocr`** — langsung menerima crop PIL RGB dari tiap *bubble*; sangat akurat pada teks vertikal, tanda baca Jepang, dan *furigana*.
  - `ko` (Korea / Manhwa): **`EasyOCR(['ko', 'en'])`** — menangani teks Korea sekaligus istilah Inggris yang sering muncul di manhwa.
  - `zh` (Mandarin / Manhua): **`EasyOCR(['ch_sim', 'en'])`**.
  - `en` (Inggris / Komik Barat & scanlation): **`EasyOCR(['en'])`** — menggabungkan baris terdeteksi secara berurutan (atas-ke-bawah) menjadi 1 kalimat utuh per *bubble* dan menormalisasi huruf kapital penuh (*ALL CAPS* khas komik) menjadi *sentence case* sebelum diterjemahkan agar kualitas terjemahan lebih natural.
- **Skip Empty OCR:** Jika OCR mengembalikan string kosong / hanya simbol non-alfanumerik (mis. false positive pada area kosong atau SFX), *bubble* ditandai `skipped=True` sehingga **tidak di-inpaint** (mencegah kerusakan artwork jika terjadi FP!). *Ini mekanisme fail-safe dunia nyata yang sangat penting.*

### Modul 3 — Machine Translation (`backend/services/translator.py`)
- **Batching + Caching:** Seluruh teks bubble non-kosong pada 1 halaman digabung ke satu panggilan *batch* (menghemat *round-trip* jaringan 5–10×) dan di-cache dalam dictionary `(engine, src, tgt, text)` di RAM.
- **Engine Pilihan:**
  1. `google` *(Default — `deep-translator`)*: Mendukung seluruh pasangan `ja/ko/zh/en → id/en`, cepat (`~250 ms/halaman`), tidak menyedot RAM, kualitas natural untuk dialog kasual komik.
  2. `marian_local` *(Opsional Offline DL — `Helsinki-NLP/opus-mt-en-id`, dll.)*: Menggunakan `transformers` lokal bila tidak ada akses internet atau untuk demo pure-offline.

### Modul 4 — Bubble-Aware Inpainting (`backend/services/inpainting.py`)
Menghapus teks asli tanpa merusak garis tepi bubble maupun latar berwarna:
1. Ambil crop bubble `[x1, y1, x2, y2]` dengan *inner inset* `5%` (supaya garis kontur hitam bubble tetap utuh).
2. **Estimasi Warna Latar Bubble:** Ambil sampel piksel di pita bagian dalam (*inner ring* 5%–12% dari tepi crop) → hitung median warna LAB/BGR (`bg_color`) dan varians warna.
3. **Segmentasi Mask Teks:**
   - Hitung jarak warna Euclidean tiap piksel interior terhadap `bg_color` + kombinasikan dengan *adaptive thresholding* pada kanal luminance.
   - Buang *connected components* yang menyentuh batas luar crop (untuk menjamin garis kontur bubble tidak ikut terhapus).
   - Terapkan dilasi morfologis (`3×3` kernel, 2 iterasi) untuk menutup halo anti-aliasing di sekitar huruf.
4. **Inpainting:**
   - Jalankan `cv2.inpaint(roi, text_mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)`.
   - Kembalikan `clean_image` + metadata `bg_color` & `is_dark_bubble` (`luminance < 128`).

### Modul 5 — Smart Text Rendering (`backend/services/renderer.py`)
- **Bundled Font:** Menyertakan font komik berlisensi bebas (`ComicNeue-Bold.ttf` atau `NotoSans-Bold.ttf` di `app/assets/fonts/`) agar hasil identik di Windows maupun Linux Docker.
- **Elliptical Safe Zone:** Karena banyak bubble berbentuk oval/awan, teks dirender di area aman bagian dalam (`margin_x = 14%`, `margin_y = 14%` dari bbox, dengan batas minimum `4 px`) agar tidak memotong garis lengkung bubble.
- **Binary-Search Auto Font Size + Word Wrap:**
  - Cari ukuran font terbesar antara `min_px = 10` hingga `max_px = min(42, int(box_h * 0.45))` di mana teks hasil *word-wrap* (memecah berdasarkan lebar piksel aktual `font.getlength()`, bukan sekadar jumlah karakter!) muat penuh dalam `(safe_w, safe_h)`.
  - Jika bubble sangat kecil dan teks terjemahan terlalu panjang bahkan pada `10 px`, lakukan pengecilan proporsional hingga `8 px` dengan *tight line spacing* (`1.08×`).
- **Auto-Contrast & Subtle Stroke:**
  - Bubble terang (`luminance >= 128`): teks `#111111` dengan stroke tipis putih `1 px` (menjaga keterbacaan bila ada sisa gradasi latar).
  - Bubble gelap (`luminance < 128`): teks `#FFFFFF` dengan stroke tipis gelap `1.5 px`.

---

## 4. Kontrak API Backend (FastAPI)

| Method & Endpoint | Fungsi | Input Utama | Output Utama |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | Cek kesiapan server & daftar model | — | `{ status, device, available_models[], active_default, versions }` |
| `POST /api/translate` | Pipeline penuh end-to-end | `file`, `source_lang`, `target_lang`, `model_id`, `conf_threshold`, `filter_edge_banners`, `translator_engine` | `translated_image_b64`, `inpainted_image_b64`, `debug_image_b64`, `bubbles[]`, `telemetry{}` |
| `POST /api/rerender` | Re-render instan setelah user edit teks di UI | `inpainted_image_b64`, `bubbles[]` *(edited)* | `translated_image_b64`, `render_ms` (`< 80 ms`, tanpa ulang YOLO/OCR!) |
| `POST /api/detect-only` | Deteksi bubble cepat tanpa OCR/translasi | `file`, `model_id`, `conf_threshold`, `filter_edge_banners` | `debug_image_b64`, `bubbles[]`, `detect_ms` |

---

## 5. Rancangan Antarmuka Web (UX Minimalis & Fungsional untuk Demo & User Testing)

Tata letak **2-kolom modern (Dark Studio Theme)** agar halaman komik tetap menjadi fokus utama:
1. **Top Header Bar:** Judul proyek (`Comic Bubble Translator — Multi-Domain DL`), badge status model aktif (`YOLOv8s exp4 | CPU`), dan tombol cepat **Sample Gallery** (3 gambar sampel bawaan: 1 Manga, 1 Manhwa, 1 Western Comic agar dosen/penguji bisa langsung klik coba dalam 1 detik!).
2. **Sidebar Kiri (Control Panel):**
   - **Upload / Paste Zone:** Drag & drop gambar, klik pilih file, atau langsung tekan **`Ctrl+V`** di mana saja pada halaman.
   - **Pengaturan Bahasa:** Sumber (`Jepang — Manga`, `Korea — Manhwa`, `Inggris — Comic`, `Mandarin — Manhua`) → Target (`Indonesia`, `Inggris`).
   - **Model & Detector Settings:**
     - Model Detector: `YOLOv8s — Multi-Domain Best (exp4)` / `YOLOv8n — Fast CPU (exp2)`
     - Confidence Threshold slider (`0.15 – 0.85`, default `0.30`)
     - Toggle `Filter Watermark / Edge Banner` (default ON)
     - Engine Terjemahan: `Online Batch (Cepat)` / `Local MarianMT (Offline)`
   - Tombol aksi utama: **Translate Page** (+ tombol sekunder **Detect Bubbles Only**).
3. **Area Utama Kanan (Interactive Viewer + Inspector):**
   - **Mode Tampilan (Tab / Toggle):**
     - **Compare Slider** *(Before vs After geser kiri-kanan)*
     - **Translated** *(Hasil akhir penuh)*
     - **Debug Overlay** *(Kotak deteksi + skor confidence + nomor urutan baca)*
     - **Clean Inpainted** *(Menunjukkan bukti penghapusan teks asli sebelum teks baru dirender)*
   - **Action Bar:** Tombol **Download PNG** dan **Copy Result**.
   - **Telemetry Strip:** Kartu ringkas menampilkan waktu nyata setiap tahap (`Detect` | `OCR` | `Translate` | `Inpaint` | `Render` | `Total ms`) + jumlah bubble terdeteksi.
   - **Collapsible Bubble Inspector:** Daftar tiap bubble berurut (`#1, #2, ...`) menampilkan `confidence`, `OCR asli`, dan kotak input `Terjemahan` yang bisa diedit manual → tombol **Apply & Re-Render** (instan via `/api/rerender`!).

---

## 6. Struktur Direktori Implementasi (`app/`)

```text
final_project/
├── THIRD_RUN_FINDINGS.md
├── PHASE5_APP_DESIGN.md
└── app/
    ├── models/
    │   ├── README.md                  # Instruksi penempatan best.pt dari Google Drive
    │   ├── exp4_yolov8s_best.pt       # (Diunduh dari Drive: outputs/experiments/exp4_architecture/weights/best.pt)
    │   └── exp2_yolov8n_best.pt       # (Opsional: outputs/experiments/exp2_domain_balance/weights/best.pt)
    ├── assets/
    │   ├── fonts/                     # Font komik bebas lisensi (.ttf)
    │   └── samples/                   # 3 halaman sampel (Manga, Manhwa, Comic) untuk demo cepat
    ├── backend/
    │   ├── __init__.py
    │   ├── main.py                    # FastAPI app, CORS, static mount frontend/dist
    │   ├── config.py                  # Registry model, path, default hyperparameters
    │   ├── schemas.py                 # Pydantic models untuk API & telemetry
    │   └── services/
    │       ├── detector.py            # YOLOv8 loader + post-processing + reading order
    │       ├── ocr.py                 # Dual adapter: manga-ocr (JP) + EasyOCR (KR/ZH/EN)
    │       ├── translator.py          # Batch translator + cache + optional MarianMT
    │       ├── inpainting.py          # Background-aware text masking + OpenCV Telea
    │       ├── renderer.py            # Auto-contrast + elliptical inset + binary-search wrap
    │       └── pipeline.py            # End-to-end orchestrator + per-stage profiling
    ├── frontend/                      # React + Vite + TypeScript + Tailwind CSS
    │   ├── package.json
    │   ├── vite.config.ts
    │   └── src/
    │       ├── App.tsx
    │       ├── types.ts
    │       ├── services/api.ts
    │       └── components/
    │           ├── UploadZone.tsx
    │           ├── ControlPanel.tsx
    │           ├── CompareCanvas.tsx
    │           ├── BubbleInspector.tsx
    │           └── TelemetryBar.tsx
    ├── scripts/
    │   └── benchmark_phase6.py        # Otomatisasi Fase 6: uji batch OOD -> phase6_e2e_benchmark.csv
    ├── requirements.txt
    ├── Dockerfile                     # Siap deploy Hugging Face Spaces (port 7860)
    └── README.md
```

---

## 7. Strategi Deployment & Jembatan ke Fase 6 (Real-World Evaluation)

| Target | Cara Menjalankan | Kegunaan Utama |
| :--- | :--- | :--- |
| **Lokal (Windows Laptop)** | 1 virtual env (`app/.venv`), build frontend sekali (`npm run build`), lalu jalankan 1 perintah `uvicorn backend.main:app --port 8000` | Pengembangan, uji debugging cepat, demo live offline/localhost, dan eksekusi skrip benchmark CPU. |
| **Cloud Publik (Hugging Face Spaces — Docker SDK)** | Push folder `app/` + `exp4_yolov8s_best.pt` (`21.5 MB`) ke HF Space (CPU Basic gratis: 2 vCPU, 16 GB RAM, port `7860`) | Membagikan tautan publik ke **5–10 responden User Testing (Fase 6)** tanpa perlu instalasi di perangkat responden. |

**Kesiapan Fase 6 (langsung terintegrasi sejak Fase 5):**
1. **End-to-End Computational Benchmark:** Skrip `app/scripts/benchmark_phase6.py` memproses folder halaman komik OOD (5–10 halaman nyata lintas gaya: webtoon panjang, manga scan buram, SFX padat, bubble gelap) menggunakan pipeline aktual dan menghasilkan CSV rata-rata `detect_ms`, `ocr_ms`, `translate_ms`, `inpaint_ms`, `render_ms`, `total_ms`, serta perbandingan `exp4` vs `exp2`.
2. **Evidence untuk Technical Report (Bab 4 & Bab 8):** Tangkapan layar UI (Before/After, Debug Overlay, Clean Inpainted, Telemetry Bar) + kasus gagal OOD nyata menjadi bukti langsung *Real-World Suitability & Limitations*.

---

## 8. Tahapan Implementasi Bertahap (Langkah Berikutnya)

1. **Prasyarat File Bobot (dari Google Drive Anda):**
   - Unduh `outputs/experiments/exp4_architecture/weights/best.pt` → simpan sebagai `app/models/exp4_yolov8s_best.pt`.
   - *(Sangat disarankan)* Unduh juga `outputs/experiments/exp2_domain_balance/weights/best.pt` → simpan sebagai `app/models/exp2_yolov8n_best.pt` agar fitur *Model Switcher* (*Accuracy* vs *Fast CPU*) dapat didemokan langsung.
2. **Step 5.1 — Setup Backend Core & Detector:** Buat struktur `app/backend/`, virtual environment `.venv`, instalasi dependensi, dan verifikasi endpoint `/api/health` & `/api/detect-only` menggunakan `best.pt`.
3. **Step 5.2 — Implementasi Pipeline OCR → Translation → Inpainting → Renderer:** Bangun seluruh modul `services/` + uji visual end-to-end pada sampel Manga, Manhwa, dan Western Comic.
4. **Step 5.3 — Implementasi Frontend React + Tailwind:** Bangun UI *Compare Slider*, *Ctrl+V Paste*, *Debug Overlay*, *Bubble Inspector (Quick Edit)*, dan *Telemetry Bar*, lalu integrasikan dengan FastAPI.
5. **Step 5.4 — Verifikasi End-to-End & Packaging Docker:** Uji seluruh alur di browser lokal + siapkan `Dockerfile` untuk HF Spaces dan `scripts/benchmark_phase6.py` untuk Fase 6.
