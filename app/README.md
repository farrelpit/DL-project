# Multi-Domain Comic Bubble Translator Application (Phase 5 & 6)

Aplikasi *end-to-end* untuk Final Project **COMP6826001 — Deep Learning** yang terdiri dari **Interactive Web App (FastAPI + React/Tailwind)** dan **Chrome/Edge Browser Extension (Floating App)**. Aplikasi memuat model detektor *speech bubble* YOLOv8 hasil training sendiri (**`ManwgaSpeechBubble` + `exp5_dark_multidomain_ft` — lihat `../MANWGA_RUN_FINDINGS.md`**), terintegrasi dengan Auto-Detect Dual OCR (`manga-ocr` + `EasyOCR`), Batch Machine Translation (`deep-translator` + opsional offline `MarianMT`), Background-Aware OpenCV Telea Inpainting, dan Smart Comic Text Renderer.

---

## 1. Bobot Model Hasil Training (`app/models/`)

Keempat bobot hasil eksperimen **`ManwgaSpeechBubble`** sudah tersedia di `app/models/` (atau dapat disinkronkan ulang dari Google Drive `/content/drive/MyDrive/DL_Comic_Detector/`):

1. **Default — All-Domain + Dark Best (`exp5`):**
   `app/models/manwga_exp5_dark_yolov8s_best.pt` (`21.46 MB` — Manwga `mAP@50 0.9862`, Multi-Domain Macro `0.8443`, Dark Stress `mAP@50 0.9839`).
2. **Fast CPU Mode (`exp1`, ~2.2× lebih cepat di CPU):**
   `app/models/manwga_exp1_yolov8n_best.pt` (`6.21 MB` — Manwga `mAP@50 0.9865`, `mAP@50-95 0.8402`).
3. **Pembanding Before/After (`exp4` & `exp2`):**
   `app/models/manwga_exp4_yolov8s_best.pt` & `app/models/manwga_exp2_color_yolov8n_best.pt`.

---

## 2. Menjalankan Secara Lokal (Windows / macOS / Linux)

### A. Backend (Python Virtual Environment)
```powershell
cd app
# Jika belum ada .venv:
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### B. Build Frontend (Sekali Saja — Disajikan Langsung oleh FastAPI)
```powershell
cd app\frontend
npm install
npm run build
```

### C. Jalankan Aplikasi (1 Server, Port `8000`)
```powershell
cd app
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

Buka di browser:
- **Aplikasi Web:** `http://127.0.0.1:8000`
- **Demo Reader (untuk uji Chrome Extension):** `http://127.0.0.1:8000/demo-reader`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

*(Untuk development frontend dengan hot-reload: jalankan `npm run dev` di `app/frontend` pada port `5173`, otomatis ter-proxy ke backend port `8000`.)*

### D. Pasang Browser Extension (Floating App)
1. Buka `chrome://extensions/` (atau `edge://extensions/`) dan aktifkan **Developer mode**.
2. Klik **Load unpacked** → pilih folder `app/extension/`.
3. Arahkan ke `http://127.0.0.1:8000/demo-reader` atau situs baca komik online. Lihat panduan fitur lengkap di [extension/README.md](extension/README.md).

---

## 3. Endpoint API & Fitur Utama

| Method & Path | Fungsi |
| :--- | :--- |
| `GET /api/health` | Status server, device (`cpu`/`cuda`), daftar model tersedia, active default, versi library |
| `POST /api/models/reload` | Pindai ulang folder `app/models/` tanpa restart server |
| `GET /api/samples` | Daftar 3 halaman sampel bawaan (Manga JP, Manhwa KR, Western Comic EN) |
| `POST /api/detect-only` | Deteksi bubble cepat (termasuk *tiled detection* untuk webtoon panjang) + debug overlay |
| `POST /api/translate` | Pipeline lengkap end-to-end (`source_lang=auto/ja/ko/zh/en`) + telemetri tahap, RAM, & *Detect/OCR confidence* |
| `POST /api/translate-seam` | *Vertical Seam Stitching* otomatis untuk *speech bubble* yang terpotong di batas 2 gambar webtoon berurutan |
| `POST /api/rerender` | Re-render instan (`< 90 ms`) setelah user mengedit teks di Bubble Inspector |
| `GET /demo-reader` | Halaman pembaca demo lokal untuk menguji *Floating Toolbar* Browser Extension |

> **Tips Demo:** Di sidebar Web App maupun Popup Extension, aktifkan toggle **Show Timing & Confidence** pada bagian *Debug* untuk menampilkan `TelemetryBar` (*latency* per tahap & rata-rata *Detect/OCR confidence*).

---

## 4. Verifikasi Fase 5 & Benchmark Otomatis Fase 6

### A. Verifikasi Fase 5 (`verify_phase5.py`)
```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\verify_phase5.py
```
Memverifikasi *post-processing* detektor (nested IoS, edge-banner, RTL/LTR), *auto-detect* skrip `JA/KO/ZH/EN`, *inpainting* + *rendering* (`text_box`), `/api/rerender`, `/api/health`, `/api/samples`, `/api/detect-only` (halaman standar & *tiled webtoon* `700×3600`), `/api/models/reload`, `/demo-reader` + header PNA Chrome, dan penyajian bundle frontend `dist/`.

### B. Benchmark End-to-End Fase 6 (`benchmark_phase6.py`)
```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\benchmark_phase6.py `
  --input-dir <folder_halaman_ood_nyata> `
  --output-dir .\app\scripts\outputs\phase6_ood `
  --models manwga_exp5_dark_yolov8s manwga_exp1_yolov8n `
  --save-outputs
```
Menghasilkan:
- `phase6_e2e_benchmark.csv` (detail per gambar & per model: `detect_ms`, `ocr_ms`, `translate_ms`, `inpaint_ms`, `render_ms`, `total_ms`, `memory_mb`, `avg_detect_conf`, `avg_ocr_conf`)
- `phase6_summary.csv` (ringkasan rata-rata perbandingan antar model)

---

## 5. Deployment Docker & Hugging Face Spaces (Port `7860`)

File `app/Dockerfile` (*multi-stage*: `node:22-slim` + `python:3.11-slim`) dan `app/.dockerignore` sudah dikonfigurasi untuk build bersih tanpa menyertakan `.venv` maupun `node_modules` lokal.

### Uji Docker Lokal
```powershell
cd app
docker build -t comic-dl-translator .
docker run -p 7860:7860 comic-dl-translator
```

### Deploy ke Hugging Face Spaces (Docker SDK)
1. Buat Space baru di Hugging Face dengan **SDK: Docker** (hardware gratis: *CPU Basic — 2 vCPU, 16 GB RAM*).
2. Tambahkan header metadata YAML di bagian atas `README.md` Space:
   ```yaml
   ---
   title: Multi-Domain Comic Bubble Translator
   emoji: 💬
   colorFrom: indigo
   colorTo: purple
   sdk: docker
   app_port: 7860
   ---
   ```
3. Push isi folder `app/` (termasuk `Dockerfile`, `.dockerignore`, dan bobot `models/manwga_*.pt` via Git LFS) ke repository HF Space.
4. Setelah build Docker selesai, bagikan tautan publik Space kepada 5–10 responden untuk User Testing Fase 6.
