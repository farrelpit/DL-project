# Multi-Domain Comic Bubble Translator Application (Phase 5 & 6)

Aplikasi web *end-to-end* untuk Final Project **COMP6826001 — Deep Learning**. Memuat model detektor *speech bubble* YOLOv8 hasil training sendiri (**`ManwgaSpeechBubble` — `MANWGA_RUN_FINDINGS.md`**), terintegrasi dengan Dual-Adapter OCR (`manga-ocr` + `EasyOCR`), Batch Machine Translation (`deep-translator` + opsional offline `MarianMT`), Background-Aware OpenCV Telea Inpainting, dan Smart Comic Text Renderer.

---

## 1. Penempatan Bobot Model Hasil Training (`app/models/`)

Unduh bobot hasil eksperimen **`ManwgaSpeechBubble`** dari Google Drive (`/content/drive/MyDrive/DL_Comic_Detector/`):

1. **Wajib (Default — All-Domain + Dark Best / Exp5):**
   `outputs/experiments/exp5_dark_multidomain_ft/weights/best.pt` → simpan sebagai `app/models/manwga_exp5_dark_yolov8s_best.pt`
2. **Disarankan (Fast CPU Mode, 2.2× lebih cepat):**
   `outputs/experiments/exp1_augmentation/weights/best.pt` → simpan sebagai `app/models/manwga_exp1_yolov8n_best.pt`
3. **Opsional Pembanding Before/After (`exp4` & `exp2`):**
   `app/models/manwga_exp4_yolov8s_best.pt` & `app/models/manwga_exp2_color_yolov8n_best.pt`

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

### C. Jalankan Aplikasi (1 Server, Port 8000)
```powershell
cd app
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```
Buka di browser:
- **Aplikasi Web:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

*(Untuk development frontend dengan hot-reload: jalankan `npm run dev` di `app/frontend` pada port `5173`, otomatis ter-proxy ke backend port `8000`.)*

---

## 3. Endpoint API Utama

| Method & Path | Fungsi |
| :--- | :--- |
| `GET /api/health` | Status server, device (`cpu`/`cuda`), daftar model tersedia, versi library |
| `POST /api/models/reload` | Pindai ulang folder `app/models/` tanpa restart server |
| `GET /api/samples` | Daftar 3 halaman sampel bawaan (Manga JP, Manhwa KR, Western Comic EN) |
| `POST /api/detect-only` | Deteksi bubble cepat + post-processing + debug overlay |
| `POST /api/translate` | Pipeline lengkap end-to-end + telemetri per tahap (`ms` & `RAM MB`) |
| `POST /api/rerender` | Re-render instan (`< 80 ms`) setelah user mengedit teks di Bubble Inspector |

---

## 4. Benchmark Otomatis Fase 6 (OOD Evaluation)

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\benchmark_phase6.py `
  --input-dir .\app\assets\samples `
  --output-dir .\app\scripts\outputs `
  --save-outputs
```
Menghasilkan:
- `app/scripts/outputs/phase6_e2e_benchmark.csv` (detail per gambar & per model)
- `app/scripts/outputs/phase6_summary.csv` (ringkasan rata-rata `detect_ms`, `ocr_ms`, `translate_ms`, `inpaint_ms`, `render_ms`, `total_ms` untuk perbandingan `exp4` vs `exp1` vs `exp2`)

---

## 5. Deployment ke Hugging Face Spaces (Docker SDK — Port 7860)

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
3. Push isi folder `app/` beserta bobot `models/manwga_*.pt` (via Git LFS) ke repository HF Space.
4. Setelah build Docker selesai, bagikan tautan publik Space kepada 5–10 responden untuk User Testing Fase 6.
