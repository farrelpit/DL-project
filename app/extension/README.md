# Comic DL Translator — Browser Extension (Floating App)

Browser extension (Manifest V3 untuk Chrome / Edge / Brave) yang mengubah pipeline Deep Learning (`farrelpit/DL-project`) menjadi **Floating App** langsung di atas halaman manga, manhwa, dan komik online.

## Fitur Utama

1. **Floating Toolbar di Atas Panel Komik:**
   - **Translate:** Menerjemahkan panel langsung di tempat (*in-place*) menggunakan detektor YOLOv8 hasil training (`ManwgaSpeechBubble`), Dual OCR (`manga-ocr` + `EasyOCR`), Batch MT (`Google` / `MarianMT`), Telea Inpainting, dan Smart Comic Text Renderer.
   - **Toggle Auto Translate:** Otomatis mendeteksi dan menerjemahkan panel yang terlihat saat *scroll* halaman webtoon/manga.
   - **Automatic Vertical Seam Stitching:** Otomatis mendeteksi dan menyambungkan kembali *speech bubble* yang terpotong di batas antara 2 gambar webtoon vertikal berurutan (`POST /api/translate-seam`), lalu menambal hasil terjemahan utuhnya secara *pixel-aligned* ke kedua panel.
   - **Download Image:** Mengunduh hasil gambar terjemahan (`.png`) langsung dari floating bar.
   - **View Mode Toggle:** Berpindah cepat antara **Translated**, **Original**, **Debug Overlay** (bbox + confidence + reading order), dan **Clean Inpainted**.
   - **Status & Quick Settings Badge:** Menampilkan jumlah *bubble* dan waktu inferensi, sekaligus tombol buka **Full Settings Drawer** langsung di halaman.

2. **Full Settings Popup (`popup/popup.html`):**
   - **Enable Translator on this page** (per-site & global toggle).
   - **Opsi disesuaikan dengan GitHub (`app/backend/config.py`):**
     - **Model Detector:** `YOLOv8s exp5 (All-Domain + Dark)`, `YOLOv8n exp1 (Fast CPU)`, `YOLOv8s exp4 (Baseline)`, `YOLOv8n exp2 (Color-Aug)`.
     - **Translator Engine:** `Online Batch (Google/MyMemory)` atau `Local MarianMT (Offline)`.
     - **Source Language:** `auto` (Auto Detect — default, memilih otomatis antara Korea / Jepang / Mandarin / Inggris), `ja` (Manga RTL), `ko` (Manhwa LTR), `zh` (Manhua LTR), `en` (Comic LTR).
     - **Target Language:** `id` (Indonesia), `en` (Inggris).
     - **More Options:** `Auto Translate`, `Edge Banner Filter` (filter watermark 4% tepi atas/bawah), `Debug Overlay`, `Floating Toolbar`.
     - **Advanced Options:** `Confidence Threshold` (`0.15 – 0.85`, default `0.30`), `Output View Mode`, `Min Panel Size (px)`.
   - **Tabs:** `TRANSLATE`, `HISTORY` (riwayat OCR → terjemahan & telemetri), dan `SETTINGS` (URL backend, cek koneksi, rescan `app/models/`).

## Cara Menjalankan

### 1. Jalankan Backend Deep Learning (FastAPI)
Dari folder `app/`:
```powershell
cd app
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

### 2. Pasang Extension di Chrome / Edge
1. Buka `chrome://extensions/` (atau `edge://extensions/`).
2. Aktifkan **Developer mode** di pojok kanan atas.
3. Klik **Load unpacked**, lalu pilih folder:
   `app/extension`
4. Pin ikon **Comic DL Translator** di toolbar browser.

### 3. Uji Coba Cepat
- Buka situs komik/webtoon mana saja, **atau** buka halaman demo bawaan di `http://127.0.0.1:8000/demo-reader`.
- Arahkan kursor ke gambar komik untuk memunculkan **Floating Toolbar**, atau klik ikon extension di toolbar Chrome untuk membuka **Full Settings**.
