# Phase 6 Execution Guide — Real-World Suitability Evaluation & User Testing

Panduan operasional lengkap untuk menuntaskan **Fase 6** sesuai **Section 15 (Real-World Suitability)**, **Section 17 (User Testing)**, **Section 18 Bab 8**, dan **Section 21 (Experimental Integrity)** pada `Form Submit Final Project COMP6826001.docx`.

---

## Peta Instrumen Fase 6

| File / Folder | Peran |
| :--- | :--- |
| `app/assets/ood_test/` | Folder tempat Anda menaruh **5–10 halaman komik OOD nyata** (ikuti aturan penamaan di `app/assets/ood_test/README.md`). |
| `app/scripts/benchmark_phase6.py` | Menjalankan benchmark **End-to-End penuh** (`detect + ocr + translate + inpaint + render + memory`) secara adil (sudah dengan *OCR warmup* & pembersihan *MT cache* antar model). |
| `phase6_evaluation/ood_audit_template.csv` | Lembar audit manual per halaman OOD (jumlah bubble asli, FN, FP, skor kualitas OCR/inpainting/rendering/terjemahan, & catatan kegagalan). |
| `phase6_evaluation/USER_TESTING_PROTOCOL_AND_QUESTIONNAIRE.md` | Skenario demo/uji responden + draf kuesioner **Google Forms** siap salin (Likert 1–5 + pertanyaan kualitatif) untuk **5–10 responden nyata**. |
| `phase6_evaluation/user_testing_responses_template.csv` | Template tabel data respons User Testing yang kolomnya sinkron langsung dengan skrip agregator statistik. |
| `app/scripts/analyze_phase6.py` | Mengolah seluruh CSV hasil nyata menjadi ringkasan statistik Markdown + grafik PNG siap pakai untuk **Laporan Bab 8**. |

---

## Alur Kerja Bertahap (4 Langkah)

### Langkah 1 — Kumpulkan 5–10 Halaman Komik OOD Nyata
1. Simpan gambar ke `app/assets/ood_test/` dengan penamaan sesuai `app/assets/ood_test/README.md` (contoh: `01_manga_jp_clean.png`, `04_manhwa_kr_dark_smoky.png`, `05_webtoon_kr_tall_strip.png`, `06_comic_en_western_caps.png`, `07_comic_en_sfx_overlap.png`, dst.).
2. Pastikan gambar **bukan** berasal dari dataset training/val/test maupun 3 gambar sintetis di `app/assets/samples/`.

### Langkah 2 — Jalankan Full End-to-End Computational & OOD Benchmark
Jalankan dari root repositori (pastikan ada koneksi internet untuk Google Translate; atau gunakan `--translator marian_local` bila menguji mode offline penuh):

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\benchmark_phase6.py `
  --input-dir .\app\assets\ood_test `
  --output-dir .\app\scripts\outputs\phase6_ood `
  --models manwga_exp5_dark_yolov8s manwga_exp1_yolov8n manwga_exp4_yolov8s `
  --save-outputs
```

**Output yang dihasilkan otomatis di `app/scripts/outputs/phase6_ood/`:**
- `phase6_e2e_benchmark.csv` — metrik detail per halaman × model (`detect_ms`, `ocr_ms`, `translate_ms`, `inpaint_ms`, `render_ms`, `total_ms`, `memory_mb`, `avg_detect_conf`, `avg_ocr_conf`, jumlah bubble terdeteksi/diterjemahkan/di-skip).
- `phase6_summary.csv` — ringkasan agregat rata-rata, median, dan puncak RAM per model.
- `phase6_bubbles_detail.json` — teks OCR & terjemahan tiap bubble untuk memudahkan audit error.
- `visuals/<model_id>/` — gambar `*_debug.png`, `*_inpainted.png`, dan `*_translated.png` untuk inspeksi visual & lampiran Bab 8.

*(Opsional — Evaluasi Auto-Detect Language Nyata):*  
Untuk membuktikan akurasi fitur deteksi bahasa otomatis backend pada halaman OOD (tanpa bantuan prefix nama file), jalankan putaran khusus model default:

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\benchmark_phase6.py `
  --input-dir .\app\assets\ood_test `
  --output-dir .\app\scripts\outputs\phase6_ood_autolang `
  --models manwga_exp5_dark_yolov8s `
  --source-lang detect
```

### Langkah 3 — Audit Visual OOD & Pelaksanaan User Testing (5–10 Responden Nyata)
1. **Audit Visual OOD:**
   - Salin `phase6_evaluation/ood_audit_template.csv` menjadi `phase6_evaluation/ood_audit_results.csv`.
   - Buka gambar hasil di `app/scripts/outputs/phase6_ood/visuals/manwga_exp5_dark_yolov8s/` (dan bandingkan dengan `manwga_exp4_yolov8s` pada halaman *dark/smoky bubble*).
   - Isi jumlah bubble aktual, *Missed Bubbles (FN)*, *False Positives (FP)*, skor kualitas visual 1–5, dan pola kegagalan spesifik per halaman.
2. **User Testing (5–10 Responden):**
   - Salin kuesioner dari `phase6_evaluation/USER_TESTING_PROTOCOL_AND_QUESTIONNAIRE.md` ke **Google Forms** (atau isi lembar evaluasi langsung saat demo tatap muka / share screen).
   - Ajak **5–10 responden nyata** (teman/mahasiswa/pembaca komik digital) mencoba aplikasi selama 5–10 menit:
     - **Opsi A (Lokal / Demo Langsung):** Jalankan `uvicorn` di laptop Anda lalu biarkan responden mencoba Web App (`http://127.0.0.1:8000`) dan Browser Extension (`/demo-reader` atau situs komik).
     - **Opsi B (Remote via Hugging Face Spaces):** Deploy folder `app/` menggunakan `app/Dockerfile` agar responden dapat menguji Web App langsung dari browser masing-masing.
   - Setelah terkumpul 5–10 respons nyata, simpan ke `phase6_evaluation/user_testing_responses.csv` mengikuti header pada `phase6_evaluation/user_testing_responses_template.csv`.

### Langkah 4 — Generate Ringkasan Statistik & Grafik Bab 8
Setelah file CSV nyata tersedia, jalankan skrip analisis:

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\analyze_phase6.py `
  --benchmark-dir .\app\scripts\outputs\phase6_ood `
  --ood-audit .\phase6_evaluation\ood_audit_results.csv `
  --user-testing .\phase6_evaluation\user_testing_responses.csv `
  --output-dir .\phase6_evaluation\summary_outputs
```

*(Setiap argumen input bersifat opsional/independen — misalnya Anda bisa menjalankan `analyze_phase6.py` hanya dengan `--benchmark-dir` dulu begitu benchmark OOD selesai, lalu menjalankan ulang lagi setelah data User Testing masuk.)*

---

## Checklist Penyelesaian Fase 6 (Sebelum Masuk Fase 7 Laporan)

- [ ] 5–10 halaman OOD nyata terkumpul di `app/assets/ood_test/`
- [ ] `benchmark_phase6.py` selesai dijalankan penuh (*non `--detect-only`*) untuk `manwga_exp5_dark_yolov8s` vs `manwga_exp1_yolov8n` (dan `manwga_exp4_yolov8s` sebagai bukti *before/after dark bubble*)
- [ ] `phase6_evaluation/ood_audit_results.csv` terisi berdasarkan inspeksi visual hasil nyata
- [ ] Minimal 5 responden nyata (target 5–10) menyelesaikan uji aplikasi & mengisi kuesioner di `phase6_evaluation/user_testing_responses.csv`
- [ ] Dipilih 2–3 contoh visual **sukses** dan 2–3 contoh visual **kegagalan nyata (*failure cases*)** untuk dibahas kritis di Bab 8
- [ ] `analyze_phase6.py` dijalankan untuk menghasilkan tabel Markdown & grafik PNG untuk Laporan Bab 8
