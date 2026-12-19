# Out-of-Distribution (OOD) Test Dataset — Phase 6 Real-World Evaluation

Taruh **5–10 halaman komik nyata** (di luar dataset training/validation/test) di folder ini (`app/assets/ood_test/`).  
Format gambar yang didukung: `.png`, `.jpg`, `.jpeg`, `.webp`.

---

## 1. Aturan Penamaan File (Penting untuk `benchmark_phase6.py`)

Skrip `app/scripts/benchmark_phase6.py` secara otomatis mendeteksi bahasa sumber dari kata kunci pada nama file saat dijalankan dengan `--source-lang auto`:

| Kata Kunci di Nama File | Bahasa Terdeteksi | Contoh Nama File |
| :--- | :---: | :--- |
| `manga`, `_jp`, `-jp`, `japanese` | `ja` (Jepang) | `01_manga_jp_clean.png` |
| `manhwa`, `webtoon`, `_kr`, `-kr`, `korean` | `ko` (Korea) | `03_manhwa_kr_dark_smoky.png` |
| `manhua`, `_zh`, `-zh`, `_cn`, `chinese` | `zh` (Mandarin) | `08_manhua_zh_color.png` |
| `comic`, `_en`, `-en`, `western`, `english` | `en` (Inggris) | `06_comic_en_western.png` |

> **Tips:** Gunakan awalan nomor `01_` s.d. `10_` agar urutan tampilan di CSV, tabel audit, dan grafik Bab 8 selalu rapi dan konsisten.

---

## 2. Rekomendasi Komposisi 8–10 Halaman OOD (Lintas Gaya & Tantangan Nyata)

Untuk memenuhi syarat **Real-World Suitability & Robustness** (Section 15 Form COMP6826001), usahakan gambar yang dikumpulkan mencakup kondisi bervariasi berikut (minimal 5 halaman, idealnya 8–10 halaman):

| No | Nama File Disarankan | Domain & Bahasa | Skenario / Tantangan Dunia Nyata yang Diuji |
| :---: | :--- | :--- | :--- |
| 1 | `01_manga_jp_clean.png` | Manga B&W (JP) | Baseline dunia nyata: halaman Manga hitam-putih bersih, teks vertikal Jepang, bubble kontras tinggi. |
| 2 | `02_manga_jp_scan_noisy.png` | Manga B&W (JP) | **Degradasi kualitas / screentone:** scan buram/kompresi JPEG, latar screentone padat, atau teks kecil. |
| 3 | `03_manhwa_kr_normal.png` | Manhwa / Webtoon (KR) | Webtoon berwarna standar dengan bubble putih/berwarna rapi & teks Hangul horizontal. |
| 4 | `04_manhwa_kr_dark_smoky.png` | Manhwa / Webtoon (KR) | **Uji utama `exp5` vs `exp4`/`exp1`:** *dark / black / smoky / borderless bubble* dengan teks putih di atas latar gelap. |
| 5 | `05_webtoon_kr_tall_strip.png` | Webtoon Strip Panjang (KR) | **Rasio aspek ekstrem (`H/W > 2.2`):** strip vertikal panjang untuk menguji *tiled detection* + *cross-tile seam merge*. |
| 6 | `06_comic_en_western_caps.png` | Komik Barat (EN) | Komik Barat penuh warna dengan teks `ALL CAPS`, kotak narasi berwarna/kuning, dan font komik bergaya. |
| 7 | `07_comic_en_sfx_overlap.png` | Komik Barat / Aksi (EN) | **Stres FP & Overlap:** halaman aksi padat dengan *Sound Effects (SFX)* besar, *spiky/scream bubble*, dan bubble saling bertumpuk. |
| 8 | `08_manhwa_kr_system_window.png` *(opsional)* | Manhwa / Webtoon (KR) | **OOD ekstrem:** *RPG system status window* / kotak teks bercahaya berwarna (biru/merah) atau teks di luar bubble (*narasi mengambang*). |
| 9 | `09_manhua_zh_stylized.png` *(opsional)* | Manhua (ZH) | **Lintas skrip CJK:** Manhua Mandarin berwarna untuk menguji generalisasi OCR Mandarin (`zh`) + gaya artistik berbeda. |
| 10 | `10_manga_jp_dense_dialogue.png` *(opsional)* | Manga B&W (JP) | **Kepadatan tinggi:** halaman dengan banyak bubble kecil (`> 8–10` bubble) untuk menguji beban latensi OCR & batas keterbacaan *smart text rendering*. |

> **Catatan Integritas (Section 21):**
> - Pastikan gambar **bukan** berasal dari folder dataset training/val/test (`PSImera`, `ManwgaSpeechBubble`, `Roboflow`), dan bukan 3 sampel sintetis di `app/assets/samples/`.
> - Boleh mengambil screenshot halaman raw dari situs baca legal/publik (misalnya Webtoon, MangaPlus, Komik Barat domain publik / sampel pratinjau) dan catat deskripsi singkat sumber/kondisinya di `phase6_evaluation/ood_audit_template.csv`.

---

## 3. Setelah Gambar Dimasukkan ke Folder Ini

Jalankan perintah benchmark End-to-End penuh dari root repositori:

```powershell
.\app\.venv\Scripts\python.exe .\app\scripts\benchmark_phase6.py `
  --input-dir .\app\assets\ood_test `
  --output-dir .\app\scripts\outputs\phase6_ood `
  --models manwga_exp5_dark_yolov8s manwga_exp1_yolov8n manwga_exp4_yolov8s `
  --save-outputs
```

*(Opsional: jika ingin sekaligus menguji akurasi fitur **Auto-Detect Language** backend secara nyata tanpa membaca prefix nama file, jalankan juga putaran tambahan dengan `--source-lang detect --output-dir .\app\scripts\outputs\phase6_ood_autolang`.)*
