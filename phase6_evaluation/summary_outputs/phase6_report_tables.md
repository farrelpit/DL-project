# Phase 6 Real-World Evaluation Summary (Auto-Generated from Real Data)

## 1. End-to-End Computational & OOD Benchmark

| Model ID | Device | Pages | Avg Bubbles (Tr/Sk) | Detect (ms) | OCR (ms) | MT (ms) | Inpaint (ms) | Render (ms) | Mean Total (ms) | Median Total (ms) | Peak RAM (MB) | Mean Det Conf | Mean OCR Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | cpu | 13 | 4.31 (53/3) | 267.6 | 3202.2 | 3538.0 | 352.3 | 75.5 | **7466.1** | 7435.8 | 1343.6 | 0.8910 | 0.6492 |
| `manwga_exp1_yolov8n` | cpu | 13 | 3.85 (48/2) | 132.1 | 2883.2 | 2604.1 | 301.7 | 72.6 | **6023.7** | 6666.1 | 1415.9 | 0.8794 | 0.6334 |
| `manwga_exp4_yolov8s` | cpu | 13 | 4.00 (49/3) | 296.5 | 3029.1 | 2750.5 | 304.8 | 70.4 | **6481.8** | 6567.8 | 1692.9 | 0.8911 | 0.6202 |

### Proporsi Waktu Komputasi per Tahap (Bottleneck Analysis)

| Model ID | Detection (%) | OCR (%) | Translation (%) | Inpainting (%) | Rendering (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | 3.6% | 43.1% | 47.6% | 4.7% | 1.0% |
| `manwga_exp1_yolov8n` | 2.2% | 48.1% | 43.4% | 5.0% | 1.2% |
| `manwga_exp4_yolov8s` | 4.6% | 47.0% | 42.6% | 4.7% | 1.1% |

### Detail Per Halaman OOD (`manwga_exp5_dark_yolov8s`)

| Halaman | Resolusi | Bahasa | Bubbles (Det/Tr/Sk) | Det Conf | OCR Conf | Det (ms) | OCR (ms) | MT (ms) | Inp+Ren (ms) | Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manga-1.png` | 1011×1425 | ja→id | 4/4/0 | 0.9095 | - | 207.84 | 2918.96 | 7950.01 | 431.4 | **11540.15** |
| `manga-2.png` | 399×501 | ja→id | 1/1/0 | 0.9458 | - | 231.56 | 421.63 | 2826.23 | 34.3 | **3519.91** |
| `manga-3.png` | 1116×603 | ja→id | 6/6/0 | 0.8152 | - | 358.86 | 3491.64 | 2452.93 | 509.3 | **6836.47** |
| `manga-4.png` | 1008×1429 | ja→id | 8/8/0 | 0.8905 | - | 171.47 | 4211.61 | 5106.85 | 237.0 | **9763.15** |
| `manga-8.png` | 800×800 | ja→id | 1/1/0 | 0.9061 | - | 260.26 | 496.53 | 3088.86 | 163.5 | **4023.82** |
| `manga_en-5.png` | 736×1036 | en→id | 11/10/1 | 0.9159 | 0.6682 | 164.06 | 5038.95 | 2838.6 | 417.0 | **8500.35** |
| `manga_en-6.png` | 1137×1600 | en→id | 8/7/1 | 0.8887 | 0.5902 | 195.1 | 7114.1 | 2499.79 | 769.9 | **10634.22** |
| `manga_en-7.png` | 1137×1600 | en→id | 6/6/0 | 0.859 | 0.7829 | 197.96 | 6779.81 | 3416.62 | 629.1 | **11074.57** |
| `manhwa-1.png` | 690×1600 | ko→id | 1/1/0 | 0.8095 | 0.6092 | 364.3 | 1257.35 | 3290.91 | 423.5 | **5359.25** |
| `manhwa-2.png` | 690×1600 | ko→id | 1/1/0 | 0.9255 | 0.5036 | 325.98 | 1064.14 | 1967.05 | 309.1 | **3689.05** |
| `manhwa-3.png` | 690×1600 | ko→id | 3/3/0 | 0.9141 | 0.7089 | 318.14 | 3042.84 | 3430.51 | 789.7 | **7612.08** |
| `manhwa-4.png` | 690×1600 | ko→id | 3/3/0 | 0.8985 | 0.6242 | 328.83 | 2671.87 | 3664.67 | 375.3 | **7070.31** |
| `manhwa-5.png` | 690×1600 | ko→id | 3/2/1 | 0.9041 | 0.7066 | 354.32 | 3119.51 | 3460.7 | 472.3 | **7435.82** |

## 1B. Evaluasi Backend Auto-Detect Language (Zero Hint)

- **Model:** `manwga_exp5_dark_yolov8s` | **Akurasi Deteksi Bahasa:** **13/13 halaman (100.0%)**
- **Rata-rata Detect:** `291.0 ms` | **Rata-rata OCR (termasuk script probing):** `5161.8 ms` | **Mean Total:** `13618.2 ms` (Median: `9394.3 ms`)

| Halaman | Expected | Detected | Cocok? | Bubbles | OCR (ms) | Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `manga-1.png` | `ja` | `ja` | **PASS** | 4 | 6040.69 | 9171.93 |
| `manga-2.png` | `ja` | `ja` | **PASS** | 1 | 1104.87 | 3328.94 |
| `manga-3.png` | `ja` | `ja` | **PASS** | 6 | 8800.83 | 21128.49 |
| `manga-4.png` | `ja` | `ja` | **PASS** | 8 | 6742.64 | 24371.79 |
| `manga-8.png` | `ja` | `ja` | **PASS** | 1 | 2361.11 | 6323.34 |
| `manga_en-5.png` | `en` | `en` | **PASS** | 11 | 6266.27 | 8533.81 |
| `manga_en-6.png` | `en` | `en` | **PASS** | 8 | 9279.04 | 20175.51 |
| `manga_en-7.png` | `en` | `en` | **PASS** | 6 | 8955.65 | 18694.6 |
| `manhwa-1.png` | `ko` | `ko` | **PASS** | 1 | 2465.9 | 17843.92 |
| `manhwa-2.png` | `ko` | `ko` | **PASS** | 1 | 2584.81 | 26550.25 |
| `manhwa-3.png` | `ko` | `ko` | **PASS** | 3 | 3128.95 | 6124.22 |
| `manhwa-4.png` | `ko` | `ko` | **PASS** | 3 | 2652.55 | 5394.99 |
| `manhwa-5.png` | `ko` | `ko` | **PASS** | 3 | 6720.12 | 9394.33 |

## 2. Audit Robustness OOD (Manual Visual Verification)

- **Total Halaman Diaudit:** 13 | **Total GT Bubbles:** 56 | **TP:** 53 | **FN:** 3 | **FP:** 3
- **Micro OOD Detection Precision:** `0.9464` | **Recall:** `0.9464` | **F1-Score:** `0.9464`
- **Mean OCR Quality (1–5):** `3.92 ± 0.86` (Median: 4.0, Min–Max: 2–5)
- **Mean Inpainting Quality (1–5):** `4.85 ± 0.38` (Median: 5.0, Min–Max: 4–5)
- **Mean Rendering Quality (1–5):** `4.77 ± 0.44` (Median: 5.0, Min–Max: 4–5)
- **Mean Translation Quality (1–5):** `3.77 ± 0.73` (Median: 4.0, Min–Max: 2–5)

| File | Domain | Tantangan | GT | TP | FN | FP | OCR | Inpaint | Render | Trans | Catatan Failure Mode |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `manga-1.png` | Manga B&W | Aksi + 3 kotak narasi + kotak judul jurus vertikal + SFX | 4 | 4 | 0 | 0 | 4 | 4 | 4 | 4 | 4/4 terdeteksi (exp4/exp1 hanya 3/4); sisa tipis kaligrafi pada judul jurus vertikal & terjemahan nama tokoh literal |
| `manga-2.png` | Manga B&W | Low-res scan (399x501) + teks vertikal bergaya tanpa border + footer gelap | 2 | 1 | 1 | 0 | 5 | 5 | 5 | 5 | Bubble utama sempurna; teks vertikal bergaya tanpa border di kiri bawah terlewat (FN=1); footer gelap aman diabaikan |
| `manga-3.png` | Manga B&W | Landscape crop + bubble terpotong tepi + furigana + balon SFX kecil | 5 | 5 | 0 | 1 | 4 | 4 | 4 | 4 | 5 dialog utama bersih & akurat; 1 bubble terbuka terbelah 2 box & balon SFX kecil (#5) inpaint 0px -> double text |
| `manga-4.png` | Manga B&W | Panel hitam penuh + 2 kotak tanggal hitam + 6 bubble putih | 8 | 8 | 0 | 0 | 5 | 5 | 5 | 4 | 8/8 sempurna termasuk 2 kotak tanggal latar hitam dirender teks putih bersih (exp4/exp1 hanya 6/8) |
| `manga-8.png` | Manga B&W | Ilustrasi detail tinggi + 1 bubble vertikal panjang ber-furigana | 1 | 1 | 0 | 0 | 5 | 5 | 5 | 4 | Deteksi, inpainting furigana, dan rendering 100% bersih |
| `manga_en-5.png` | Manga B&W (EN) | Dialog sangat padat (11 bubble ALL CAPS) + bubble elipsis | 11 | 11 | 0 | 0 | 3 | 5 | 4 | 3 | 11/11 deteksi sempurna + bubble '...' aman di-skip; EasyOCR alami noise karakter & urutan baris pada font ALL CAPS tipis |
| `manga_en-6.png` | Manga B&W (EN) | Dialog padat + bubble bertumpuk + teks dialog bergaya tanpa border | 9 | 8 | 1 | 0 | 3 | 5 | 5 | 4 | 8/9 bubble terdeteksi (+ '...' di-skip aman); teks bergaya 'I SAID TOO MUCH' tanpa border di atas wajah terlewat (FN=1); typo minor EasyOCR |
| `manga_en-7.png` | Manga B&W (EN) | SFX Jepang raksasa di belakang 5 bubble dialog panjang ALL CAPS | 5 | 5 | 0 | 1 | 4 | 5 | 5 | 4 | 5/5 dialog panjang bersih & rapi; 1 FP (#3 conf=0.61) pada sebagian SFX besar menghasilkan teks '8a33' |
| `manhwa-1.png` | Manhwa Webtoon (KR) | Dark smoky borderless bubble + kotak narasi hitam + strip panjang (H/W=2.32) | 2 | 1 | 1 | 0 | 2 | 5 | 5 | 2 | exp5 mendeteksi & membersihkan dark smoky bubble (conf=0.81 vs exp4/exp1 0 deteksi); kotak hitam kecil '...없다.' terlewat (FN=1) & font glowing kabur menurunkan OCR |
| `manhwa-2.png` | Manhwa Webtoon (KR) | Glowing blue RPG system window + teks narasi melayang + strip panjang | 1 | 1 | 0 | 0 | 4 | 5 | 5 | 4 | RPG system window biru terdeteksi (conf=0.93) & surgical inpaint jaga bingkai neon utuh; teks narasi melayang di luar bubble tidak dideteksi sesuai desain |
| `manhwa-3.png` | Manhwa Webtoon (KR) | Bubble terhubung + SFX biru besar + glowing blue RPG system window + strip panjang | 3 | 3 | 0 | 0 | 4 | 5 | 5 | 4 | 3/3 sempurna termasuk RPG system window biru (bingkai utuh) & SFX biru besar aman diabaikan; typo kecil OCR 'I5세' -> '5 tahun' |
| `manhwa-4.png` | Manhwa Webtoon (KR) | Webtoon strip panjang standar 3 bubble | 3 | 3 | 0 | 0 | 4 | 5 | 5 | 3 | 3/3 deteksi & inpainting/render sangat bersih; typo OCR Hangul pada #2/#3 sedikit menggeser arti terjemahan |
| `manhwa-5.png` | Manhwa Webtoon (KR) | Bubble bertumpuk + angka jam '3:00' latar gelap + strip panjang | 2 | 2 | 0 | 1 | 4 | 5 | 5 | 4 | 2/2 dialog utama bersih; 1 FP pada kotak jam '3:00' (#3) otomatis di-skip aman oleh fail-safe OCR (tidak merusak gambar) |
