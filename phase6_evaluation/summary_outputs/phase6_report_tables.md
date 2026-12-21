# Phase 6 Real-World Evaluation Summary (Auto-Generated from Real Data)

## 1. End-to-End Computational & OOD Benchmark

| Model ID | Device | Pages | Avg Bubbles (Tr/Sk) | Detect (ms) | OCR (ms) | MT (ms) | Inpaint (ms) | Render (ms) | Mean Total (ms) | Median Total (ms) | Peak RAM (MB) | Mean Det Conf | Mean OCR Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | cpu | 13 | 4.38 (53/4) | 342.7 | 1602.5 | 2568.1 | 380.8 | 77.6 | **5003.1** | 4038.6 | 1196.9 | 0.8983 | 0.9495 |
| `manwga_exp1_yolov8n` | cpu | 13 | 3.85 (46/4) | 136.0 | 1397.3 | 1644.8 | 342.8 | 73.9 | **3625.5** | 3535.2 | 1249.3 | 0.8794 | 0.9613 |
| `manwga_exp4_yolov8s` | cpu | 13 | 4.00 (49/3) | 247.0 | 1418.3 | 1681.4 | 363.4 | 74.5 | **3817.8** | 3973.0 | 1368.7 | 0.8911 | 0.9459 |

### Proporsi Waktu Komputasi per Tahap (Bottleneck Analysis)

| Model ID | Detection (%) | OCR (%) | Translation (%) | Inpainting (%) | Rendering (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | 6.9% | 32.2% | 51.7% | 7.7% | 1.6% |
| `manwga_exp1_yolov8n` | 3.8% | 38.9% | 45.8% | 9.5% | 2.1% |
| `manwga_exp4_yolov8s` | 6.5% | 37.5% | 44.4% | 9.6% | 2.0% |

### Detail Per Halaman OOD (`manwga_exp5_dark_yolov8s`)

| Halaman | Resolusi | Bahasa | Bubbles (Det/Tr/Sk) | Det Conf | OCR Conf | Det (ms) | OCR (ms) | MT (ms) | Inp+Ren (ms) | Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manga-1.png` | 1011×1425 | ja→id | 4/4/0 | 0.9095 | - | 172.72 | 2660.65 | 9359.67 | 407.6 | **12631.9** |
| `manga-2.png` | 399×501 | ja→id | 1/1/0 | 0.9458 | - | 237.53 | 397.21 | 1932.31 | 20.9 | **2593.4** |
| `manga-3.png` | 1116×603 | ja→id | 6/6/0 | 0.8603 | - | 573.59 | 3113.62 | 1957.96 | 484.8 | **6153.57** |
| `manga-4.png` | 1008×1429 | ja→id | 8/8/0 | 0.8905 | - | 162.66 | 3683.23 | 2443.13 | 199.7 | **6524.51** |
| `manga-8.png` | 800×800 | ja→id | 1/1/0 | 0.9061 | - | 352.02 | 558.95 | 2213.39 | 158.0 | **3296.92** |
| `manga_en-5.png` | 736×1036 | en→id | 11/10/1 | 0.9159 | 0.9927 | 204.91 | 2471.64 | 1967.24 | 436.2 | **5120.61** |
| `manga_en-6.png` | 1137×1600 | en→id | 8/7/1 | 0.8887 | 0.988 | 181.74 | 2545.35 | 1902.59 | 947.1 | **5632.64** |
| `manga_en-7.png` | 1137×1600 | en→id | 6/5/1 | 0.859 | 0.8908 | 203.87 | 2453.27 | 1833.5 | 861.6 | **5402.13** |
| `manhwa-1.png` | 690×1600 | ko→id | 2/2/0 | 0.8089 | 0.9399 | 507.12 | 402.69 | 2633.01 | 468.3 | **4038.59** |
| `manhwa-2.png` | 690×1600 | ko→id | 1/1/0 | 0.9428 | 0.9287 | 488.51 | 315.79 | 1644.21 | 308.7 | **2780.85** |
| `manhwa-3.png` | 690×1600 | ko→id | 3/3/0 | 0.9307 | 0.909 | 454.29 | 685.31 | 1816.9 | 826.3 | **3823.22** |
| `manhwa-4.png` | 690×1600 | ko→id | 3/3/0 | 0.9082 | 0.9477 | 428.12 | 540.68 | 1896.95 | 368.7 | **3265.03** |
| `manhwa-5.png` | 690×1600 | ko→id | 3/2/1 | 0.9114 | 0.9995 | 487.63 | 1004.65 | 1784.88 | 471.2 | **3776.92** |

## 1B. Evaluasi Backend Auto-Detect Language (Zero Hint)

- **Model:** `manwga_exp5_dark_yolov8s` | **Akurasi Deteksi Bahasa:** **13/13 halaman (100.0%)**
- **Rata-rata Detect:** `367.0 ms` | **Rata-rata OCR (termasuk script probing):** `2833.0 ms` | **Mean Total:** `7456.0 ms` (Median: `5717.8 ms`)

| Halaman | Expected | Detected | Cocok? | Bubbles | OCR (ms) | Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `manga-1.png` | `ja` | `ja` | **PASS** | 4 | 9372.43 | 16162.51 |
| `manga-2.png` | `ja` | `ja` | **PASS** | 1 | 883.12 | 2766.3 |
| `manga-3.png` | `ja` | `ja` | **PASS** | 6 | 6841.47 | 16907.45 |
| `manga-4.png` | `ja` | `ja` | **PASS** | 8 | 6923.02 | 9338.79 |
| `manga-8.png` | `ja` | `ja` | **PASS** | 1 | 1218.04 | 4182.84 |
| `manga_en-5.png` | `en` | `en` | **PASS** | 11 | 2709.99 | 9247.61 |
| `manga_en-6.png` | `en` | `en` | **PASS** | 8 | 2813.71 | 5717.83 |
| `manga_en-7.png` | `en` | `en` | **PASS** | 6 | 2851.05 | 5611.43 |
| `manhwa-1.png` | `ko` | `ko` | **PASS** | 1 | 284.46 | 3490.97 |
| `manhwa-2.png` | `ko` | `ko` | **PASS** | 1 | 424.7 | 3553.32 |
| `manhwa-3.png` | `ko` | `ko` | **PASS** | 3 | 948.04 | 9130.25 |
| `manhwa-4.png` | `ko` | `ko` | **PASS** | 3 | 542.29 | 3014.82 |
| `manhwa-5.png` | `ko` | `ko` | **PASS** | 3 | 1016.23 | 7803.34 |

## 2. Audit Robustness OOD (Manual Visual Verification)

- **Total Halaman Diaudit:** 13 | **Total GT Bubbles:** 56 | **TP:** 54 | **FN:** 2 | **FP:** 3
- **Micro OOD Detection Precision:** `0.9474` | **Recall:** `0.9643` | **F1-Score:** `0.9558`
- **Mean OCR Quality (1–5):** `4.85 ± 0.38` (Median: 5.0, Min–Max: 4–5)
- **Mean Inpainting Quality (1–5):** `4.92 ± 0.28` (Median: 5.0, Min–Max: 4–5)
- **Mean Rendering Quality (1–5):** `4.92 ± 0.28` (Median: 5.0, Min–Max: 4–5)
- **Mean Translation Quality (1–5):** `4.62 ± 0.51` (Median: 5.0, Min–Max: 4–5)

| File | Domain | Tantangan | GT | TP | FN | FP | OCR | Inpaint | Render | Trans | Catatan Failure Mode |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `manga-1.png` | Manga B&W | Aksi + 3 kotak narasi + kotak judul jurus vertikal + SFX | 4 | 4 | 0 | 0 | 4 | 5 | 5 | 4 | 4/4 terdeteksi (exp4/exp1 hanya 3/4); inpainting kaligrafi tanpa border & sanitasi tanda baca bersih; terjemahan nama tokoh & jurus masih literal |
| `manga-2.png` | Manga B&W | Low-res scan (399x501) + teks vertikal bergaya tanpa border + footer gelap | 2 | 1 | 1 | 0 | 5 | 5 | 5 | 5 | Bubble utama sempurna; teks vertikal bergaya tanpa border di kiri bawah terlewat (FN=1); footer gelap aman diabaikan |
| `manga-3.png` | Manga B&W | Landscape crop + bubble terpotong tepi + furigana + balon SFX kecil | 5 | 5 | 0 | 1 | 4 | 4 | 4 | 4 | 5 dialog utama bersih & akurat; 1 bubble terbuka terbelah 2 box & balon SFX kecil (#5) inpaint 0px -> double text |
| `manga-4.png` | Manga B&W | Panel hitam penuh + 2 kotak tanggal hitam + 6 bubble putih | 8 | 8 | 0 | 0 | 5 | 5 | 5 | 4 | 8/8 sempurna termasuk 2 kotak tanggal latar hitam dirender teks putih bersih (exp4/exp1 hanya 6/8) |
| `manga-8.png` | Manga B&W | Ilustrasi detail tinggi + 1 bubble vertikal panjang ber-furigana | 1 | 1 | 0 | 0 | 5 | 5 | 5 | 4 | Deteksi, inpainting furigana, dan rendering 100% bersih |
| `manga_en-5.png` | Manga B&W (EN) | Dialog sangat padat (11 bubble ALL CAPS) + bubble elipsis | 11 | 11 | 0 | 0 | 5 | 5 | 5 | 5 | 11/11 deteksi sempurna + bubble '...' aman di-skip; seluruh 10 dialog ALL CAPS bersih & akurat dengan RapidOCR PP-OCRv5 |
| `manga_en-6.png` | Manga B&W (EN) | Dialog padat + bubble bertumpuk + teks dialog bergaya tanpa border | 9 | 8 | 1 | 0 | 5 | 5 | 5 | 5 | 8/9 bubble terdeteksi (+ '...' di-skip aman); teks bergaya 'I SAID TOO MUCH' tanpa border di atas wajah terlewat (FN=1); seluruh dialog terdeteksi akurat & inpainting bersih |
| `manga_en-7.png` | Manga B&W (EN) | SFX Jepang raksasa di belakang 5 bubble dialog panjang ALL CAPS | 5 | 5 | 0 | 1 | 5 | 5 | 5 | 5 | 5/5 dialog panjang bersih & akurat; 1 FP (#3 conf=0.61) pada sebagian SFX besar otomatis di-skip aman oleh low-confidence OCR guard (tanpa merusak SFX) |
| `manhwa-1.png` | Manhwa Webtoon (KR) | Dark smoky borderless bubble + kotak narasi hitam + strip panjang (H/W=2.32) | 2 | 2 | 0 | 0 | 5 | 5 | 5 | 5 | exp5 + SAHI mendeteksi & membersihkan 2/2 kontainer gelap (#1 kotak narasi hitam conf=0.81 & #2 dark smoky bubble conf=0.81 vs exp4/exp1 0/2) dengan OCR & terjemahan akurat 100% |
| `manhwa-2.png` | Manhwa Webtoon (KR) | Glowing blue RPG system window + teks narasi melayang + strip panjang | 1 | 1 | 0 | 0 | 5 | 5 | 5 | 5 | RPG system window biru terdeteksi (conf=0.93) dengan OCR & terjemahan akurat 100% serta surgical inpaint jaga bingkai neon & ikon jendela utuh; teks narasi melayang di luar bubble tidak dideteksi sesuai desain |
| `manhwa-3.png` | Manhwa Webtoon (KR) | Bubble terhubung + SFX biru besar + glowing blue RPG system window + strip panjang | 3 | 3 | 0 | 0 | 5 | 5 | 5 | 4 | 3/3 sempurna termasuk RPG system window biru (bingkai utuh) & SFX biru besar aman diabaikan; nama 'Yoo Jung-hyuk' & '15 tahun' akurat (tanda seru minor pada #3) |
| `manhwa-4.png` | Manhwa Webtoon (KR) | Webtoon strip panjang standar 3 bubble | 3 | 3 | 0 | 0 | 5 | 5 | 5 | 5 | 3/3 deteksi, OCR RapidOCR PP-OCRv5, inpainting, rendering, dan terjemahan 100% bersih & akurat |
| `manhwa-5.png` | Manhwa Webtoon (KR) | Bubble bertumpuk + angka jam '3:00' latar gelap + strip panjang | 2 | 2 | 0 | 1 | 5 | 5 | 5 | 5 | 2/2 dialog utama bersih & akurat; 1 FP pada kotak jam '3:00' (#3) otomatis di-skip aman oleh fail-safe OCR (tidak merusak gambar) |
