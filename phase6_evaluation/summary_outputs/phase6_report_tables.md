# Phase 6 Real-World Evaluation Summary (Auto-Generated from Real Data)

## 1. End-to-End Computational & OOD Benchmark

| Model ID | Device | Pages | Avg Bubbles (Tr/Sk) | Detect (ms) | OCR (ms) | MT (ms) | Inpaint (ms) | Render (ms) | Mean Total (ms) | Median Total (ms) | Peak RAM (MB) | Mean Det Conf | Mean OCR Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | cpu | 13 | 4.31 (52/4) | 267.2 | 1566.6 | 1895.7 | 399.8 | 79.1 | **4247.0** | 3839.2 | 1171.4 | 0.8910 | 0.9570 |
| `manwga_exp1_yolov8n` | cpu | 13 | 3.85 (46/4) | 136.0 | 1397.3 | 1644.8 | 342.8 | 73.9 | **3625.5** | 3535.2 | 1249.3 | 0.8794 | 0.9613 |
| `manwga_exp4_yolov8s` | cpu | 13 | 4.00 (49/3) | 247.0 | 1418.3 | 1681.4 | 363.4 | 74.5 | **3817.8** | 3973.0 | 1368.7 | 0.8911 | 0.9459 |

### Proporsi Waktu Komputasi per Tahap (Bottleneck Analysis)

| Model ID | Detection (%) | OCR (%) | Translation (%) | Inpainting (%) | Rendering (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `manwga_exp5_dark_yolov8s` | 6.3% | 37.2% | 45.0% | 9.5% | 1.9% |
| `manwga_exp1_yolov8n` | 3.8% | 38.9% | 45.8% | 9.5% | 2.1% |
| `manwga_exp4_yolov8s` | 6.5% | 37.5% | 44.4% | 9.6% | 2.0% |

### Detail Per Halaman OOD (`manwga_exp5_dark_yolov8s`)

| Halaman | Resolusi | Bahasa | Bubbles (Det/Tr/Sk) | Det Conf | OCR Conf | Det (ms) | OCR (ms) | MT (ms) | Inp+Ren (ms) | Total (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `manga-1.png` | 1011×1425 | ja→id | 4/4/0 | 0.9095 | - | 212.02 | 3126.17 | 3464.2 | 600.6 | **7436.97** |
| `manga-2.png` | 399×501 | ja→id | 1/1/0 | 0.9458 | - | 216.67 | 394.66 | 1599.08 | 21.5 | **2237.81** |
| `manga-3.png` | 1116×603 | ja→id | 6/6/0 | 0.8152 | - | 362.83 | 3061.34 | 1716.73 | 493.1 | **5658.2** |
| `manga-4.png` | 1008×1429 | ja→id | 8/8/0 | 0.8905 | - | 172.75 | 4004.88 | 1909.14 | 238.6 | **6362.76** |
| `manga-8.png` | 800×800 | ja→id | 1/1/0 | 0.9061 | - | 262.79 | 451.45 | 1626.25 | 155.0 | **2511.1** |
| `manga_en-5.png` | 736×1036 | en→id | 11/10/1 | 0.9159 | 0.9927 | 164.52 | 1950.63 | 1774.72 | 415.4 | **4346.93** |
| `manga_en-6.png` | 1137×1600 | en→id | 8/7/1 | 0.8887 | 0.988 | 205.09 | 2109.55 | 1825.96 | 969.8 | **5171.65** |
| `manga_en-7.png` | 1137×1600 | en→id | 6/5/1 | 0.859 | 0.8908 | 199.27 | 2300.26 | 1586.22 | 897.9 | **5041.64** |
| `manhwa-1.png` | 690×1600 | ko→id | 1/1/0 | 0.8095 | 0.9996 | 357.96 | 295.11 | 2035.1 | 432.4 | **3147.37** |
| `manhwa-2.png` | 690×1600 | ko→id | 1/1/0 | 0.9255 | 0.9224 | 319.63 | 346.57 | 1829.51 | 313.6 | **2834.72** |
| `manhwa-3.png` | 690×1600 | ko→id | 3/3/0 | 0.9141 | 0.9111 | 332.29 | 753.49 | 1910.07 | 809.1 | **3839.22** |
| `manhwa-4.png` | 690×1600 | ko→id | 3/3/0 | 0.8985 | 0.9515 | 315.4 | 546.72 | 1646.47 | 370.5 | **2913.68** |
| `manhwa-5.png` | 690×1600 | ko→id | 3/2/1 | 0.9041 | 0.9996 | 352.62 | 1024.47 | 1720.83 | 507.6 | **3708.4** |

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

- **Total Halaman Diaudit:** 13 | **Total GT Bubbles:** 56 | **TP:** 53 | **FN:** 3 | **FP:** 3
- **Micro OOD Detection Precision:** `0.9464` | **Recall:** `0.9464` | **F1-Score:** `0.9464`
- **Mean OCR Quality (1–5):** `4.85 ± 0.38` (Median: 5.0, Min–Max: 4–5)
- **Mean Inpainting Quality (1–5):** `4.85 ± 0.38` (Median: 5.0, Min–Max: 4–5)
- **Mean Rendering Quality (1–5):** `4.85 ± 0.38` (Median: 5.0, Min–Max: 4–5)
- **Mean Translation Quality (1–5):** `4.62 ± 0.51` (Median: 5.0, Min–Max: 4–5)

| File | Domain | Tantangan | GT | TP | FN | FP | OCR | Inpaint | Render | Trans | Catatan Failure Mode |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `manga-1.png` | Manga B&W | Aksi + 3 kotak narasi + kotak judul jurus vertikal + SFX | 4 | 4 | 0 | 0 | 4 | 4 | 4 | 4 | 4/4 terdeteksi (exp4/exp1 hanya 3/4); sisa tipis kaligrafi pada judul jurus vertikal & terjemahan nama tokoh literal |
| `manga-2.png` | Manga B&W | Low-res scan (399x501) + teks vertikal bergaya tanpa border + footer gelap | 2 | 1 | 1 | 0 | 5 | 5 | 5 | 5 | Bubble utama sempurna; teks vertikal bergaya tanpa border di kiri bawah terlewat (FN=1); footer gelap aman diabaikan |
| `manga-3.png` | Manga B&W | Landscape crop + bubble terpotong tepi + furigana + balon SFX kecil | 5 | 5 | 0 | 1 | 4 | 4 | 4 | 4 | 5 dialog utama bersih & akurat; 1 bubble terbuka terbelah 2 box & balon SFX kecil (#5) inpaint 0px -> double text |
| `manga-4.png` | Manga B&W | Panel hitam penuh + 2 kotak tanggal hitam + 6 bubble putih | 8 | 8 | 0 | 0 | 5 | 5 | 5 | 4 | 8/8 sempurna termasuk 2 kotak tanggal latar hitam dirender teks putih bersih (exp4/exp1 hanya 6/8) |
| `manga-8.png` | Manga B&W | Ilustrasi detail tinggi + 1 bubble vertikal panjang ber-furigana | 1 | 1 | 0 | 0 | 5 | 5 | 5 | 4 | Deteksi, inpainting furigana, dan rendering 100% bersih |
| `manga_en-5.png` | Manga B&W (EN) | Dialog sangat padat (11 bubble ALL CAPS) + bubble elipsis | 11 | 11 | 0 | 0 | 5 | 5 | 5 | 5 | 11/11 deteksi sempurna + bubble '...' aman di-skip; seluruh 10 dialog ALL CAPS bersih & akurat dengan RapidOCR PP-OCRv5 |
| `manga_en-6.png` | Manga B&W (EN) | Dialog padat + bubble bertumpuk + teks dialog bergaya tanpa border | 9 | 8 | 1 | 0 | 5 | 5 | 5 | 5 | 8/9 bubble terdeteksi (+ '...' di-skip aman); teks bergaya 'I SAID TOO MUCH' tanpa border di atas wajah terlewat (FN=1); seluruh dialog terdeteksi akurat & inpainting bersih |
| `manga_en-7.png` | Manga B&W (EN) | SFX Jepang raksasa di belakang 5 bubble dialog panjang ALL CAPS | 5 | 5 | 0 | 1 | 5 | 5 | 5 | 5 | 5/5 dialog panjang bersih & akurat; 1 FP (#3 conf=0.61) pada sebagian SFX besar otomatis di-skip aman oleh low-confidence OCR guard (tanpa merusak SFX) |
| `manhwa-1.png` | Manhwa Webtoon (KR) | Dark smoky borderless bubble + kotak narasi hitam + strip panjang (H/W=2.32) | 2 | 1 | 1 | 0 | 5 | 5 | 5 | 5 | exp5 mendeteksi & membersihkan dark smoky bubble (conf=0.81 vs exp4/exp1 0 deteksi) dengan OCR & terjemahan akurat 100%; kotak hitam kecil '...없다.' masih terlewat (FN=1) |
| `manhwa-2.png` | Manhwa Webtoon (KR) | Glowing blue RPG system window + teks narasi melayang + strip panjang | 1 | 1 | 0 | 0 | 5 | 5 | 5 | 5 | RPG system window biru terdeteksi (conf=0.93) dengan OCR & terjemahan akurat 100% serta surgical inpaint jaga bingkai neon & ikon jendela utuh; teks narasi melayang di luar bubble tidak dideteksi sesuai desain |
| `manhwa-3.png` | Manhwa Webtoon (KR) | Bubble terhubung + SFX biru besar + glowing blue RPG system window + strip panjang | 3 | 3 | 0 | 0 | 5 | 5 | 5 | 4 | 3/3 sempurna termasuk RPG system window biru (bingkai utuh) & SFX biru besar aman diabaikan; nama 'Yoo Jung-hyuk' & '15 tahun' akurat (tanda seru minor pada #3) |
| `manhwa-4.png` | Manhwa Webtoon (KR) | Webtoon strip panjang standar 3 bubble | 3 | 3 | 0 | 0 | 5 | 5 | 5 | 5 | 3/3 deteksi, OCR RapidOCR PP-OCRv5, inpainting, rendering, dan terjemahan 100% bersih & akurat |
| `manhwa-5.png` | Manhwa Webtoon (KR) | Bubble bertumpuk + angka jam '3:00' latar gelap + strip panjang | 2 | 2 | 0 | 1 | 5 | 5 | 5 | 5 | 2/2 dialog utama bersih & akurat; 1 FP pada kotak jam '3:00' (#3) otomatis di-skip aman oleh fail-safe OCR (tidak merusak gambar) |
