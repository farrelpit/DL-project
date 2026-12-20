# Protokol & Kuesioner User Testing — Comic DL Translator (Browser Extension)

Dokumen ini dirancang khusus untuk memenuhi **Section 17 (User Testing)** dan **Section 18 Bab 8 (Real-World Evaluation)** pada `Form Submit Final Project COMP6826001.docx`, dengan mengacu pada **Section 21 (Experimental Integrity)** (100% responden & data nyata).

- **Produk yang Diuji:** **Comic DL Translator** — Chrome/Edge Manifest V3 Browser Extension + FastAPI Deep Learning Backend (`http://127.0.0.1:8000`).
- **Target Responden:** 5–10 responden nyata (mahasiswa / pembaca Manga, Manhwa/Webtoon, atau Komik digital).
- **Durasi per Sesi:** ~7–10 menit per responden (dijalankan langsung di laptop dengan backend lokal + ekstensi sudah terpasang).
- **Halaman Uji:** Local Demo Reader (`http://127.0.0.1:8000/demo-reader`, bisa langsung dibuka dari tombol buku di popup ekstensi) dan/atau halaman komik/webtoon asli di browser Chrome/Edge.

---

## 1. Skenario Tugas Terstruktur untuk Responden (Testing Protocol)

Berikan instruksi singkat yang sama kepada setiap responden agar hasil evaluasi konsisten, sekaligus catat observasi singkat (apakah peserta lancar, sempat bingung di tombol tertentu, atau langsung paham hasil deteksi):

1. **Pengenalan Singkat (1 menit):**  
   Jelaskan tujuan ekstensi: mendeteksi *speech bubble* lintas gaya komik secara otomatis langsung di halaman baca browser menggunakan model Deep Learning (YOLOv8), menghapus teks asli (*inpainting*), menerjemahkan ke Bahasa Indonesia/Inggris, lalu merender ulang teks terjemahan di dalam *bubble* tanpa teks ganda (*double text*).
2. **Tugas 1 — Pengaturan Awal & Terjemahan Halaman Manga (2 menit):**  
   - Minta responden membuka popup ekstensi **Comic DL Translator** (atau drawer **Floating Bar**), memastikan status backend aktif dan *switch* **Enable on this site** menyala, lalu memilih bahasa sumber (`Auto`) dan target (`Indonesian`).
   - Buka **Local Demo Reader** (`http://127.0.0.1:8000/demo-reader`) atau halaman Manga Jepang/Inggris, lalu jalankan terjemahan (klik tombol **Translate** pada Floating Bar atau aktifkan **Auto Translate** saat *scrolling*).
3. **Tugas 2 — Inspeksi Prediksi Model & Pergantian Mode Tampilan (2 menit):**  
   - Minta responden mengaktifkan **Debug View** (serta **Timing & Confidence** HUD / tab **Bubbles** di drawer) untuk melihat *bounding box* deteksi YOLOv8, skor *confidence*, dan rincian waktu proses per tahap.
   - Minta responden membandingkan tampilan **Translated** vs **Original** (atau **Inpainted / Clean**) untuk menilai kebersihan penghapusan teks asli dan kerapian teks terjemahan.
4. **Tugas 3 — Uji Lintas Domain Webtoon / Bubble Gelap & Perbandingan Model (2–3 menit):**  
   - Arahkan responden ke panel **Manhwa/Webtoon berwarna** (termasuk *dark/smoky bubble*, *glowing RPG window*, atau panel vertikal terpotong antar-gambar/*seam*).
   - Bila waktu memungkinkan, minta responden mencoba mengganti model di menu **Model** antara **Default (`YOLOv8s exp5`)** vs **Fast CPU (`YOLOv8n exp1`)** atau menggeser slider **Confidence**, lalu rasakan perbedaan kecepatan (*latency*) dan ketepatan deteksinya.
5. **Pengisian Kuesioner (2–3 menit):**  
   Minta responden mengisi kuesioner berikut secara jujur, termasuk mencatat kesalahan/kekurangan nyata yang mereka temui.

---

## 2. Draf Kuesioner Siap Salin ke Google Forms

> **Judul Form:** Evaluasi Pengguna (User Testing) — Comic DL Translator Browser Extension (Final Project Deep Learning COMP6826001)  
> **Deskripsi Singkat:** Terima kasih telah mencoba prototipe ekstensi browser penerjemah komik berbasis Deep Learning ini. Penilaian Anda bersifat anonim (dicatat dengan kode responden `R01`, `R02`, dst.) dan digunakan murni untuk evaluasi akademik kelayakan sistem di dunia nyata. Mohon berikan penilaian secara objektif termasuk kekurangan atau kesalahan yang Anda temukan.

### Bagian A — Profil Responden & Konteks Pengujian
1. **Inisial / Kode Responden** *(Jawaban singkat, contoh: R01)*
2. **Latar Belakang / Peran** *(Pilihan ganda)*:
   - Mahasiswa Informatika / IT
   - Mahasiswa Non-IT
   - Pembaca Komik Umum / Pekerja
3. **Seberapa sering Anda membaca komik digital (Manga/Manhwa/Komik Barat)?** *(Pilihan ganda)*:
   - Hampir setiap hari
   - 2–4 kali seminggu
   - Sesekali (beberapa kali sebulan)
   - Jarang / baru mencoba
4. **Jenis komik yang paling sering dibaca** *(Pilihan ganda / kotak centang)*:
   - Manga (Jepang, B&W)
   - Manhwa / Webtoon (Korea, Berwarna)
   - Komik Barat (Inggris, Berwarna)
   - Manhua (Mandarin, Berwarna)
5. **Halaman yang diuji hari ini** *(Pilihan ganda)*:
   - Local Demo Reader (`/demo-reader`) saja
   - Situs Komik / Webtoon Online saja
   - Local Demo Reader + Situs Komik / Webtoon Online
6. **Mode Perangkat & Model yang dicoba** *(Pilihan ganda)*:
   - Laptop/PC CPU — `YOLOv8s exp5` (Default)
   - Laptop/PC CPU — Perbandingan `YOLOv8s exp5` & `YOLOv8n exp1`
   - Laptop/PC GPU — `YOLOv8s exp5`

---

### Bagian B — Evaluasi Kuantitatif (Skala Likert 1–5)
*Skala:* **1 = Sangat Tidak Setuju** | **2 = Tidak Setuju** | **3 = Netral** | **4 = Setuju** | **5 = Sangat Setuju**

| Kode | Dimensi Section 17 | Pertanyaan Kuesioner |
| :---: | :--- | :--- |
| **Q01** | *Usability* | Antarmuka ekstensi (Popup & Floating Toolbar) mudah dipahami dan saya dapat langsung menerjemahkan halaman komik tanpa panduan teknis yang rumit. |
| **Q02** | *Usability* | Kontrol pengaturan bahasa (termasuk Auto-Detect), pemilihan model, slider *confidence*, serta tombol ganti tampilan (*Translated / Original / Debug*) mudah digunakan. |
| **Q03** | *Workflow* | Menerjemahkan langsung di halaman browser menggunakan ekstensi ini lebih praktis dan lebih sedikit memutus pengalaman membaca dibanding cara manual (*screenshot* → unggah ke penerjemah terpisah). |
| **Q04** | *Workflow* | Fitur khusus pembacaan browser (seperti *Floating Bar*, *Auto Translate* saat *scroll*, dan *Vertical Seam Stitching* pada panel webtoon) mendukung cara saya membaca komik sehari-hari. |
| **Q05** | *Prediction Interpretation* | Tampilan *Debug View* (*bounding box* + skor *confidence*) dan indikator *Timing & Confidence* membantu saya memahami area mana yang dideteksi atau terlewat oleh model Deep Learning. |
| **Q06** | *Visual Quality — Detection* | Model mampu mendeteksi sebagian besar *speech bubble* dialog dengan tepat lintas gaya komik (termasuk *bubble* gelap/berwarna) tanpa terlalu banyak salah deteksi pada latar atau SFX. |
| **Q07** | *Visual Quality — Inpainting & Rendering* | Teks asli di dalam *bubble* terhapus dengan bersih (tanpa teks ganda/*double text*) dan teks terjemahan tertata rapi serta mudah dibaca di dalam *bubble*. |
| **Q08** | *Usefulness — Translation* | Hasil terjemahan cukup akurat dan mudah dipahami untuk mengikuti alur percakapan komik berbahasa asing. |
| **Q09** | *Usefulness — Practical Value* | Secara keseluruhan, ekstensi ini bermanfaat untuk membantu pembaca komik *raw* (belum ada terjemahan resmi). |
| **Q10** | *Responsiveness / Speed* | Kecepatan waktu proses (*latency*) dari klik/scroll hingga hasil terjemahan muncul di halaman masih dapat diterima untuk kebutuhan membaca komik secara nyata. |
| **Q11** | *Practical Limitations Awareness* | Meskipun terdapat beberapa keterbatasan/kesalahan minor, kualitas hasil ekstensi ini masih memadai untuk digunakan sebagai alat bantu baca. |
| **Q12** | *User Satisfaction* | Secara keseluruhan, saya puas dengan ekstensi ini dan bersedia menggunakannya kembali apabila tersedia saat membaca komik berbahasa asing. |

---

### Bagian C — Evaluasi Kualitatif (Pertanyaan Terbuka)
13. **Fitur atau aspek apa yang menurut Anda paling membantu / paling baik dari ekstensi ini?** *(Paragraf)*
14. **Kesalahan atau kegagalan nyata apa yang Anda temukan selama pengujian?** *(Contoh: bubble gelap terlewat, SFX ikut terdeteksi, OCR salah baca huruf, teks terjemahan terlalu kecil/terpotong, panel terpotong seam bermasalah, terjemahan kaku, dll.)* *(Paragraf)*
15. **Menurut Anda, apa keterbatasan praktis terbesar jika ekstensi ini dipakai untuk membaca satu *chapter* komik/webtoon penuh (30–60 panel)?** *(Paragraf)*
16. **Saran perbaikan apa yang paling Anda prioritaskan untuk pengembangan berikutnya?** *(Paragraf)*

---

## 3. Cara Menyimpan & Mengolah Data Hasil ke Repo

Setelah 5–10 responden selesai mengisi:
1. Salin `phase6_evaluation/user_testing_responses_template.csv` menjadi `phase6_evaluation/user_testing_responses.csv`.
2. Masukkan setiap baris respons nyata (1 baris = 1 responden `R01`..`R10`) tanpa mengubah nama kolom header (`interface_tested` bisa diisi `Extension (Demo Reader)` / `Extension (Webtoon Live)` / `Extension (Demo + Live)`).
3. Jalankan `app/scripts/analyze_phase6.py` untuk menghitung rata-rata, standar deviasi, median, skor per dimensi Section 17, dan grafik visual otomatis untuk Laporan Bab 8.
