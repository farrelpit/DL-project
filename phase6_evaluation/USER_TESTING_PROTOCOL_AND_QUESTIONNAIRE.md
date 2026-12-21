# Protokol & Kuesioner User Testing — Comic DL Translator

Panduan ringkas evaluasi pengguna (5–10 responden nyata) untuk **Section 17 (User Testing)** & **Bab 8 Laporan Akhir**.

- **Target:** 5–10 pembaca komik digital / mahasiswa
- **Durasi:** ~5–7 menit per orang
- **Alat Uji:** Chrome/Edge dengan ekstensi **Comic DL Translator** + backend lokal (`http://127.0.0.1:8000/demo-reader` atau situs komik/webtoon)

---

## 1. Alur Pengujian (~5 Menit)

1. **Pengenalan (30 detik):** Jelaskan singkat bahwa ekstensi ini otomatis mendeteksi balon dialog komik, menghapus teks asli, dan menggantinya dengan terjemahan langsung di browser.
2. **Coba Terjemahkan (2 menit):** Minta responden membuka `/demo-reader` (atau halaman komik), klik **Translate** di Floating Bar (atau aktifkan **Auto Translate**), lalu bandingkan tampilan **Translated** vs **Original**.
3. **Cek Debug & Panel Berwarna (2 menit):** Minta responden mengaktifkan **Debug View** untuk melihat kotak deteksi dan skor model, lalu coba pada panel berwarna / *bubble* gelap *(opsional: bandingkan model Default vs Fast CPU)*.
4. **Isi Kuesioner (1–2 menit):** Minta responden mengisi form secara jujur, termasuk kendala atau kesalahan yang ditemukan.

---

## 2. Kuesioner Google Forms (Siap Salin)

> **Judul:** Evaluasi Pengguna — Comic DL Translator  
> **Deskripsi:** Terima kasih sudah mencoba ekstensi penerjemah komik ini. Jawaban bersifat anonim untuk keperluan evaluasi proyek kuliah. Mohon isi sejujurnya, termasuk kekurangan yang Anda temukan.

### Bagian A — Profil Singkat
1. **Kode / Inisial** *(Jawaban singkat, contoh: R01)*
2. **Peran** *(Pilihan ganda)*: Mahasiswa IT / Mahasiswa Non-IT / Umum
3. **Seberapa sering Anda membaca komik digital?** *(Pilihan ganda)*: Sering (tiap minggu) / Kadang-kadang / Jarang

### Bagian B — Penilaian Ekstensi (Skala 1–5)
*Bisa dibuat dalam 1 **Multiple Choice Grid** di Google Forms.*  
**1 = Sangat Tidak Setuju | 2 = Tidak Setuju | 3 = Netral | 4 = Setuju | 5 = Sangat Setuju**

| Kode | Aspek | Pernyataan |
| :---: | :--- | :--- |
| **Q1** | Usability | Ekstensi dan tombol-tombolnya mudah dipahami serta digunakan. |
| **Q2** | Workflow | Menerjemahkan langsung di halaman baca lebih praktis dibanding cara manual (*screenshot* lalu *translate*). |
| **Q3** | Prediction Interpretation | Mode Debug (kotak deteksi & skor) membantu saya melihat area yang terdeteksi atau terlewat oleh model. |
| **Q4** | Visual — Detection | Balon percakapan (*speech bubble*) sebagian besar terdeteksi dengan tepat. |
| **Q5** | Visual — Rendering | Teks asli terhapus bersih dan teks terjemahan rapi serta mudah dibaca. |
| **Q6** | Usefulness | Hasil terjemahan mudah dipahami dan bermanfaat untuk membaca komik berbahasa asing. |
| **Q7** | Speed / Practicality | Waktu tunggu terjemahan masih nyaman untuk membaca komik. |
| **Q8** | User Satisfaction | Meski ada kekurangan kecil, secara keseluruhan saya puas dan mau memakai ekstensi ini lagi. |

### Bagian C — Masukan Singkat (Isian Pendek)
1. **Hal apa yang paling Anda sukai dari ekstensi ini?**
2. **Kesalahan atau kekurangan apa yang Anda temui saat mencoba?** *(Contoh: bubble terlewat, teks terpotong, agak lambat, terjemahan kurang pas)*
3. **Saran perbaikan utama agar lebih nyaman dipakai?** *(Opsional)*

---

## 3. Menyimpan & Mengolah Hasil

1. Salin `phase6_evaluation/user_testing_responses_template.csv` menjadi `phase6_evaluation/user_testing_responses.csv`.
2. Isi 1 baris per responden (`R01`–`R10`) sesuai urutan kolom template.
3. Jalankan `app/scripts/analyze_phase6.py` untuk membuat tabel statistik dan grafik Bab 8 secara otomatis.
