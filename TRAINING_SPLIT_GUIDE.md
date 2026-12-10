# Panduan Pembagian Training — Mode 100% `Run All` (Part 1 & Part 2)

Pembagian **5 eksperimen (`exp0` – `exp4`)** menggunakan **2 notebook terpisah** pada **1 Shared Google Drive** (`/content/drive/MyDrive/DL_Comic_Detector/`).  
Kalian **tidak perlu memilih sel satu per satu** — cukup klik **`Runtime → Run All`** di notebook masing-masing:

- Sel yang sudah selesai → otomatis **`[SKIP]`**
- Sel yang terputus (Colab disconnect) → otomatis **`[RESUME]`** dari `last.pt`
- Sel yang masih menunggu Part lain → otomatis **`[WAIT]`** *(tanpa error, lalu langsung cetak Dashboard)*

---

## 1. File Notebook

| File | Peran | Jatah Tugas |
| :--- | :--- | :--- |
| `manwga_train_part1.ipynb` | **Part 1 (Pemilik Drive)** | Preprocessing & EDA + `exp0_baseline` + `exp3_highres` + Evaluasi Akhir & Benchmark |
| `manwga_train_part2.ipynb` | **Part 2** | `exp1_augmentation` + `exp2_color_invariant` + `exp4_architecture` *(tanpa `ROBOFLOW_API_KEY`)* |
| `comic_bubble_detection_manwga_pipeline.ipynb` | **Master Lengkap** | Versi utuh (Fase 2 – Fase 4) untuk pengumpulan akhir (*submission*) |

---

## 2. Setup Sekali Saja (1 Shared Google Drive)

1. **Part 1:** Pastikan `/MyDrive/DL_Comic_Detector/` punya ruang kosong ≥ **6–8 GB**, lalu **Share (Editor)** ke akun Google Part 2.
2. **Part 2:** Buka Google Drive → **Shared with me** → klik kanan `DL_Comic_Detector` → **Organize → Add shortcut to Drive → My Drive**.
   - *Pengaman:* `Cell 0.1` Part 2 otomatis menolak jalan jika shortcut belum dipasang (tidak akan membuat folder kosong baru).
3. **Keduanya:** Di Colab pilih **Runtime → Change runtime type → T4 GPU**.

*(Otomatis aman untuk Drive lama: pada `Run All` #1 di Part 1, `ARCHIVE_LEGACY_MULTIDOMAIN_RUN = True` otomatis memindahkan hasil 3-dataset lama sekali saja ke `archive_legacy_multidomain/` tanpa menghapus `data/raw/` lama maupun arsip sebelumnya.)*

---

## 3. Mana yang Bisa Barengan (Paralel) & Urutan `Runtime → Run All`

| Tahap | Bisa Barengan? | Part 1 (`manwga_train_part1.ipynb`) | Part 2 (`manwga_train_part2.ipynb`) | Syarat Mulai |
| :--- | :---: | :--- | :--- | :--- |
| **Tahap 0** | **Tidak** (Part 1 dulu) | Preprocessing & EDA (`Cell 1.1`–`1.6`) | *(Tunggu `Cell 1.6` `[PASS]`)* | Mulai pertama kali |
| **Gelombang 1** | **BISA BARENGAN** | `exp0_baseline` | `exp1_augmentation` | Setelah `Cell 1.6` Part 1 `[PASS]` |
| **Gelombang 2** | **Tidak** (Part 2 saja) | *(Selesai `exp0`, tunggu `exp2`)* | `exp2_color_invariant` | Setelah **`exp0` & `exp1`** `COMPLETED` |
| **Gelombang 3** | **BISA BARENGAN** | `exp3_highres` (1024px) | `exp4_architecture` (`yolov8s`) | Setelah **`exp2`** `COMPLETED` |
| **Tahap Akhir** | **Tidak** (1 sesi GPU) | Evaluasi & Benchmark (`Cell 3.1`–`3.5`) | *(Selesai)* | Setelah **5/5 eksperimen** `COMPLETED` |

### Cara Jalankan (Cukup Klik `Runtime → Run All`)

1. **Part 1 — klik `Run All` #1** *(mulai sendiri dulu)*:
   - Menjalankan Preprocessing & EDA (`Cell 1.1`–`1.6`) lalu otomatis lanjut melatih **`exp0_baseline`**.
   - `exp3_highres` dan Evaluasi Akhir otomatis **`[WAIT]`** (rapi tanpa error).
   - **Sinyal Barengan #1:** Begitu `Cell 1.6` mencetak `[PASS]` *(tidak perlu tunggu `exp0` selesai!)*, **Part 2 langsung klik `Run All` #1 barengan dengan `exp0`**.
2. **Part 2 — klik `Run All` #1** *(**BARENGAN** dengan `exp0` Part 1)*:
   - Melatih **`exp1_augmentation`** bersamaan dengan `exp0` di Part 1.
   - Jika saat `exp1` selesai `exp0` Part 1 **sudah selesai**, Part 2 otomatis lanjut melatih **`exp2_color_invariant` → `exp4_architecture`** dalam 1 klik.
   - Jika `exp0` Part 1 belum selesai, `exp2` & `exp4` otomatis **`[WAIT]`** → begitu `exp0` selesai, Part 2 tinggal klik **`Run All` #2** (`exp1` otomatis `[SKIP]`, lanjut `exp2` → `exp4`).
   - **Sinyal Barengan #2:** Begitu `exp2` mencetak `[DONE]` *(tidak perlu tunggu `exp4` selesai!)*, **Part 1 langsung klik `Run All` #2 barengan dengan `exp4`**.
3. **Part 1 — klik `Run All` #2** *(**BARENGAN** dengan `exp4` Part 2)*:
   - Preprocessing, EDA, & `exp0` semuanya otomatis **`[SKIP]`** → langsung melatih **`exp3_highres`** bersamaan dengan `exp4` di Part 2.
   - Jika saat `exp3` selesai `exp4` Part 2 **sudah selesai**, Evaluasi Akhir (`Cell 3.1`–`3.5`) langsung jalan sampai **`[PASS]`**.
   - Jika `exp4` Part 2 masih berjalan, Evaluasi Akhir otomatis **`[WAIT]`** → begitu `exp4` selesai, Part 1 klik **`Run All` #3** (semua di atas `[SKIP]`, langsung jalan Evaluasi Akhir hingga **`[PASS]`**).

---

## 4. Jika Colab Disconnect / Limit GPU Habis

Cukup buka sesi Colab baru (GPU T4) lalu klik **`Runtime → Run All`** lagi:
- Yang sudah selesai otomatis **`[SKIP]`**.
- Eksperimen yang terputus otomatis **`[RESUME]`** dari `weights/last.pt` beserta akumulasi durasi training.
- *(Opsional)* Jika salah satu akun kehabisan kuota GPU dan akun lain ingin mengambil alih eksperimen yang terputus, jalankan di `comic_bubble_detection_manwga_pipeline.ipynb` dengan `IGNORE_ACTIVE_LOCK = True` di `Cell 2.2` (pastikan sesi sebelumnya sudah berhenti).

---

## 5. Checklist Singkat

- [ ] **Setup:** Folder `DL_Comic_Detector` di-share (Editor) & shortcut ditambahkan ke `My Drive` Part 2.
- [ ] **Part 1 (`Run All` #1):** Preprocessing `[PASS]` + `exp0_baseline` selesai.
- [ ] **Part 2 (`Run All`):** `exp1_augmentation` → `exp2_color_invariant` → `exp4_architecture` selesai.
- [ ] **Part 1 (`Run All` lanjutan):** `exp3_highres` + Evaluasi Akhir & Benchmark (`Cell 3.1`–`3.5`) `[PASS]`.
