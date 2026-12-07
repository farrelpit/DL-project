# Trained Speech Bubble Detector Weights (`app/models/`)

Letakkan file bobot model hasil training **Third Run** (`comic_bubble_detection_pipeline.ipynb`) dari Google Drive (`/content/drive/MyDrive/DL_Comic_Detector/`) ke direktori ini:

| File Target di Folder Ini | Sumber di Google Drive | Mode di Aplikasi | Metrik Test Set (Third Run) |
| :--- | :--- | :--- | :--- |
| **`exp4_yolov8s_best.pt`** *(Wajib / Default)* | `outputs/experiments/exp4_architecture/weights/best.pt` | **Accuracy / Multi-Domain Mode** (`YOLOv8s @ 640px`, `21.46 MB`) | Macro-Domain mAP@50-95: **0.8432**, Domain Gap: **0.1055**, Manhwa: **0.7866**, CPU: ~292 ms |
| **`exp2_yolov8n_best.pt`** *(Sangat Disarankan)* | `outputs/experiments/exp2_domain_balance/weights/best.pt` | **Fast CPU Mode** (`YOLOv8n @ 640px`, `6.19 MB`) | Macro-Domain mAP@50-95: **0.8257**, Domain Gap: **0.1124**, CPU: ~100 ms (2.9× lebih cepat) |

## Catatan Deteksi Otomatis
- Backend otomatis memindai folder `app/models/` saat startup (dan mendukung hot-reload lewat `POST /api/models/reload` atau saat file ditambahkan).
- Jika **kedua file** tersedia, UI mengaktifkan pemilih model (*Accuracy Mode* vs *Fast CPU Mode*) dengan `exp4_yolov8s_best.pt` sebagai default.
- Jika hanya **satu file** tersedia, model tersebut otomatis dijadikan default.
- Jika belum ada file `.pt` di folder ini, server tetap dapat menyala dan menampilkan panduan penempatan file bobot pada UI & endpoint `/api/health`.
