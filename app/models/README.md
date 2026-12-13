# Trained Speech Bubble Detector Weights (`app/models/`)

File bobot model hasil training **`ManwgaSpeechBubble` + `Exp5` Dark/Multi-Domain Fine-Tuning** (lihat `MANWGA_RUN_FINDINGS.md`) dari Google Drive (`/content/drive/MyDrive/DL_Comic_Detector/`):

| File Target di Folder Ini | Sumber di Google Drive | Mode di Aplikasi | Metrik Aktual |
| :--- | :--- | :--- | :--- |
| **`manwga_exp5_dark_yolov8s_best.pt`** *(Wajib / Default)* | `outputs/experiments/exp5_dark_multidomain_ft/weights/best.pt` | **Default — All-Domain + Dark Best** (`YOLOv8s @ 640px`, `21.46 MB`) | Manwga mAP@50: **0.9862**, Multi-Domain Macro: **0.8443** (Gap **0.0927**), Dark Stress mAP@50: **0.9839** (`50-95`: **0.8645**), GPU: `10.7 ms`, CPU: `~343 ms` |
| **`manwga_exp1_yolov8n_best.pt`** *(Disarankan)* | `outputs/experiments/exp1_augmentation/weights/best.pt` | **Fast CPU** (`YOLOv8n @ 640px`, `6.21 MB`) | Manwga mAP@50-95: **0.8402**, mAP@50: **0.9865**, GPU: `9.0 ms`, CPU: `~159 ms` |
| **`manwga_exp4_yolov8s_best.pt`** *(Pembanding Before)* | `outputs/experiments/exp4_architecture/weights/best.pt` | **Manwga Baseline** (`YOLOv8s @ 640px`, `21.48 MB`) | Manwga mAP@50-95: **0.8451**, Dark Stress mAP@50: `0.7210` (pembanding Before/After vs `exp5`) |
| **`manwga_exp2_color_yolov8n_best.pt`** *(Pembanding Color-Aug)* | `outputs/experiments/exp2_color_invariant/weights/best.pt` | **Global Color-Aug** (`YOLOv8n @ 640px`, `6.21 MB`) | Manwga mAP@50-95: **0.8378**, Dark Stress mAP@50: `0.8280`, CPU: `~124 ms` |
