"""Configuration, paths, model registry specs, and defaults for the Comic Translator backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


APP_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = APP_DIR / "models"
ASSETS_DIR = APP_DIR / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
SAMPLES_DIR = ASSETS_DIR / "samples"
FRONTEND_DIST_DIR = APP_DIR / "frontend" / "dist"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    short_name: str
    filename: str
    mode_label: str
    imgsz: int
    description: str
    metrics: Dict[str, float]


# Evidence-backed model registry directly from MANWGA_RUN_FINDINGS.md (incl. Exp5 Remediation)
KNOWN_MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        id="manwga_exp5_dark_yolov8s",
        name="YOLOv8s — All-Domain + Dark Best (exp5)",
        short_name="YOLOv8s exp5",
        filename="manwga_exp5_dark_yolov8s_best.pt",
        mode_label="Default / All-Domain + Dark",
        imgsz=640,
        description=(
            "Default final model (Exp5 fine-tuned): Manwga mAP@50 0.9862, Multi-Domain Macro "
            "mAP@50-95 0.8443 (Manhwa 0.8071, Gap 0.0927), & Dark/Smoky Stress mAP@50 0.9839."
        ),
        metrics={
            "map50_95": 0.8645,
            "map50": 0.9862,
            "manwga_map50_95": 0.8258,
            "macro_map50_95": 0.8443,
            "domain_gap": 0.0927,
            "dark_stress_map50": 0.9839,
            "dark_stress_map50_95": 0.8645,
            "dark_stress_recall": 0.9626,
            "gpu_ms_ref": 10.7,
            "cpu_ms_ref": 342.9,
            "size_mb": 21.46,
        },
    ),
    ModelSpec(
        id="manwga_exp1_yolov8n",
        name="YOLOv8n — Fast CPU (exp1)",
        short_name="YOLOv8n exp1",
        filename="manwga_exp1_yolov8n_best.pt",
        mode_label="Fast CPU",
        imgsz=640,
        description=(
            "2.2x lebih cepat di CPU (~159 ms Colab / ~99 ms lokal) & 3.5x lebih kecil (6.21 MB), "
            "meraih Manwga Test mAP@50-95 0.8402 & mAP@50 0.9865."
        ),
        metrics={
            "map50_95": 0.8402,
            "map50": 0.9865,
            "precision": 0.9793,
            "recall": 0.9738,
            "f1_score": 0.9765,
            "gpu_ms_ref": 9.0,
            "cpu_ms_ref": 158.8,
            "size_mb": 6.21,
        },
    ),
    ModelSpec(
        id="manwga_exp4_yolov8s",
        name="YOLOv8s — Manwga Baseline (exp4)",
        short_name="YOLOv8s exp4",
        filename="manwga_exp4_yolov8s_best.pt",
        mode_label="Manwga Baseline",
        imgsz=640,
        description=(
            "Model sebelum Exp5 fine-tuning: Manwga Test mAP@50-95 tertinggi (0.8451, mAP@50 0.9873), "
            "berguna untuk perbandingan Before/After dark bubble vs exp5."
        ),
        metrics={
            "map50_95": 0.8451,
            "map50": 0.9873,
            "dark_stress_map50": 0.7210,
            "dark_stress_map50_95": 0.3535,
            "precision": 0.9813,
            "recall": 0.9780,
            "f1_score": 0.9797,
            "gpu_ms_ref": 11.2,
            "cpu_ms_ref": 363.7,
            "size_mb": 21.48,
        },
    ),
    ModelSpec(
        id="manwga_exp2_color_yolov8n",
        name="YOLOv8n — Global Color-Aug (exp2)",
        short_name="YOLOv8n exp2",
        filename="manwga_exp2_color_yolov8n_best.pt",
        mode_label="Global Color-Aug",
        imgsz=640,
        description=(
            "Baseline augmentasi warna global (15% invert + 20% BGR tint): Manwga mAP@50-95 0.8378, "
            "Dark Stress mAP@50 0.8280, CPU tercepat (~124 ms Colab)."
        ),
        metrics={
            "map50_95": 0.8378,
            "map50": 0.9855,
            "dark_stress_map50": 0.8280,
            "dark_stress_map50_95": 0.4094,
            "precision": 0.9793,
            "recall": 0.9677,
            "f1_score": 0.9735,
            "gpu_ms_ref": 8.4,
            "cpu_ms_ref": 124.2,
            "size_mb": 6.21,
        },
    ),
]


# Detection & post-processing hyperparameters (validated by ManwgaSpeechBubble visual error analysis)
DEFAULT_CONF_THRESHOLD: float = 0.30
MIN_CONF_THRESHOLD: float = 0.15
MAX_CONF_THRESHOLD: float = 0.85
DEFAULT_IOU_NMS: float = 0.50

# Nested-box containment suppression (IoS >= 0.80 prevents double-inpainting/double-text)
NESTED_IOS_THRESHOLD: float = 0.80

# Edge-banner watermark filter (mitigates scanlator banners & publisher footnotes)
EDGE_BANNER_MARGIN_RATIO: float = 0.04
EDGE_BANNER_MAX_ASPECT_RATIO: float = 5.0
EDGE_BANNER_MIN_HEIGHT_RATIO: float = 0.04

# Language & engine options (strictly Korean, Japanese, Chinese, English -> Indonesian/English)
DEFAULT_SOURCE_LANG: str = "auto"
DEFAULT_TARGET_LANG: str = "id"

SUPPORTED_SOURCE_LANGS: Dict[str, str] = {
    "auto": "Auto Detect (JP / KR / ZH / EN)",
    "ja": "Jepang — Manga",
    "ko": "Korea — Manhwa",
    "zh": "Mandarin — Manhua",
    "en": "Inggris — Comic",
}

SUPPORTED_TARGET_LANGS: Dict[str, str] = {
    "id": "Indonesia",
    "en": "Inggris",
}

SUPPORTED_TRANSLATOR_ENGINES: Dict[str, str] = {
    "google": "Online Batch (Cepat)",
    "marian_local": "Local MarianMT (Offline)",
}

# Built-in 1-click Demo Sample Gallery
SAMPLE_GALLERY: List[Dict[str, str]] = [
    {
        "id": "manga_jp",
        "title": "Manga (B&W — JP)",
        "domain": "Manga",
        "source_lang": "ja",
        "target_lang": "id",
        "filename": "sample_manga_jp.png",
        "description": "Halaman manga hitam-putih dengan teks vertikal Jepang & urutan baca kanan-ke-kiri (RTL).",
    },
    {
        "id": "manhwa_kr",
        "title": "Manhwa (Color — KR)",
        "domain": "Manhwa",
        "source_lang": "ko",
        "target_lang": "id",
        "filename": "sample_manhwa_kr.png",
        "description": "Panel webtoon/manhwa berwarna dengan bubble gelap, teks Korea, & banner watermark tepi bawah.",
    },
    {
        "id": "comic_en",
        "title": "Western Comic (Color — EN)",
        "domain": "Western Comic",
        "source_lang": "en",
        "target_lang": "id",
        "filename": "sample_comic_en.png",
        "description": "Halaman komik Barat berwarna dengan dialog ALL CAPS & urutan baca kiri-ke-kanan (LTR).",
    },
]

# Upload limits (supports ultra-tall webtoon strips without crushing text width)
MAX_IMAGE_BYTES: int = 40 * 1024 * 1024  # 40 MB
MAX_IMAGE_SIDE: int = 4096
MAX_WEBTOON_WIDTH: int = 2560
MAX_WEBTOON_HEIGHT: int = 32768
MAX_IMAGE_PIXELS: int = 36_000_000
