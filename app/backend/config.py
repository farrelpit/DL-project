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


# Evidence-backed model registry directly from THIRD_RUN_FINDINGS.md
KNOWN_MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        id="exp4_yolov8s",
        name="YOLOv8s — Multi-Domain Best (exp4)",
        short_name="YOLOv8s exp4",
        filename="exp4_yolov8s_best.pt",
        mode_label="Accuracy / Multi-Domain",
        imgsz=640,
        description=(
            "Default model: Macro-Domain Test mAP@50-95 tertinggi (0.8432), "
            "Domain Gap terkecil (0.1055), dan performa Manhwa terbaik (0.7866)."
        ),
        metrics={
            "macro_map50_95": 0.8432,
            "global_map50_95": 0.8871,
            "domain_gap": 0.1055,
            "manga_map50_95": 0.8921,
            "manhwa_map50_95": 0.7866,
            "comic_map50_95": 0.8508,
            "cpu_ms_ref": 291.7,
            "size_mb": 21.46,
        },
    ),
    ModelSpec(
        id="exp2_yolov8n",
        name="YOLOv8n — Fast CPU (exp2)",
        short_name="YOLOv8n exp2",
        filename="exp2_yolov8n_best.pt",
        mode_label="Fast CPU",
        imgsz=640,
        description=(
            "2.9x lebih cepat di CPU (~100 ms vs ~292 ms), ukuran 3.5x lebih kecil, "
            "tetap meraih Macro-Domain mAP@50-95 0.8257 & Domain Gap 0.1124."
        ),
        metrics={
            "macro_map50_95": 0.8257,
            "global_map50_95": 0.8733,
            "domain_gap": 0.1124,
            "manga_map50_95": 0.8785,
            "manhwa_map50_95": 0.7661,
            "comic_map50_95": 0.8325,
            "cpu_ms_ref": 100.0,
            "size_mb": 6.19,
        },
    ),
]


# Detection & post-processing hyperparameters (based on 3rd Run visual error analysis)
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

# Language & engine options
SUPPORTED_SOURCE_LANGS: Dict[str, str] = {
    "ja": "Jepang — Manga",
    "ko": "Korea — Manhwa",
    "en": "Inggris — Comic",
    "zh": "Mandarin — Manhua",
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

# Upload limits
MAX_IMAGE_BYTES: int = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_SIDE: int = 4096
