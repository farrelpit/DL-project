"""Core Deep Learning Speech Bubble Detector (YOLOv8) + Post-Processing + Reading Order."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_NMS,
    DEFAULT_SOURCE_LANG,
    EDGE_BANNER_MARGIN_RATIO,
    EDGE_BANNER_MAX_ASPECT_RATIO,
    EDGE_BANNER_MIN_HEIGHT_RATIO,
    FONTS_DIR,
    KNOWN_MODEL_SPECS,
    MODELS_DIR,
    NESTED_IOS_THRESHOLD,
)
from backend.schemas import BubbleResult, ModelInfo


class ModelNotFoundError(RuntimeError):
    """Raised when no trained YOLOv8 detector weights are available."""


@dataclass
class RawDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return float(self.width * self.height)

    @property
    def x_center(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass
class _TileCandidate:
    det: RawDetection
    tile_idx: int
    clipped_top: bool = False
    clipped_bottom: bool = False
    clipped_left: bool = False
    clipped_right: bool = False
    tile_indices: Set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.tile_indices:
            self.tile_indices = {self.tile_idx}

    @property
    def clipped_seam(self) -> bool:
        return self.clipped_top or self.clipped_bottom or self.clipped_left or self.clipped_right


@dataclass
class DetectionOutput:
    bubbles: List[BubbleResult]
    detect_ms: float
    filtered_nested: int
    filtered_edge: int
    model_used: str
    device: str


def _intersection_area(a: RawDetection, b: RawDetection) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def suppress_nested_boxes(
    detections: List[RawDetection],
    ios_threshold: float = NESTED_IOS_THRESHOLD,
) -> Tuple[List[RawDetection], int]:
    """Drop lower-confidence boxes that are >= ios_threshold contained inside a kept box.

    Directly addresses 3rd Run visual error finding (nested sub-boxes causing double-inpainting).
    """
    if len(detections) <= 1:
        return list(detections), 0

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[RawDetection] = []
    dropped = 0

    for cand in ordered:
        cand_area = max(cand.area, 1.0)
        is_nested = False
        for existing in kept:
            inter = _intersection_area(existing, cand)
            ios = inter / cand_area
            if ios >= ios_threshold:
                is_nested = True
                break
        if is_nested:
            dropped += 1
        else:
            kept.append(cand)

    return kept, dropped


def filter_edge_banners(
    detections: List[RawDetection],
    img_w: int,
    img_h: int,
    margin_ratio: float = EDGE_BANNER_MARGIN_RATIO,
    max_aspect_ratio: float = EDGE_BANNER_MAX_ASPECT_RATIO,
    min_height_ratio: float = EDGE_BANNER_MIN_HEIGHT_RATIO,
) -> Tuple[List[RawDetection], int]:
    """Drop flat scanlator banners / publisher footnotes hugging the top or bottom page edge."""
    if not detections or img_h <= 0:
        return list(detections), 0

    # On tall webtoon strips (e.g. 800x15000), scale edge zone to a single screen-page height
    # rather than 4% of 15,000px so real bubbles near the top/bottom are never dropped.
    is_tall_strip = img_w > 0 and img_h > int(img_w * 2.0)
    ref_h = min(img_h, int(img_w * 1.6)) if is_tall_strip else img_h

    top_limit = ref_h * margin_ratio
    bottom_limit = img_h - (ref_h * margin_ratio)

    kept: List[RawDetection] = []
    dropped = 0

    for det in detections:
        near_top = det.y1 <= top_limit
        near_bottom = det.y2 >= bottom_limit
        aspect_ratio = det.width / max(det.height, 1)
        height_ratio = det.height / max(ref_h, 1)

        if (near_top or near_bottom) and (
            aspect_ratio > max_aspect_ratio
            or (height_ratio < min_height_ratio and (not is_tall_strip or aspect_ratio > 2.2))
        ):
            dropped += 1
        else:
            kept.append(det)

    return kept, dropped


def sort_reading_order(
    detections: List[RawDetection],
    source_lang: str = "ja",
) -> List[RawDetection]:
    """Sort speech bubbles into natural comic reading order.

    - Manga ('ja'): group vertically overlapping rows top-to-bottom, then right-to-left (RTL).
    - Manhwa / Comic / Manhua ('ko', 'en', 'zh'): top-to-bottom, then left-to-right (LTR).
    """
    if len(detections) <= 1:
        return list(detections)

    is_rtl = source_lang == "ja"
    by_top = sorted(detections, key=lambda d: (d.y1, d.y_center))

    rows: List[List[RawDetection]] = []
    row_spans: List[Tuple[float, float]] = []

    for det in by_top:
        placed = False
        for idx, (row_y1, row_y2) in enumerate(row_spans):
            overlap = min(det.y2, row_y2) - max(det.y1, row_y1)
            min_h = max(min(det.height, row_y2 - row_y1), 1.0)
            in_band = (row_y1 <= det.y_center <= row_y2) or (overlap / min_h >= 0.35)
            if in_band:
                rows[idx].append(det)
                # Update running average band to avoid chaining across the whole page
                n = len(rows[idx])
                avg_y1 = sum(b.y1 for b in rows[idx]) / n
                avg_y2 = sum(b.y2 for b in rows[idx]) / n
                row_spans[idx] = (avg_y1, avg_y2)
                placed = True
                break
        if not placed:
            rows.append([det])
            row_spans.append((float(det.y1), float(det.y2)))

    # Order rows strictly top-to-bottom by average vertical center
    rows_with_y = sorted(
        rows,
        key=lambda group: sum(b.y_center for b in group) / len(group),
    )

    ordered: List[RawDetection] = []
    for group in rows_with_y:
        group_sorted = sorted(group, key=lambda b: b.x_center, reverse=is_rtl)
        ordered.extend(group_sorted)

    return ordered


def _infer_auto_reading_direction(
    image: Image.Image,
    detections: List[RawDetection],
) -> str:
    """Lightweight visual fallback for reading order when source_lang='auto' before OCR runs.

    Classic B&W Manga with predominantly vertical speech bubbles reads RTL ('ja');
    everything else defaults to LTR ('en') until OCR detects the actual language.
    """
    if not detections:
        return "en"
    vertical_count = sum(1 for d in detections if d.height > d.width * 1.12)
    vertical_ratio = vertical_count / float(len(detections))
    if vertical_ratio < 0.55:
        return "en"

    # Quick low-res saturation probe to distinguish B&W manga from full-color webtoons/comics
    small = image.resize((128, 128), Image.Resampling.BILINEAR).convert("HSV")
    sat = small.getchannel("S")
    hist = sat.histogram()
    total_px = max(sum(hist), 1)
    mean_sat = sum(idx * cnt for idx, cnt in enumerate(hist)) / float(total_px)
    return "ja" if mean_sat < 22.0 else "en"


def _expand_clipped_colored_windows(
    image: Image.Image,
    detections: List[RawDetection],
) -> List[RawDetection]:
    """Expand YOLOv8 boxes that sliced through wide saturated colored Manhwa system windows.

    YOLOv8 sometimes crops the left/right edge of very wide translucent blue/red/gold
    Manhwa UI windows, leaving 1-3 characters outside the detected box. When a detected
    box is predominantly chromatic (high HSV saturation) and its boundary strip still sits
    deep inside the same hue, march outward until the window's outer border is reached.
    """
    if not detections:
        return []

    rgb = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    img_h, img_w = hsv.shape[:2]
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    expanded: List[RawDetection] = []
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
        w = x2 - x1
        h = y2 - y1
        if w < 40 or h < 30:
            expanded.append(det)
            continue

        roi_h = H[y1:y2, x1:x2]
        roi_s = S[y1:y2, x1:x2]
        roi_v = V[y1:y2, x1:x2]
        sat_mask = (roi_s >= 70) & (roi_v >= 55)
        if float(np.mean(sat_mask)) < 0.42:
            expanded.append(det)
            continue

        # Circular mean hue (OpenCV H is 0..179 representing 0..360 deg)
        angles = roi_h[sat_mask].astype(np.float64) * (2.0 * np.pi / 180.0)
        dom_hue = (np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))) % (2.0 * np.pi)) * (
            180.0 / (2.0 * np.pi)
        )
        dom_hue_i = int(round(dom_hue)) % 180

        def _hue_match(h_sl: np.ndarray, s_sl: np.ndarray, v_sl: np.ndarray) -> np.ndarray:
            dh = np.abs(h_sl.astype(np.int16) - dom_hue_i)
            dh = np.minimum(dh, 180 - dh)
            return (s_sl >= 55) & (v_sl >= 50) & (dh <= 24)

        cy1 = y1 + int(h * 0.12)
        cy2 = max(cy1 + 1, y2 - int(h * 0.12))

        # Horizontal collision limits from sibling detections on the same vertical band
        left_limit = max(0, x1 - int(w * 0.70))
        right_limit = min(img_w - 1, x2 + int(w * 0.70))
        for j, other in enumerate(detections):
            if j == idx:
                continue
            ov_y = min(y2, other.y2) - max(y1, other.y1)
            if ov_y <= 0 or ov_y / float(min(h, max(1, other.height))) < 0.35:
                continue
            if other.x2 <= x1 + 8:
                left_limit = max(left_limit, other.x2 + 2)
            if other.x1 >= x2 - 8:
                right_limit = min(right_limit, other.x1 - 2)

        new_x1, new_y1, new_x2, new_y2 = x1, y1, x2, y2

        # Expand LEFT if interior left edge strip is still deep inside the same colored window
        left_strip_ok = float(
            np.mean(_hue_match(H[cy1:cy2, x1 : min(x2, x1 + 6)], S[cy1:cy2, x1 : min(x2, x1 + 6)], V[cy1:cy2, x1 : min(x2, x1 + 6)]))
        )
        if left_strip_ok >= 0.45 and x1 > left_limit:
            last_ok = x1
            miss = 0
            hit_boundary = False
            for x in range(x1 - 1, left_limit - 1, -1):
                ratio = float(np.mean(_hue_match(H[cy1:cy2, x], S[cy1:cy2, x], V[cy1:cy2, x])))
                if ratio >= 0.30:
                    last_ok = x
                    miss = 0
                else:
                    miss += 1
                    if miss > 8:
                        hit_boundary = True
                        break
            if last_ok < x1 and (hit_boundary or last_ok > 0):
                new_x1 = max(0, last_ok - 6)

        # Expand RIGHT if interior right edge strip is still deep inside the same colored window
        right_strip_ok = float(
            np.mean(_hue_match(H[cy1:cy2, max(x1, x2 - 6) : x2], S[cy1:cy2, max(x1, x2 - 6) : x2], V[cy1:cy2, max(x1, x2 - 6) : x2]))
        )
        if right_strip_ok >= 0.45 and x2 < right_limit:
            last_ok = x2 - 1
            miss = 0
            hit_boundary = False
            for x in range(x2, right_limit + 1):
                ratio = float(np.mean(_hue_match(H[cy1:cy2, x], S[cy1:cy2, x], V[cy1:cy2, x])))
                if ratio >= 0.30:
                    last_ok = x
                    miss = 0
                else:
                    miss += 1
                    if miss > 8:
                        hit_boundary = True
                        break
            if last_ok >= x2 and (hit_boundary or last_ok < img_w - 1):
                new_x2 = min(img_w, last_ok + 7)

        # Check TOP / BOTTOM edges with updated horizontal span
        new_w = max(1, new_x2 - new_x1)
        cx1 = new_x1 + int(new_w * 0.12)
        cx2 = max(cx1 + 1, new_x2 - int(new_w * 0.12))

        top_limit = max(0, y1 - int(h * 0.50))
        top_strip_ok = float(
            np.mean(_hue_match(H[y1 : min(y2, y1 + 6), cx1:cx2], S[y1 : min(y2, y1 + 6), cx1:cx2], V[y1 : min(y2, y1 + 6), cx1:cx2]))
        )
        if top_strip_ok >= 0.45 and y1 > top_limit:
            last_ok = y1
            miss = 0
            hit_boundary = False
            for y in range(y1 - 1, top_limit - 1, -1):
                ratio = float(np.mean(_hue_match(H[y, cx1:cx2], S[y, cx1:cx2], V[y, cx1:cx2])))
                if ratio >= 0.30:
                    last_ok = y
                    miss = 0
                else:
                    miss += 1
                    if miss > 6:
                        hit_boundary = True
                        break
            if last_ok < y1 and (hit_boundary or last_ok > 0):
                new_y1 = max(0, last_ok - 6)

        bot_limit = min(img_h - 1, y2 + int(h * 0.50))
        bot_strip_ok = float(
            np.mean(_hue_match(H[max(y1, y2 - 6) : y2, cx1:cx2], S[max(y1, y2 - 6) : y2, cx1:cx2], V[max(y1, y2 - 6) : y2, cx1:cx2]))
        )
        if bot_strip_ok >= 0.45 and y2 < bot_limit:
            last_ok = y2 - 1
            miss = 0
            hit_boundary = False
            for y in range(y2, bot_limit + 1):
                ratio = float(np.mean(_hue_match(H[y, cx1:cx2], S[y, cx1:cx2], V[y, cx1:cx2])))
                if ratio >= 0.30:
                    last_ok = y
                    miss = 0
                else:
                    miss += 1
                    if miss > 6:
                        hit_boundary = True
                        break
            if last_ok >= y2 and (hit_boundary or last_ok < img_h - 1):
                new_y2 = min(img_h, last_ok + 7)

        expanded.append(
            RawDetection(
                x1=new_x1,
                y1=new_y1,
                x2=new_x2,
                y2=new_y2,
                confidence=det.confidence,
            )
        )

    return expanded


def reorder_bubbles_reading_order(
    bubbles: List[BubbleResult],
    source_lang: str,
) -> List[BubbleResult]:
    """Re-sort BubbleResult objects into natural reading order and reassign 1-indexed IDs."""
    if len(bubbles) <= 1:
        for idx, b in enumerate(bubbles, start=1):
            b.id = idx
        return list(bubbles)

    is_rtl = source_lang == "ja"

    def _y1(b: BubbleResult) -> int:
        return b.bbox[1]

    def _y2(b: BubbleResult) -> int:
        return b.bbox[3]

    def _h(b: BubbleResult) -> int:
        return max(1, b.bbox[3] - b.bbox[1])

    def _xc(b: BubbleResult) -> float:
        return (b.bbox[0] + b.bbox[2]) / 2.0

    def _yc(b: BubbleResult) -> float:
        return (b.bbox[1] + b.bbox[3]) / 2.0

    by_top = sorted(bubbles, key=lambda b: (_y1(b), _yc(b)))
    rows: List[List[BubbleResult]] = []
    row_spans: List[Tuple[float, float]] = []

    for bubble in by_top:
        placed = False
        for idx, (row_y1, row_y2) in enumerate(row_spans):
            overlap = min(_y2(bubble), row_y2) - max(_y1(bubble), row_y1)
            min_h = max(min(_h(bubble), row_y2 - row_y1), 1.0)
            in_band = (row_y1 <= _yc(bubble) <= row_y2) or (overlap / min_h >= 0.35)
            if in_band:
                rows[idx].append(bubble)
                n = len(rows[idx])
                avg_y1 = sum(_y1(b) for b in rows[idx]) / n
                avg_y2 = sum(_y2(b) for b in rows[idx]) / n
                row_spans[idx] = (avg_y1, avg_y2)
                placed = True
                break
        if not placed:
            rows.append([bubble])
            row_spans.append((float(_y1(bubble)), float(_y2(bubble))))

    rows_with_y = sorted(rows, key=lambda group: sum(_yc(b) for b in group) / len(group))

    ordered: List[BubbleResult] = []
    for group in rows_with_y:
        ordered.extend(sorted(group, key=_xc, reverse=is_rtl))

    for new_id, bubble in enumerate(ordered, start=1):
        bubble.id = new_id
    return ordered


def _load_badge_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        FONTS_DIR / "NotoSans-Bold.ttf",
        FONTS_DIR / "ComicNeue-Bold.ttf",
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_debug_overlay(image: Image.Image, bubbles: List[BubbleResult]) -> Image.Image:
    """Render bounding boxes, confidence scores, and reading-order badges on top of the page."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    img_w, img_h = base.size
    font_size = max(13, min(22, int(min(img_w, img_h) * 0.022)))
    font = _load_badge_font(font_size)
    stroke_w = max(2, min(4, int(min(img_w, img_h) * 0.0035)))

    for bubble in bubbles:
        x1, y1, x2, y2 = bubble.bbox
        if bubble.skipped:
            border_rgba = (245, 158, 11, 240)  # Amber
            fill_rgba = (245, 158, 11, 35)
            badge_bg = (180, 83, 9, 235)
            label = f"#{bubble.id} {bubble.confidence:.2f} (skip)"
        else:
            border_rgba = (16, 185, 129, 245)  # Emerald
            fill_rgba = (16, 185, 129, 32)
            badge_bg = (6, 95, 70, 238)
            if bubble.ocr_confidence is not None:
                label = f"#{bubble.id} D:{bubble.confidence:.2f} O:{bubble.ocr_confidence:.2f}"
            else:
                label = f"#{bubble.id} {bubble.confidence:.2f}"

        draw.rectangle([x1, y1, x2, y2], fill=fill_rgba, outline=border_rgba, width=stroke_w)

        text_bbox = draw.textbbox((0, 0), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad_x, pad_y = 6, 3

        bx1 = max(0, min(x1, img_w - (tw + 2 * pad_x)))
        by1 = y1 - (th + 2 * pad_y + 2)
        if by1 < 0:
            by1 = min(y1 + 2, img_h - (th + 2 * pad_y))
        bx2 = bx1 + tw + 2 * pad_x
        by2 = by1 + th + 2 * pad_y

        draw.rounded_rectangle([bx1, by1, bx2, by2], radius=5, fill=badge_bg)
        draw.text((bx1 + pad_x, by1 + pad_y - text_bbox[1]), label, font=font, fill=(255, 255, 255, 255))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return composited


class DetectorService:
    """Thread-safe YOLOv8 model registry, lazy loader, and post-processing engine."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._loaded_models: Dict[str, Any] = {}
        self._device: Optional[str] = None

    def get_device(self) -> str:
        if self._device is None:
            try:
                import torch

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self._device = "cpu"
        return self._device

    def scan_models(self) -> Tuple[List[ModelInfo], List[ModelInfo], Optional[str]]:
        """Inspect app/models/ and return (available_models, all_models, active_default_id)."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        known_filenames = {spec.filename for spec in KNOWN_MODEL_SPECS}
        all_models: List[ModelInfo] = []

        for spec in KNOWN_MODEL_SPECS:
            weight_path = self.models_dir / spec.filename
            exists = weight_path.is_file()
            size_mb = round(weight_path.stat().st_size / (1024 * 1024), 2) if exists else None
            all_models.append(
                ModelInfo(
                    id=spec.id,
                    name=spec.name,
                    short_name=spec.short_name,
                    filename=spec.filename,
                    mode_label=spec.mode_label,
                    imgsz=spec.imgsz,
                    available=exists,
                    file_size_mb=size_mb,
                    description=spec.description,
                    metrics=dict(spec.metrics),
                )
            )

        # Also recognize any custom trained *.pt weights placed directly in app/models/
        for extra_pt in sorted(self.models_dir.glob("*.pt")):
            if extra_pt.name in known_filenames:
                continue
            size_mb = round(extra_pt.stat().st_size / (1024 * 1024), 2)
            stem = extra_pt.stem
            all_models.append(
                ModelInfo(
                    id=f"custom_{stem}",
                    name=f"Custom Trained Model ({extra_pt.name})",
                    short_name=stem[:18],
                    filename=extra_pt.name,
                    mode_label="Custom Weight",
                    imgsz=640,
                    available=True,
                    file_size_mb=size_mb,
                    description=f"Custom YOLOv8 detector weight discovered at app/models/{extra_pt.name}.",
                    metrics={"size_mb": size_mb},
                )
            )

        available = [m for m in all_models if m.available]
        active_default = available[0].id if available else None
        return available, all_models, active_default

    def reload_models(self) -> Tuple[List[ModelInfo], List[ModelInfo], Optional[str]]:
        with self._lock:
            self._loaded_models.clear()
        return self.scan_models()

    def _resolve_and_load(self, model_id: Optional[str]) -> Tuple[Any, ModelInfo]:
        available, _, active_default = self.scan_models()
        if not available:
            raise ModelNotFoundError(
                "Belum ada file bobot model (.pt) di folder 'app/models/'. "
                "Unduh 'exp5_dark_multidomain_ft/weights/best.pt' dari Google Drive dan simpan sebagai "
                "'app/models/manwga_exp5_dark_yolov8s_best.pt' (opsional: 'manwga_exp1_yolov8n_best.pt')."
            )

        target_id = active_default if (not model_id or model_id == "auto") else model_id
        selected = next((m for m in available if m.id == target_id), None)
        if selected is None:
            available_ids = ", ".join(m.id for m in available)
            raise ModelNotFoundError(
                f"Model '{target_id}' tidak ditemukan atau belum tersedia. Model tersedia: {available_ids}"
            )

        with self._lock:
            model = self._loaded_models.get(selected.id)
            if model is None:
                from ultralytics import YOLO

                weight_path = self.models_dir / selected.filename
                model = YOLO(str(weight_path))
                self._loaded_models[selected.id] = model
        return model, selected

    @staticmethod
    def _build_tile_windows(img_w: int, img_h: int) -> List[Tuple[int, int, int, int]]:
        """Build overlapping square-ish tiles for tall webtoon strips or wide spreads."""
        if img_h > int(img_w * 1.65):
            tile_h = max(int(round(img_w * 1.35)), 640)
            if tile_h >= img_h:
                return [(0, 0, img_w, img_h)]
            overlap = max(int(round(tile_h * 0.28)), 180)
            stride = max(120, tile_h - overlap)
            windows: List[Tuple[int, int, int, int]] = []
            y = 0
            while y < img_h:
                y2 = min(img_h, y + tile_h)
                y1 = max(0, y2 - tile_h)
                windows.append((0, y1, img_w, y2))
                if y2 >= img_h:
                    break
                y += stride
            return windows

        if img_w > int(img_h * 1.65):
            tile_w = max(int(round(img_h * 1.35)), 640)
            if tile_w >= img_w:
                return [(0, 0, img_w, img_h)]
            overlap = max(int(round(tile_w * 0.28)), 180)
            stride = max(120, tile_w - overlap)
            windows = []
            x = 0
            while x < img_w:
                x2 = min(img_w, x + tile_w)
                x1 = max(0, x2 - tile_w)
                windows.append((x1, 0, x2, img_h))
                if x2 >= img_w:
                    break
                x += stride
            return windows

        return [(0, 0, img_w, img_h)]

    @staticmethod
    def _union_tile_candidates(entry: _TileCandidate, cand: _TileCandidate) -> _TileCandidate:
        a, b = entry.det, cand.det
        nx1 = min(a.x1, b.x1)
        ny1 = min(a.y1, b.y1)
        nx2 = max(a.x2, b.x2)
        ny2 = max(a.y2, b.y2)

        def _outer_clipped(val_a: int, clip_a: bool, val_b: int, clip_b: bool, take_min: bool) -> bool:
            if val_a == val_b:
                return clip_a and clip_b
            if take_min:
                return clip_a if val_a < val_b else clip_b
            return clip_a if val_a > val_b else clip_b

        return _TileCandidate(
            det=RawDetection(x1=nx1, y1=ny1, x2=nx2, y2=ny2, confidence=max(a.confidence, b.confidence)),
            tile_idx=entry.tile_idx,
            clipped_top=_outer_clipped(a.y1, entry.clipped_top, b.y1, cand.clipped_top, take_min=True),
            clipped_bottom=_outer_clipped(a.y2, entry.clipped_bottom, b.y2, cand.clipped_bottom, take_min=False),
            clipped_left=_outer_clipped(a.x1, entry.clipped_left, b.x1, cand.clipped_left, take_min=True),
            clipped_right=_outer_clipped(a.x2, entry.clipped_right, b.x2, cand.clipped_right, take_min=False),
            tile_indices=entry.tile_indices | cand.tile_indices,
        )

    @staticmethod
    def _extends_on_unclipped_side(base: _TileCandidate, extra: _TileCandidate) -> bool:
        tol_y = max(18, int(base.det.height * 0.15))
        tol_x = max(18, int(base.det.width * 0.15))
        return (
            ((not extra.clipped_top) and (extra.det.y1 < base.det.y1 - tol_y))
            or ((not extra.clipped_bottom) and (extra.det.y2 > base.det.y2 + tol_y))
            or ((not extra.clipped_left) and (extra.det.x1 < base.det.x1 - tol_x))
            or ((not extra.clipped_right) and (extra.det.x2 > base.det.x2 + tol_x))
        )

    @classmethod
    def _merge_tile_detections(
        cls,
        candidates: List[_TileCandidate],
        iou_threshold: float = 0.42,
    ) -> List[RawDetection]:
        """Merge detections across overlapping tiles, reconciling seam-clipped split bubbles."""
        if not candidates:
            return []

        # Prefer unclipped full detections over seam-clipped fragments, then higher confidence
        ordered = sorted(
            candidates,
            key=lambda item: (not item.clipped_seam, item.det.confidence),
            reverse=True,
        )
        kept: List[_TileCandidate] = []
        seam_tol = 6

        for cand in ordered:
            matched = False
            for idx, entry in enumerate(kept):
                # Never merge two distinct detections that came from the same tile
                if entry.tile_indices & cand.tile_indices:
                    continue

                a, b = entry.det, cand.det
                inter = _intersection_area(a, b)
                if inter <= 0.0:
                    continue

                area_a = max(a.area, 1.0)
                area_b = max(b.area, 1.0)
                union_area = max(area_a + area_b - inter, 1.0)
                iou = inter / union_area
                ios_a = inter / area_a
                ios_b = inter / area_b
                ios_min = max(ios_a, ios_b)

                x_ov = max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) / float(max(min(a.width, b.width), 1))
                y_ov = max(0, min(a.y2, b.y2) - max(a.y1, b.y1)) / float(max(min(a.height, b.height), 1))
                bbox_union_area = float(
                    (max(a.x2, b.x2) - min(a.x1, b.x1)) * (max(a.y2, b.y2) - min(a.y1, b.y1))
                )

                # 1. Standard cross-tile overlap duplicate (IoU >= threshold)
                if iou >= iou_threshold:
                    if (
                        (not cand.clipped_seam and ios_a >= 0.80 and area_b > area_a * 1.15)
                        or (
                            (cand.clipped_seam or entry.clipped_seam)
                            and cls._extends_on_unclipped_side(entry, cand)
                            and (x_ov >= 0.65 or y_ov >= 0.65)
                        )
                    ):
                        kept[idx] = cls._union_tile_candidates(entry, cand)
                    else:
                        entry.tile_indices |= cand.tile_indices
                    matched = True
                    break

                # 2. Seam-clipped fragment split across adjacent overlapping tiles
                if entry.clipped_seam or cand.clipped_seam:
                    # Pure clipped subset inside an already-unclipped full bubble -> drop fragment
                    if cand.clipped_seam and (not entry.clipped_seam) and ios_b >= 0.65 and not cls._extends_on_unclipped_side(entry, cand):
                        entry.tile_indices |= cand.tile_indices
                        matched = True
                        break

                    vert_seam_crossed = (
                        (cand.clipped_top and a.y1 < b.y1 + seam_tol <= a.y2)
                        or (cand.clipped_bottom and a.y1 <= b.y2 - seam_tol < a.y2)
                        or (entry.clipped_top and b.y1 < a.y1 + seam_tol <= b.y2)
                        or (entry.clipped_bottom and b.y1 <= a.y2 - seam_tol < b.y2)
                    )
                    horiz_seam_crossed = (
                        (cand.clipped_left and a.x1 < b.x1 + seam_tol <= a.x2)
                        or (cand.clipped_right and a.x1 <= b.x2 - seam_tol < a.x2)
                        or (entry.clipped_left and b.x1 < a.x1 + seam_tol <= b.x2)
                        or (entry.clipped_right and b.x1 <= a.x2 - seam_tol < b.x2)
                    )

                    is_seam_split = (
                        (vert_seam_crossed and x_ov >= 0.60 and (ios_min >= 0.35 or y_ov >= 0.35))
                        or (horiz_seam_crossed and y_ov >= 0.60 and (ios_min >= 0.35 or x_ov >= 0.35))
                    )
                    if is_seam_split and bbox_union_area <= 2.4 * max(area_a, area_b):
                        if cand.clipped_seam and (not entry.clipped_seam) and ios_b >= 0.75 and not cls._extends_on_unclipped_side(entry, cand):
                            entry.tile_indices |= cand.tile_indices
                        else:
                            kept[idx] = cls._union_tile_candidates(entry, cand)
                        matched = True
                        break

                # 3. Heavy cross-tile partial overlap (e.g., borderless dark bubble truncated in one tile)
                if (
                    ios_min >= 0.65
                    and x_ov >= 0.70
                    and y_ov >= 0.60
                    and bbox_union_area <= 2.0 * max(area_a, area_b)
                ):
                    if ios_b >= 0.80 and not cls._extends_on_unclipped_side(entry, cand):
                        entry.tile_indices |= cand.tile_indices
                    else:
                        kept[idx] = cls._union_tile_candidates(entry, cand)
                    matched = True
                    break

            if not matched:
                kept.append(cand)

        return [item.det for item in kept]

    def _run_yolo_tiles(
        self,
        model: Any,
        rgb: Image.Image,
        imgsz: int,
        conf_threshold: float,
        device: str,
    ) -> List[RawDetection]:
        img_w, img_h = rgb.size
        windows = self._build_tile_windows(img_w, img_h)

        if len(windows) == 1:
            results = model.predict(
                source=rgb,
                imgsz=imgsz,
                conf=float(conf_threshold),
                iou=DEFAULT_IOU_NMS,
                device=device,
                verbose=False,
            )
            raw: List[RawDetection] = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                for coords, conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
                    x1 = max(0, min(img_w - 1, int(round(coords[0]))))
                    y1 = max(0, min(img_h - 1, int(round(coords[1]))))
                    x2 = max(x1 + 1, min(img_w, int(round(coords[2]))))
                    y2 = max(y1 + 1, min(img_h, int(round(coords[3]))))
                    if (x2 - x1) >= 6 and (y2 - y1) >= 6:
                        raw.append(RawDetection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=float(conf)))
            return raw

        candidates: List[_TileCandidate] = []
        batch_size = 8
        seam_px = 4.0
        for start in range(0, len(windows), batch_size):
            chunk_win = windows[start : start + batch_size]
            crops = [rgb.crop(win) for win in chunk_win]
            results = model.predict(
                source=crops,
                imgsz=imgsz,
                conf=float(conf_threshold),
                iou=DEFAULT_IOU_NMS,
                device=device,
                verbose=False,
            )
            for offset, ((wx1, wy1, wx2, wy2), res) in enumerate(zip(chunk_win, results)):
                tile_idx = start + offset
                if res.boxes is None or len(res.boxes) == 0:
                    continue
                tile_w = wx2 - wx1
                tile_h = wy2 - wy1
                for coords, conf in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                    lx1, ly1, lx2, ly2 = coords
                    clipped_top = wy1 > 0 and ly1 <= seam_px
                    clipped_bottom = wy2 < img_h and ly2 >= tile_h - seam_px
                    clipped_left = wx1 > 0 and lx1 <= seam_px
                    clipped_right = wx2 < img_w and lx2 >= tile_w - seam_px
                    gx1 = max(0, min(img_w - 1, int(round(wx1 + lx1))))
                    gy1 = max(0, min(img_h - 1, int(round(wy1 + ly1))))
                    gx2 = max(gx1 + 1, min(img_w, int(round(wx1 + lx2))))
                    gy2 = max(gy1 + 1, min(img_h, int(round(wy1 + ly2))))
                    if (gx2 - gx1) >= 6 and (gy2 - gy1) >= 6:
                        candidates.append(
                            _TileCandidate(
                                det=RawDetection(x1=gx1, y1=gy1, x2=gx2, y2=gy2, confidence=float(conf)),
                                tile_idx=tile_idx,
                                clipped_top=clipped_top,
                                clipped_bottom=clipped_bottom,
                                clipped_left=clipped_left,
                                clipped_right=clipped_right,
                            )
                        )

        # SAHI-style full-image overview pass for moderate strips/spreads (aspect <= 2.8):
        # catches large/solid dark boxes that fall into a tile scale dead-zone while tiles preserve small/dense bubbles.
        aspect = max(img_h / max(float(img_w), 1.0), img_w / max(float(img_h), 1.0))
        if aspect <= 2.8:
            full_results = model.predict(
                source=rgb,
                imgsz=imgsz,
                conf=float(conf_threshold),
                iou=DEFAULT_IOU_NMS,
                device=device,
                verbose=False,
            )
            if full_results and full_results[0].boxes is not None and len(full_results[0].boxes) > 0:
                full_tile_idx = len(windows)
                boxes = full_results[0].boxes
                for coords, conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
                    gx1 = max(0, min(img_w - 1, int(round(coords[0]))))
                    gy1 = max(0, min(img_h - 1, int(round(coords[1]))))
                    gx2 = max(gx1 + 1, min(img_w, int(round(coords[2]))))
                    gy2 = max(gy1 + 1, min(img_h, int(round(coords[3]))))
                    if (gx2 - gx1) >= 6 and (gy2 - gy1) >= 6:
                        candidates.append(
                            _TileCandidate(
                                det=RawDetection(x1=gx1, y1=gy1, x2=gx2, y2=gy2, confidence=float(conf)),
                                tile_idx=full_tile_idx,
                            )
                        )

        return self._merge_tile_detections(candidates)

    def detect(
        self,
        image: Image.Image,
        model_id: Optional[str] = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        filter_edge: bool = True,
        source_lang: str = DEFAULT_SOURCE_LANG,
    ) -> DetectionOutput:
        """Run YOLOv8 detection (tiled for long webtoons) + post-processing + reading order."""
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        model, info = self._resolve_and_load(model_id)
        device = self.get_device()

        t0 = time.perf_counter()
        raw = self._run_yolo_tiles(
            model=model,
            rgb=rgb,
            imgsz=info.imgsz,
            conf_threshold=conf_threshold,
            device=device,
        )

        after_nested, filtered_nested = suppress_nested_boxes(raw)
        if filter_edge:
            after_edge, filtered_edge = filter_edge_banners(after_nested, img_w=img_w, img_h=img_h)
        else:
            after_edge, filtered_edge = after_nested, 0

        after_expand = _expand_clipped_colored_windows(rgb, after_edge)

        order_lang = (
            _infer_auto_reading_direction(rgb, after_expand)
            if source_lang == "auto"
            else source_lang
        )
        ordered = sort_reading_order(after_expand, source_lang=order_lang)
        detect_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        bubbles = [
            BubbleResult(
                id=idx,
                bbox=[d.x1, d.y1, d.x2, d.y2],
                confidence=round(d.confidence, 4),
            )
            for idx, d in enumerate(ordered, start=1)
        ]

        return DetectionOutput(
            bubbles=bubbles,
            detect_ms=detect_ms,
            filtered_nested=filtered_nested,
            filtered_edge=filtered_edge,
            model_used=info.id,
            device=device,
        )


detector_service = DetectorService()
