"""OCR Service for Japanese, Korean, Chinese, and English Comics with Auto-Detect (KO / JA / ZH / EN)."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.schemas import BubbleResult

LOGGER = logging.getLogger(__name__)

# Common English comic acronyms preserved when normalizing ALL-CAPS dialogue
_PRESERVED_UPPER = {
    "I",
    "OK",
    "TV",
    "AI",
    "ID",
    "UK",
    "US",
    "USA",
    "FBI",
    "CIA",
    "DNA",
    "HP",
    "MP",
    "XP",
    "NPC",
    "VIP",
    "SOS",
    "CEO",
    "HQ",
    "ER",
    "GPS",
    "SFX",
}

# EasyOCR recognizer profiles (strictly Korean, English, Japanese, Chinese; all share ONE CRAFT detector)
_RECOGNIZER_LANGS: Dict[str, Tuple[str, ...]] = {
    "ko": ("ko", "en"),
    "en": ("en",),
    "ja": ("ja", "en"),
    "zh": ("ch_sim", "en"),
}


def is_meaningful_text(text: str) -> bool:
    """Return True if text contains at least one alphanumeric / CJK / Hangul character."""
    if not text:
        return False
    return any(ch.isalnum() for ch in text)


def analyze_text_script(text: str) -> Dict[str, int]:
    """Count characters across the 4 supported comic scripts: Japanese (kana/cjk), Korean (hangul), Chinese (cjk), English."""
    counts: Dict[str, int] = {
        "kana": 0,
        "cjk": 0,
        "hangul": 0,
        "english": 0,
        "digits": 0,
    }
    for ch in text:
        code = ord(ch)
        if (0x3041 <= code <= 0x3096) or (0x30A1 <= code <= 0x30FA) or (0xFF66 <= code <= 0xFF9D):
            counts["kana"] += 1
        elif (0xAC00 <= code <= 0xD7A3) or (0x1100 <= code <= 0x11FF) or (0x3131 <= code <= 0x318E):
            counts["hangul"] += 1
        elif (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF):
            counts["cjk"] += 1
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            counts["english"] += 1
        elif ch.isdigit():
            counts["digits"] += 1
    return counts


def has_interior_text_strokes(
    crop: Image.Image,
    bbox_in_crop: Optional[Tuple[int, int, int, int]] = None,
    clipped_edges: Tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> bool:
    """Return True only if the interior of the crop contains stroke-like contrast.

    Prevents VisionEncoderDecoder OCR models (like manga-ocr) from hallucinating text on
    solid dark character silhouettes, blank panels, or flat false-positive detections,
    while allowing cut-off text hugging an image-clipped edge (e.g. split webtoon bubbles).
    """
    gray = np.array(crop.convert("L"), dtype=np.float32)
    if bbox_in_crop is not None:
        bx1, by1, bx2, by2 = bbox_in_crop
        bx1 = max(0, min(gray.shape[1] - 1, int(bx1)))
        by1 = max(0, min(gray.shape[0] - 1, int(by1)))
        bx2 = max(bx1 + 1, min(gray.shape[1], int(bx2)))
        by2 = max(by1 + 1, min(gray.shape[0], int(by2)))
        gray = gray[by1:by2, bx1:bx2]

    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return False

    clip_l, clip_t, clip_r, clip_b = clipped_edges
    any_clip = clip_l or clip_t or clip_r or clip_b

    yy, xx = np.ogrid[:h, :w]
    if clip_l and not clip_r:
        cx, rx = 0.0, max(float(w), 1.0)
    elif clip_r and not clip_l:
        cx, rx = float(w - 1), max(float(w), 1.0)
    else:
        cx, rx = (w - 1) / 2.0, max(w / 2.0, 1.0)

    if clip_t and not clip_b:
        cy, ry = 0.0, max(float(h), 1.0)
    elif clip_b and not clip_t:
        cy, ry = float(h - 1), max(float(h), 1.0)
    else:
        cy, ry = (h - 1) / 2.0, max(h / 2.0, 1.0)

    norm_r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    # Focus on interior to ignore outer bubble borders / speed-lines while reaching clipped image edges
    radius = 0.80 if any_clip else (0.76 if bbox_in_crop is not None else 0.72)
    inner_mask = norm_r2 <= (radius**2)
    if np.count_nonzero(inner_mask) < 24:
        inner_mask = np.ones((h, w), dtype=bool)

    pixels = gray[inner_mask]
    p2, p98 = np.percentile(pixels, [2.0, 98.0])
    if (p98 - p2) < 42.0:
        return False

    median_val = float(np.median(pixels))
    stroke_pixels = int(np.count_nonzero(np.abs(pixels - median_val) >= 30.0))
    stroke_ratio = stroke_pixels / float(pixels.size)
    return stroke_pixels >= 12 and stroke_ratio >= 0.008


def normalize_english_comic_text(text: str) -> str:
    """Normalize ALL-CAPS Western comic dialogue to natural sentence case for better MT quality."""
    cleaned = re.sub(r"-\s+", "", text.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ""

    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return cleaned

    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    if upper_ratio < 0.72:
        return cleaned

    lowered = cleaned.lower()

    chars = list(lowered)
    cap_next = True
    for i, ch in enumerate(chars):
        if cap_next and ch.isalpha():
            chars[i] = ch.upper()
            cap_next = False
        elif ch in ".!?":
            cap_next = True
    sentence = "".join(chars)

    sentence = re.sub(r"\bi(?=(?:'[a-z]+|\b))", "I", sentence)

    def _restore_token(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.upper() in _PRESERVED_UPPER:
            return word.upper()
        return word

    sentence = re.sub(r"\b[A-Za-z]{2,4}\b", _restore_token, sentence)
    return sentence


@dataclass
class _CropMeta:
    crop: Image.Image
    origin_x: int
    origin_y: int
    scale: float
    bbox_in_crop: Optional[Tuple[int, int, int, int]] = None
    clipped_edges: Tuple[bool, bool, bool, bool] = (False, False, False, False)


def _prepare_bubble_crop_with_meta(image: Image.Image, bbox: List[int]) -> _CropMeta:
    """Crop speech bubble with generous padding (protects tight YOLO boxes) and track exact page mapping."""
    img_w, img_h = image.size
    x1, y1, x2, y2 = bbox
    pad = 10
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(img_w, x2 + pad)
    cy2 = min(img_h, y2 + pad)

    crop = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    w, h = crop.size
    scale = 1.0
    if min(w, h) < 56 and max(w, h) > 0:
        scale = 2.0
        crop = crop.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
    bx1 = max(0, min(crop.width - 1, int(round((x1 - cx1) * scale))))
    by1 = max(0, min(crop.height - 1, int(round((y1 - cy1) * scale))))
    bx2 = max(bx1 + 1, min(crop.width, int(round((x2 - cx1) * scale))))
    by2 = max(by1 + 1, min(crop.height, int(round((y2 - cy1) * scale))))
    clipped_edges = (x1 <= 2, y1 <= 2, x2 >= img_w - 2, y2 >= img_h - 2)
    return _CropMeta(
        crop=crop,
        origin_x=cx1,
        origin_y=cy1,
        scale=scale,
        bbox_in_crop=(bx1, by1, bx2, by2),
        clipped_edges=clipped_edges,
    )


def _prepare_bubble_crop(image: Image.Image, bbox: List[int]) -> Image.Image:
    """Crop speech bubble with generous padding and upscale tiny crops."""
    return _prepare_bubble_crop_with_meta(image, bbox).crop


def _is_dark_crop(crop: Image.Image) -> bool:
    """Return True if the bubble crop has a dark OR glowing colored background with bright white text."""
    arr = np.array(crop.convert("RGB"))
    gray = np.array(crop.convert("L"))
    if float(np.median(gray)) < 118.0:
        return True
    # Catch glowing colored Manhwa system windows (bright cyan/blue/red/green with white text):
    # min(R,G,B) is low on saturated backgrounds while white text has high min(R,G,B) (>200).
    min_rgb = np.min(arr, axis=2)
    med_min = float(np.median(min_rgb))
    p98_min = float(np.percentile(min_rgb, 98.0))
    return bool(med_min < 105.0 and (p98_min - med_min) >= 85.0)


def _is_colored_white_text_crop(crop: Image.Image) -> bool:
    """Return True if crop looks like white text on a saturated colored background (e.g. blue system window)."""
    arr = np.array(crop.convert("RGB"))
    min_rgb = np.min(arr, axis=2)
    max_rgb = np.max(arr, axis=2)
    med_sat_diff = float(np.median(max_rgb.astype(np.int16) - min_rgb.astype(np.int16)))
    med_min = float(np.median(min_rgb))
    p98_min = float(np.percentile(min_rgb, 98.0))
    return bool(med_sat_diff >= 45.0 and med_min < 115.0 and (p98_min - med_min) >= 85.0)


def _extract_white_text_image(crop: Image.Image) -> Image.Image:
    """Turn white text on ANY colored/dark background into crisp black text on pure white via 255 - min(R,G,B)."""
    arr = np.array(crop.convert("RGB"))
    inv_min = (255 - np.min(arr, axis=2)).astype(np.uint8)
    rgb = np.stack([inv_min, inv_min, inv_min], axis=2)
    return ImageOps.autocontrast(Image.fromarray(rgb), cutoff=1)


def _boxes_to_page_coords(
    h_boxes: Sequence[Sequence[int]],
    f_boxes: Sequence[Any],
    meta: _CropMeta,
    img_w: int,
    img_h: int,
) -> List[List[int]]:
    """Map CRAFT crop-local text boxes back into page-space [x1, y1, x2, y2] coordinates."""
    page_boxes: List[List[int]] = []
    inv_s = 1.0 / max(meta.scale, 1e-6)

    for box in h_boxes:
        if len(box) < 4:
            continue
        lx1, lx2, ly1, ly2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        px1 = max(0, min(img_w - 1, int(round(meta.origin_x + lx1 * inv_s))))
        py1 = max(0, min(img_h - 1, int(round(meta.origin_y + ly1 * inv_s))))
        px2 = max(px1 + 1, min(img_w, int(round(meta.origin_x + lx2 * inv_s))))
        py2 = max(py1 + 1, min(img_h, int(round(meta.origin_y + ly2 * inv_s))))
        if (px2 - px1) >= 4 and (py2 - py1) >= 4:
            page_boxes.append([px1, py1, px2, py2])

    for quad in f_boxes:
        try:
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            px1 = max(0, min(img_w - 1, int(round(meta.origin_x + min(xs) * inv_s))))
            py1 = max(0, min(img_h - 1, int(round(meta.origin_y + min(ys) * inv_s))))
            px2 = max(px1 + 1, min(img_w, int(round(meta.origin_x + max(xs) * inv_s))))
            py2 = max(py1 + 1, min(img_h, int(round(meta.origin_y + max(ys) * inv_s))))
            if (px2 - px1) >= 4 and (py2 - py1) >= 4:
                page_boxes.append([px1, py1, px2, py2])
        except Exception:
            continue

    return page_boxes


def _rect_inter_area(a: Sequence[int], b: Sequence[int]) -> int:
    ix1 = max(int(a[0]), int(b[0]))
    iy1 = max(int(a[1]), int(b[1]))
    ix2 = min(int(a[2]), int(b[2]))
    iy2 = min(int(a[3]), int(b[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _norm_box_center_dist(px: float, py: float, box: Sequence[int]) -> float:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    rx = max((x2 - x1) * 0.5, 1.0)
    ry = max((y2 - y1) * 0.5, 1.0)
    dx = (px - cx) / rx
    dy = (py - cy) / ry
    return float((dx * dx + dy * dy) ** 0.5)


def _belongs_to_sibling_bubble(
    page_box: Sequence[int],
    own_bbox: Sequence[int],
    sibling_bboxes: Sequence[Sequence[int]],
    crop_edge_clipped: bool = False,
) -> bool:
    """Return True if a CRAFT text box detected in own_bbox's padded crop belongs to an overlapping sibling."""
    if not sibling_bboxes:
        return False
    tx1, ty1, tx2, ty2 = int(page_box[0]), int(page_box[1]), int(page_box[2]), int(page_box[3])
    tcx = (tx1 + tx2) * 0.5
    tcy = (ty1 + ty2) * 0.5
    ox1, oy1, ox2, oy2 = int(own_bbox[0]), int(own_bbox[1]), int(own_bbox[2]), int(own_bbox[3])

    own_center_inside = (ox1 <= tcx <= ox2) and (oy1 <= tcy <= oy2)
    own_inter = _rect_inter_area(page_box, own_bbox)
    own_dist = _norm_box_center_dist(tcx, tcy, own_bbox)
    near_own_border = (
        crop_edge_clipped
        or tx1 <= ox1 + 6
        or ty1 <= oy1 + 6
        or tx2 >= ox2 - 6
        or ty2 >= oy2 - 6
    )

    for sb in sibling_bboxes:
        sx1, sy1, sx2, sy2 = int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3])
        if not ((sx1 <= tcx <= sx2) and (sy1 <= tcy <= sy2)):
            continue
        if not own_center_inside:
            return True
        sib_inter = _rect_inter_area(page_box, sb)
        sib_dist = _norm_box_center_dist(tcx, tcy, sb)
        if near_own_border and sib_inter >= own_inter and sib_dist < own_dist * 0.85:
            return True
    return False


def _filter_sibling_craft_boxes(
    h_boxes: List[List[int]],
    f_boxes: List[Any],
    meta: _CropMeta,
    own_bbox: Optional[Sequence[int]],
    sibling_bboxes: Optional[Sequence[Sequence[int]]],
    img_w: int,
    img_h: int,
) -> Tuple[List[List[int]], List[Any]]:
    """Drop CRAFT text boxes bled from overlapping sibling bubbles to protect OCR text and inpainting."""
    if not own_bbox or not sibling_bboxes or (not h_boxes and not f_boxes):
        return h_boxes, f_boxes

    pad = 14
    ox1, oy1, ox2, oy2 = int(own_bbox[0]), int(own_bbox[1]), int(own_bbox[2]), int(own_bbox[3])
    nearby = [
        sb
        for sb in sibling_bboxes
        if (
            min(ox2, int(sb[2])) + pad > max(ox1, int(sb[0]))
            and min(oy2, int(sb[3])) + pad > max(oy1, int(sb[1]))
        )
    ]
    if not nearby:
        return h_boxes, f_boxes

    inv_s = 1.0 / max(meta.scale, 1e-6)
    cw, ch = meta.crop.size
    edge_tol = 3.0

    kept_h: List[List[int]] = []
    for box in h_boxes:
        if len(box) < 4:
            continue
        lx1, lx2, ly1, ly2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        px1 = max(0, min(img_w - 1, int(round(meta.origin_x + lx1 * inv_s))))
        py1 = max(0, min(img_h - 1, int(round(meta.origin_y + ly1 * inv_s))))
        px2 = max(px1 + 1, min(img_w, int(round(meta.origin_x + lx2 * inv_s))))
        py2 = max(py1 + 1, min(img_h, int(round(meta.origin_y + ly2 * inv_s))))
        clipped = (lx1 <= edge_tol) or (ly1 <= edge_tol) or (lx2 >= cw - edge_tol) or (ly2 >= ch - edge_tol)
        if not _belongs_to_sibling_bubble((px1, py1, px2, py2), own_bbox, nearby, crop_edge_clipped=clipped):
            kept_h.append(box)

    kept_f: List[Any] = []
    for quad in f_boxes:
        try:
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            lx1, lx2, ly1, ly2 = min(xs), max(xs), min(ys), max(ys)
            px1 = max(0, min(img_w - 1, int(round(meta.origin_x + lx1 * inv_s))))
            py1 = max(0, min(img_h - 1, int(round(meta.origin_y + ly1 * inv_s))))
            px2 = max(px1 + 1, min(img_w, int(round(meta.origin_x + lx2 * inv_s))))
            py2 = max(py1 + 1, min(img_h, int(round(meta.origin_y + ly2 * inv_s))))
            clipped = (lx1 <= edge_tol) or (ly1 <= edge_tol) or (lx2 >= cw - edge_tol) or (ly2 >= ch - edge_tol)
            if not _belongs_to_sibling_bubble((px1, py1, px2, py2), own_bbox, nearby, crop_edge_clipped=clipped):
                kept_f.append(quad)
        except Exception:
            kept_f.append(quad)

    return kept_h, kept_f


def _is_accepted_easyocr_line(text: str, conf: float) -> bool:
    """Accept standard lines (conf >= 0.15) plus long Hangul/CJK lines (conf >= 0.08).

    Mixed Hangul+Hanja lines (common in Korean Manhwa system windows, e.g. 궁극기(窮極技))
    lower EasyOCR's product-of-char confidence to ~0.09-0.16 even when all Hangul is accurate.
    """
    if not text:
        return False
    if conf >= 0.15:
        return True
    if conf >= 0.08 and len(text) >= 6:
        counts = analyze_text_script(text)
        if counts["hangul"] >= 4 or counts["cjk"] >= 4:
            return True
    return False


def _sort_easyocr_lines(results: List[Any], is_cjk: bool = False) -> str:
    """Order EasyOCR detections top-to-bottom, left-to-right, and join cleanly."""
    items: List[Tuple[float, float, str]] = []
    for entry in results:
        if len(entry) < 3:
            continue
        quad, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
        if not _is_accepted_easyocr_line(text, conf):
            continue
        xs = [pt[0] for pt in quad]
        ys = [pt[1] for pt in quad]
        y_center = sum(ys) / len(ys)
        x_center = sum(xs) / len(xs)
        line_h = max(ys) - min(ys)
        y_bucket = round(y_center / max(line_h * 0.65, 8.0))
        items.append((y_bucket, x_center, text))

    if not items:
        return ""

    items.sort(key=lambda t: (t[0], t[1]))
    parts = [t[2] for t in items]
    if is_cjk:
        return "".join(parts).strip()
    return " ".join(parts).strip()


def _box_dims(h_boxes: Sequence[Sequence[int]], f_boxes: Sequence[Any]) -> List[Tuple[float, float]]:
    dims: List[Tuple[float, float]] = []
    for box in h_boxes:
        if len(box) >= 4:
            bw = max(1.0, float(box[1] - box[0]))
            bh = max(1.0, float(box[3] - box[2]))
            dims.append((bw, bh))
    for quad in f_boxes:
        try:
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            dims.append((max(1.0, max(xs) - min(xs)), max(1.0, max(ys) - min(ys))))
        except Exception:
            continue
    return dims


def _is_vertical_bubble_layout(
    crop_size: Tuple[int, int],
    h_boxes: Sequence[Sequence[int]],
    f_boxes: Sequence[Any],
) -> bool:
    """Return True if detected text geometry looks like vertical Japanese manga columns."""
    cw, ch = crop_size
    dims = _box_dims(h_boxes, f_boxes)
    if not dims:
        return ch > cw * 1.15

    total_area = sum(bw * bh for bw, bh in dims)
    vert_area = sum(bw * bh for bw, bh in dims if bh > bw * 1.30)
    if total_area > 0 and (vert_area / total_area) >= 0.35:
        return True

    if ch > cw * 1.18:
        wide_area = sum(bw * bh for bw, bh in dims if bw > bh * 1.65)
        if total_area > 0 and (wide_area / total_area) < 0.30:
            return True
    return False


def _slice_vertical_boxes_for_probe(
    h_boxes: Sequence[Sequence[int]],
    img_h: int,
) -> List[List[int]]:
    """Slice tall vertical column boxes into upright character cells for horizontal CRNN probing."""
    sliced: List[List[int]] = []
    for box in h_boxes:
        x1, x2, y1, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        if bh > bw * 1.45:
            step = max(14, int(round(bw * 1.10)))
            y = y1
            while y < y2:
                cy2 = min(img_h, min(y2, y + step))
                cy1 = max(0, cy2 - step)
                if (cy2 - cy1) >= 10:
                    sliced.append([x1, x2, cy1, cy2])
                if cy2 >= y2:
                    break
                y += max(10, int(round(step * 0.85)))
        else:
            sliced.append([x1, x2, y1, y2])
    return sliced


@dataclass
class _ProbeBubble:
    bubble_idx: int
    bubble: BubbleResult
    meta: _CropMeta
    is_dark: bool
    img_grey: Optional[np.ndarray] = None
    h_boxes: List[List[int]] = field(default_factory=list)
    f_boxes: List[Any] = field(default_factory=list)
    vertical: bool = False
    probe_h_boxes: List[List[int]] = field(default_factory=list)


@dataclass
class _CandidateEval:
    lang: str  # "ko" | "ja" | "zh" | "en"
    score: float
    weighted_conf: float
    total_text: str
    counts: Dict[str, int]
    per_bubble_text: Dict[int, str]
    per_bubble_conf: Dict[int, Optional[float]] = field(default_factory=dict)
    pure_english_signal: bool = False


def _compute_easyocr_confidence(results: List[Any]) -> Optional[float]:
    """Return area-weighted mean confidence (0..1) across accepted EasyOCR lines."""
    conf_area_sum = 0.0
    area_sum = 0.0
    for entry in results:
        if len(entry) < 3:
            continue
        quad, seg_text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
        if not _is_accepted_easyocr_line(seg_text, conf):
            continue
        if not any(ch.isalnum() for ch in seg_text):
            continue
        area = _quad_area(quad)
        conf_area_sum += conf * area
        area_sum += area
    if area_sum <= 0.0:
        return None
    return round(max(0.0, min(1.0, conf_area_sum / area_sum)), 4)


def _quad_area(quad: Any) -> float:
    try:
        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
        return max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    except Exception:
        return 100.0


def _score_candidate(
    lang: str,
    per_bubble_raw: Dict[int, List[Any]],
    total_detected_area: float = 0.0,
) -> _CandidateEval:
    """Compute a script-consistent, box-coverage-weighted score strictly among {ko, ja, zh, en}."""
    is_cjk = lang in {"ja", "zh"}
    per_bubble_text: Dict[int, str] = {}
    per_bubble_conf: Dict[int, Optional[float]] = {}
    valid_conf_area_sum = 0.0
    valid_area_sum = 0.0
    observed_area_sum = 0.0
    all_texts: List[str] = []

    for b_idx, results in per_bubble_raw.items():
        text = _sort_easyocr_lines(results, is_cjk=is_cjk)
        per_bubble_text[b_idx] = text
        per_bubble_conf[b_idx] = _compute_easyocr_confidence(results)
        if text:
            all_texts.append(text)
        for entry in results:
            if len(entry) < 3:
                continue
            quad, seg_text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            area = _quad_area(quad)
            observed_area_sum += area
            if not _is_accepted_easyocr_line(seg_text, conf):
                continue
            if not any(ch.isalnum() for ch in seg_text):
                continue
            valid_conf_area_sum += conf * area
            valid_area_sum += area

    joined = " ".join(all_texts).strip()
    denom_area = max(total_detected_area, observed_area_sum, valid_area_sum, 1.0)
    weighted_conf = (valid_conf_area_sum / denom_area) if valid_area_sum > 0 else 0.0
    counts = analyze_text_script(joined)
    total_alpha = counts["kana"] + counts["cjk"] + counts["hangul"] + counts["english"]

    if total_alpha == 0 or weighted_conf <= 0.0:
        return _CandidateEval(
            lang=lang,
            score=0.0,
            weighted_conf=weighted_conf,
            total_text=joined,
            counts=counts,
            per_bubble_text=per_bubble_text,
            per_bubble_conf=per_bubble_conf,
        )

    pure_english_signal = (
        counts["hangul"] == 0
        and counts["kana"] == 0
        and counts["cjk"] == 0
        and counts["english"] >= 3
        and weighted_conf >= 0.55
    )

    score = 0.0
    if lang == "ko":
        hangul = counts["hangul"]
        if hangul > 0:
            ratio = hangul / float(total_alpha)
            len_f = min(1.0, (hangul + 1.0) / 3.0)
            score = weighted_conf * (0.65 + 0.35 * ratio) * len_f
            if hangul >= 3 and weighted_conf >= 0.60:
                score += 0.08
    elif lang == "ja":
        jp = counts["kana"] + counts["cjk"]
        if jp > 0:
            ratio = jp / float(total_alpha)
            len_f = min(1.0, (jp + 1.0) / 3.0)
            score = weighted_conf * (0.65 + 0.35 * ratio) * len_f
            if counts["kana"] >= 2 and weighted_conf >= 0.25:
                score += 0.18
            elif counts["kana"] >= 1 and weighted_conf >= 0.32:
                score += 0.08
    elif lang == "zh":
        cjk = counts["cjk"]
        if cjk > 0:
            ratio = cjk / float(total_alpha)
            len_f = min(1.0, (cjk + 1.0) / 3.0)
            score = weighted_conf * (0.65 + 0.35 * ratio) * len_f
    elif lang == "en":
        english = counts["english"]
        if english > 0:
            digits = counts["digits"]
            non_alpha_noise = digits / float(max(english + digits, 1))
            words = [w for w in re.findall(r"[A-Za-z]+", joined) if len(w) >= 2]
            coherence = 1.0 if len(words) >= 1 else 0.45
            noise_penalty = max(0.35, 1.0 - 0.65 * non_alpha_noise)
            len_f = min(1.0, english / 4.0)
            score = weighted_conf * coherence * noise_penalty * len_f

    return _CandidateEval(
        lang=lang,
        score=round(score, 4),
        weighted_conf=round(weighted_conf, 4),
        total_text=joined,
        counts=counts,
        per_bubble_text=per_bubble_text,
        per_bubble_conf=per_bubble_conf,
        pure_english_signal=pure_english_signal,
    )


class OCRService:
    """Lazy-initialized OCR engine supporting Japanese, Korean, Chinese, English, and Auto (KO/JA/ZH/EN)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._manga_ocr: Any = None
        self._easyocr_detector: Any = None
        self._easyocr_recognizers: Dict[str, Any] = {}
        self._recognizer_fail_until: Dict[str, float] = {}
        self._use_gpu: bool | None = None

    def _detect_gpu(self) -> bool:
        if self._use_gpu is None:
            try:
                import torch

                self._use_gpu = bool(torch.cuda.is_available())
            except Exception:
                self._use_gpu = False
        return self._use_gpu

    def _get_manga_ocr(self) -> Any:
        with self._lock:
            if self._manga_ocr is None:
                from manga_ocr import MangaOcr

                self._manga_ocr = MangaOcr()
            return self._manga_ocr

    def _get_easyocr_detector(self) -> Any:
        """Load ONE shared CRAFT text detector reused across Korean, English, Japanese, and Chinese."""
        with self._lock:
            if self._easyocr_detector is None:
                import easyocr

                self._easyocr_detector = easyocr.Reader(
                    ["en"],
                    gpu=self._detect_gpu(),
                    detector=True,
                    recognizer=False,
                    verbose=False,
                )
            return self._easyocr_detector

    def _get_easyocr_recognizer(self, lang: str) -> Optional[Any]:
        """Load a lightweight recognizer-only EasyOCR model (no duplicate CRAFT detector)."""
        langs = _RECOGNIZER_LANGS.get(lang)
        if not langs:
            return None

        now = time.monotonic()
        with self._lock:
            reader = self._easyocr_recognizers.get(lang)
            if reader is not None:
                return reader
            if now < self._recognizer_fail_until.get(lang, 0.0):
                return None

            try:
                import easyocr

                reader = easyocr.Reader(
                    list(langs),
                    gpu=self._detect_gpu(),
                    detector=False,
                    recognizer=True,
                    verbose=False,
                )
                self._easyocr_recognizers[lang] = reader
                return reader
            except Exception as exc:
                LOGGER.warning("EasyOCR recognizer '%s' unavailable: %s", lang, exc)
                self._recognizer_fail_until[lang] = time.monotonic() + 30.0
                return None

    def _detect_text_boxes(
        self,
        crop: Image.Image,
        is_dark: bool,
    ) -> Tuple[np.ndarray, List[List[int]], List[Any]]:
        """Run shared CRAFT detection once on a crop (handles dark & glowing colored white-text bubbles)."""
        from easyocr.utils import reformat_input

        detector = self._get_easyocr_detector()

        if _is_colored_white_text_crop(crop):
            # Glowing blue/red/purple/green system windows with white text -> crisp black-on-white!
            primary_img = _extract_white_text_image(crop)
        elif is_dark:
            primary_img = ImageOps.autocontrast(ImageOps.invert(crop), cutoff=1)
        else:
            primary_img = ImageOps.autocontrast(crop, cutoff=1)

        img, img_grey = reformat_input(np.array(primary_img))
        h_agg, f_agg = detector.detect(img, reformat=False)
        h_boxes, f_boxes = list(h_agg[0]), list(f_agg[0])

        if not h_boxes and not f_boxes:
            alt_img = (
                ImageOps.autocontrast(crop, cutoff=1)
                if is_dark
                else ImageOps.autocontrast(ImageOps.invert(crop), cutoff=1)
            )
            alt_arr, alt_grey = reformat_input(np.array(alt_img))
            ah_agg, af_agg = detector.detect(alt_arr, reformat=False)
            if ah_agg[0] or af_agg[0]:
                img_grey = alt_grey
                h_boxes, f_boxes = list(ah_agg[0]), list(af_agg[0])

        return img_grey, h_boxes, f_boxes

    def _recognize_boxes(
        self,
        lang: str,
        img_grey: np.ndarray,
        h_boxes: List[List[int]],
        f_boxes: List[Any],
    ) -> List[Any]:
        if not h_boxes and not f_boxes:
            return []
        recog = self._get_easyocr_recognizer(lang)
        if recog is None:
            return []
        try:
            return recog.recognize(
                img_grey,
                horizontal_list=h_boxes,
                free_list=f_boxes,
                detail=1,
                paragraph=False,
                reformat=False,
            )
        except Exception as exc:
            LOGGER.warning("EasyOCR recognize failed for '%s': %s", lang, exc)
            return []

    def _run_manga_ocr_crop(self, crop: Image.Image, is_dark: bool) -> str:
        try:
            engine = self._get_manga_ocr()
        except Exception as exc:
            LOGGER.warning("manga-ocr unavailable: %s", exc)
            return ""
        if _is_colored_white_text_crop(crop):
            primary = _extract_white_text_image(crop)
        else:
            primary = ImageOps.invert(crop) if is_dark else crop
        raw_text = str(engine(primary) or "").strip()
        if not is_meaningful_text(raw_text) and is_dark:
            raw_text = str(engine(crop) or "").strip()
        return raw_text

    def _run_easyocr_crop_with_boxes(
        self,
        meta: _CropMeta,
        lang: str,
        img_w: int,
        img_h: int,
        own_bbox: Optional[Sequence[int]] = None,
        sibling_bboxes: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[str, List[List[int]], Optional[float]]:
        """Run shared CRAFT + EasyOCR recognizer on a single crop, returning (raw_text, page_ocr_boxes, ocr_conf)."""
        crop = meta.crop
        is_dark = _is_dark_crop(crop)
        is_cjk = lang in {"ja", "zh"}
        img_grey, h_boxes, f_boxes = self._detect_text_boxes(crop, is_dark=is_dark)
        h_boxes, f_boxes = _filter_sibling_craft_boxes(
            h_boxes, f_boxes, meta, own_bbox, sibling_bboxes, img_w, img_h
        )
        results = self._recognize_boxes(lang, img_grey, h_boxes, f_boxes)
        raw_text = _sort_easyocr_lines(results, is_cjk=is_cjk)
        ocr_conf = _compute_easyocr_confidence(results)
        used_h, used_f = h_boxes, f_boxes

        # Fallback retry on opposite polarity / white-text extraction if OCR returned empty
        if not is_meaningful_text(raw_text):
            from easyocr.utils import reformat_input

            detector = self._get_easyocr_detector()
            fallbacks = [
                ImageOps.autocontrast(crop if is_dark else ImageOps.invert(crop), cutoff=1),
                _extract_white_text_image(crop),
            ]
            for alt_img in fallbacks:
                alt_arr, alt_grey = reformat_input(np.array(alt_img))
                ah_agg, af_agg = detector.detect(alt_arr, reformat=False)
                ah, af = list(ah_agg[0]), list(af_agg[0])
                ah, af = _filter_sibling_craft_boxes(
                    ah, af, meta, own_bbox, sibling_bboxes, img_w, img_h
                )
                alt_results = self._recognize_boxes(lang, alt_grey, ah, af)
                alt_text = _sort_easyocr_lines(alt_results, is_cjk=is_cjk)
                if is_meaningful_text(alt_text):
                    raw_text = alt_text
                    ocr_conf = _compute_easyocr_confidence(alt_results)
                    used_h, used_f = ah, af
                    break

        page_boxes = _boxes_to_page_coords(used_h, used_f, meta, img_w, img_h)
        return raw_text, page_boxes, ocr_conf

    def extract_text(self, crop: Image.Image, source_lang: str) -> Tuple[str, str]:
        """Run OCR on a single bubble crop for an explicit language ('ja', 'ko', 'zh', or 'en')."""
        if not has_interior_text_strokes(crop):
            return "", ""

        is_dark = _is_dark_crop(crop)

        if source_lang == "ja":
            raw_text = self._run_manga_ocr_crop(crop, is_dark=is_dark)
            return raw_text, raw_text

        recog_lang = source_lang if source_lang in {"ko", "zh", "en"} else "en"
        if recog_lang == "en" and self._get_easyocr_recognizer("en") is None:
            if self._get_easyocr_recognizer("ko") is not None:
                recog_lang = "ko"

        meta = _CropMeta(crop=crop, origin_x=0, origin_y=0, scale=1.0)
        raw_text, _, _ = self._run_easyocr_crop_with_boxes(meta, lang=recog_lang, img_w=crop.width, img_h=crop.height)
        normalized = normalize_english_comic_text(raw_text) if source_lang == "en" else raw_text
        return raw_text, normalized

    def _eval_lang_on_probes(
        self,
        lang: str,
        probes: List[_ProbeBubble],
        use_vertical_slices: bool = False,
    ) -> Optional[_CandidateEval]:
        if self._get_easyocr_recognizer(lang) is None:
            return None
        per_bubble_raw: Dict[int, List[Any]] = {}
        total_area = 0.0
        for p in probes:
            if p.img_grey is None:
                per_bubble_raw[p.bubble_idx] = []
                continue
            boxes = p.probe_h_boxes if (use_vertical_slices and p.vertical and p.probe_h_boxes) else p.h_boxes
            f_boxes = [] if (use_vertical_slices and p.vertical and p.probe_h_boxes) else p.f_boxes
            for bw, bh in _box_dims(boxes, f_boxes):
                total_area += bw * bh
            per_bubble_raw[p.bubble_idx] = self._recognize_boxes(lang, p.img_grey, boxes, f_boxes)
        return _score_candidate(lang, per_bubble_raw, total_detected_area=total_area)

    def _detect_page_language_ko_ja_zh_en(
        self,
        bubbles: List[BubbleResult],
        crop_metas: Dict[int, _CropMeta],
        img_w: int,
        img_h: int,
        extra_sibling_bboxes: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[str, str, Dict[int, str], Dict[int, List[List[int]]], Dict[int, Optional[float]]]:
        """Auto-detect whether the page is Korean ('ko'), Japanese ('ja'), Chinese ('zh'), or English ('en').

        Returns:
            (detected_lang, ocr_engine_key, cached_raw_texts, cached_page_boxes, cached_ocr_confs)
        """
        if not crop_metas:
            return "en", "en", {}, {}, {}

        ranked_indices = sorted(
            crop_metas.keys(),
            key=lambda idx: (
                (bubbles[idx].bbox[2] - bubbles[idx].bbox[0])
                * (bubbles[idx].bbox[3] - bubbles[idx].bbox[1])
                * max(0.3, bubbles[idx].confidence)
            ),
            reverse=True,
        )[:3]

        probes: List[_ProbeBubble] = []
        cached_boxes: Dict[int, List[List[int]]] = {}
        extra_list = list(extra_sibling_bboxes or [])

        for idx in ranked_indices:
            meta = crop_metas[idx]
            is_dark = _is_dark_crop(meta.crop)
            img_grey, h_boxes, f_boxes = self._detect_text_boxes(meta.crop, is_dark=is_dark)
            siblings = [b.bbox for j, b in enumerate(bubbles) if j != idx] + extra_list
            h_boxes, f_boxes = _filter_sibling_craft_boxes(
                h_boxes, f_boxes, meta, bubbles[idx].bbox, siblings, img_w, img_h
            )
            vertical = _is_vertical_bubble_layout(meta.crop.size, h_boxes, f_boxes)
            probe_h = _slice_vertical_boxes_for_probe(h_boxes, img_grey.shape[0]) if vertical else h_boxes
            cached_boxes[idx] = _boxes_to_page_coords(h_boxes, f_boxes, meta, img_w, img_h)
            probes.append(
                _ProbeBubble(
                    bubble_idx=idx,
                    bubble=bubbles[idx],
                    meta=meta,
                    is_dark=is_dark,
                    img_grey=img_grey,
                    h_boxes=h_boxes,
                    f_boxes=f_boxes,
                    vertical=vertical,
                    probe_h_boxes=probe_h,
                )
            )

        vertical_votes = sum(1 for p in probes if p.vertical)
        is_vertical_page = vertical_votes > (len(probes) / 2.0)
        any_boxes = any(p.h_boxes or p.f_boxes for p in probes)

        evals: Dict[str, _CandidateEval] = {}

        if is_vertical_page:
            ja_eval = self._eval_lang_on_probes("ja", probes, use_vertical_slices=True)
            if ja_eval is not None:
                evals["ja"] = ja_eval
                if ja_eval.counts["kana"] >= 2 and ja_eval.weighted_conf >= 0.30:
                    return "ja", "ja", {}, cached_boxes, {}

            for lang, sliced in (("zh", True), ("ko", False), ("en", False)):
                ev = self._eval_lang_on_probes(lang, probes, use_vertical_slices=sliced)
                if ev is not None:
                    evals[lang] = ev
        else:
            ko_eval = self._eval_lang_on_probes("ko", probes, use_vertical_slices=False)
            if ko_eval is not None:
                evals["ko"] = ko_eval
                ko_alpha = max(
                    ko_eval.counts["hangul"] + ko_eval.counts["english"] + ko_eval.counts["kana"] + ko_eval.counts["cjk"],
                    1,
                )
                if (
                    ko_eval.counts["hangul"] >= 3
                    or (ko_eval.counts["hangul"] >= 2 and ko_eval.counts["hangul"] / ko_alpha >= 0.40)
                ) and ko_eval.weighted_conf >= 0.55:
                    return "ko", "ko", ko_eval.per_bubble_text, cached_boxes, ko_eval.per_bubble_conf

                if ko_eval.pure_english_signal:
                    en_eval = self._eval_lang_on_probes("en", probes, use_vertical_slices=False)
                    if en_eval is not None and en_eval.score >= 0.45:
                        return "en", "en", en_eval.per_bubble_text, cached_boxes, en_eval.per_bubble_conf
                    if en_eval is None:
                        return "en", "ko", ko_eval.per_bubble_text, cached_boxes, ko_eval.per_bubble_conf
                    evals["en"] = en_eval

            for lang in ("en", "zh", "ja"):
                if lang in evals:
                    continue
                ev = self._eval_lang_on_probes(lang, probes, use_vertical_slices=False)
                if ev is not None:
                    evals[lang] = ev

        best_eval = max(evals.values(), key=lambda e: e.score) if evals else None
        ko_ev = evals.get("ko")
        has_real_hangul = bool(ko_ev and ko_ev.counts["hangul"] >= 2 and ko_ev.score >= 0.18)

        # Strict guard on manga-ocr fallback: ONLY trigger for vertical manga, zero CRAFT boxes,
        # or completely failed EasyOCR (< 0.18) when no real Korean Hangul was recognized!
        # Prevents manga-ocr from hallucinating Japanese on glowing Korean Manhwa system windows!
        allow_manga_fallback = (
            (is_vertical_page and not has_real_hangul)
            or not any_boxes
            or ((best_eval is None or best_eval.score < 0.18) and not has_real_hangul)
        )
        if allow_manga_fallback:
            manga_texts: Dict[int, str] = {}
            combined_manga = []
            for p in probes:
                txt = self._run_manga_ocr_crop(p.meta.crop, is_dark=p.is_dark)
                manga_texts[p.bubble_idx] = txt
                if txt:
                    combined_manga.append(txt)
            joined_manga = " ".join(combined_manga).strip()
            m_counts = analyze_text_script(joined_manga)
            non_ja_best = max((e.score for k, e in evals.items() if k != "ja"), default=0.0)
            if (m_counts["kana"] >= 1 or (is_vertical_page and m_counts["cjk"] >= 2)) and non_ja_best < 0.40:
                return "ja", "ja", manga_texts, cached_boxes, {}

        if (best_eval is None or best_eval.score < 0.30) and ko_ev is not None and ko_ev.pure_english_signal:
            return "en", "ko", ko_ev.per_bubble_text, cached_boxes, ko_ev.per_bubble_conf

        if best_eval is not None and best_eval.score > 0.0:
            if best_eval.lang == "ja":
                return "ja", "ja", {}, cached_boxes, {}
            return best_eval.lang, best_eval.lang, best_eval.per_bubble_text, cached_boxes, best_eval.per_bubble_conf

        fallback_engine = "en" if self._get_easyocr_recognizer("en") is not None else "ko"
        return "en", fallback_engine, {}, cached_boxes, {}

    def process_bubbles(
        self,
        image: Image.Image,
        bubbles: List[BubbleResult],
        source_lang: str = "auto",
        extra_sibling_bboxes: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[float, Optional[str]]:
        """Populate ocr_text, normalized_text, ocr_boxes, and skipped flags in-place.

        Returns:
            (ocr_ms, detected_source_lang) where detected_source_lang is 'ko', 'ja', 'zh', or 'en'.
        """
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        extra_list = list(extra_sibling_bboxes or [])

        if source_lang != "auto":
            for idx, bubble in enumerate(bubbles):
                meta = _prepare_bubble_crop_with_meta(rgb, bubble.bbox)
                if not has_interior_text_strokes(
                    meta.crop,
                    bbox_in_crop=meta.bbox_in_crop,
                    clipped_edges=meta.clipped_edges,
                ):
                    bubble.ocr_text = ""
                    bubble.normalized_text = ""
                    bubble.ocr_boxes = []
                    bubble.ocr_confidence = None
                    bubble.skipped = True
                    bubble.skip_reason = "empty_or_non_alphanumeric_ocr"
                    continue

                if source_lang == "ja":
                    raw_text = self._run_manga_ocr_crop(meta.crop, is_dark=_is_dark_crop(meta.crop))
                    normalized = raw_text
                    page_boxes: List[List[int]] = []
                    ocr_conf: Optional[float] = None
                else:
                    recog_lang = source_lang if source_lang in {"ko", "zh", "en"} else "en"
                    if recog_lang == "en" and self._get_easyocr_recognizer("en") is None:
                        if self._get_easyocr_recognizer("ko") is not None:
                            recog_lang = "ko"
                    siblings = [b.bbox for j, b in enumerate(bubbles) if j != idx] + extra_list
                    raw_text, page_boxes, ocr_conf = self._run_easyocr_crop_with_boxes(
                        meta,
                        recog_lang,
                        img_w,
                        img_h,
                        own_bbox=bubble.bbox,
                        sibling_bboxes=siblings,
                    )
                    normalized = normalize_english_comic_text(raw_text) if source_lang == "en" else raw_text

                bubble.ocr_text = raw_text
                bubble.normalized_text = normalized
                bubble.ocr_boxes = page_boxes
                bubble.ocr_confidence = ocr_conf

                if not is_meaningful_text(normalized):
                    bubble.skipped = True
                    bubble.skip_reason = "empty_or_non_alphanumeric_ocr"
                else:
                    bubble.skipped = False
                    bubble.skip_reason = None

            return round((time.perf_counter() - t0) * 1000.0, 2), source_lang

        # Auto-detect mode (strictly decides Korean vs Japanese vs Chinese vs English)
        crop_metas: Dict[int, _CropMeta] = {}
        for idx, bubble in enumerate(bubbles):
            meta = _prepare_bubble_crop_with_meta(rgb, bubble.bbox)
            if has_interior_text_strokes(
                meta.crop,
                bbox_in_crop=meta.bbox_in_crop,
                clipped_edges=meta.clipped_edges,
            ):
                crop_metas[idx] = meta
            else:
                bubble.ocr_text = ""
                bubble.normalized_text = ""
                bubble.ocr_boxes = []
                bubble.ocr_confidence = None
                bubble.skipped = True
                bubble.skip_reason = "empty_or_non_alphanumeric_ocr"

        if not crop_metas:
            return round((time.perf_counter() - t0) * 1000.0, 2), None

        detected_lang, engine_key, cached_texts, cached_boxes, cached_confs = self._detect_page_language_ko_ja_zh_en(
            bubbles, crop_metas, img_w, img_h, extra_sibling_bboxes=extra_list
        )

        for idx, meta in crop_metas.items():
            bubble = bubbles[idx]
            if idx in cached_texts and is_meaningful_text(cached_texts[idx]):
                raw_text = cached_texts[idx]
                keep_ja_boxes = _is_dark_crop(meta.crop) or _is_colored_white_text_crop(meta.crop)
                page_boxes = cached_boxes.get(idx, []) if (engine_key != "ja" or keep_ja_boxes) else []
                ocr_conf = cached_confs.get(idx)
            elif engine_key == "ja":
                is_dark_ja = _is_dark_crop(meta.crop)
                raw_text = self._run_manga_ocr_crop(meta.crop, is_dark=is_dark_ja)
                # For light Japanese manga bubbles, match explicit 'ja' mode (empty ocr_boxes) so
                # full-interior inpainting also removes small vertical furigana missed by CRAFT probes.
                keep_ja_boxes = is_dark_ja or _is_colored_white_text_crop(meta.crop)
                page_boxes = cached_boxes.get(idx, []) if keep_ja_boxes else []
                ocr_conf = None
            else:
                siblings = [b.bbox for j, b in enumerate(bubbles) if j != idx] + extra_list
                raw_text, page_boxes, ocr_conf = self._run_easyocr_crop_with_boxes(
                    meta,
                    engine_key,
                    img_w,
                    img_h,
                    own_bbox=bubble.bbox,
                    sibling_bboxes=siblings,
                )

            normalized = normalize_english_comic_text(raw_text) if detected_lang == "en" else raw_text
            bubble.ocr_text = raw_text
            bubble.normalized_text = normalized
            bubble.ocr_boxes = page_boxes
            bubble.ocr_confidence = ocr_conf

            if not is_meaningful_text(normalized):
                bubble.skipped = True
                bubble.skip_reason = "empty_or_non_alphanumeric_ocr"
            else:
                bubble.skipped = False
                bubble.skip_reason = None

        return round((time.perf_counter() - t0) * 1000.0, 2), detected_lang


ocr_service = OCRService()
