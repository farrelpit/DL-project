"""Multi-Language OCR Service — Dual Adapter: manga-ocr (JP) + EasyOCR (KR/ZH/EN)."""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

from backend.schemas import BubbleResult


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


def is_meaningful_text(text: str) -> bool:
    """Return True if text contains at least one alphanumeric / CJK / Hangul character."""
    if not text:
        return False
    return any(ch.isalnum() for ch in text)


def has_interior_text_strokes(crop: Image.Image) -> bool:
    """Return True only if the inner ellipse of the crop contains stroke-like contrast.

    Prevents VisionEncoderDecoder OCR models (like manga-ocr) from hallucinating text on
    solid dark character silhouettes, blank panels, or flat false-positive detections.
    """
    gray = np.array(crop.convert("L"), dtype=np.float32)
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return False

    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = max(h / 2.0, 1.0), max(w / 2.0, 1.0)
    norm_r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    # Focus strictly on interior (radius <= 0.72) to ignore outer bubble borders / speed-lines
    inner_mask = norm_r2 <= (0.72**2)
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

    # Capitalize start of sentence and after sentence-ending punctuation
    chars = list(lowered)
    cap_next = True
    for i, ch in enumerate(chars):
        if cap_next and ch.isalpha():
            chars[i] = ch.upper()
            cap_next = False
        elif ch in ".!?":
            cap_next = True
    sentence = "".join(chars)

    # Restore standalone "I", contractions ("I'm", "I've", "I'll", "I'd"), and known acronyms
    sentence = re.sub(r"\bi(?=(?:'[a-z]+|\b))", "I", sentence)

    def _restore_token(match: re.Match[str]) -> str:
        word = match.group(0)
        if word.upper() in _PRESERVED_UPPER:
            return word.upper()
        return word

    sentence = re.sub(r"\b[A-Za-z]{2,4}\b", _restore_token, sentence)
    return sentence


def _prepare_bubble_crop(image: Image.Image, bbox: List[int]) -> Image.Image:
    """Crop speech bubble with generous padding (protects tight boxes) and upscale tiny crops."""
    img_w, img_h = image.size
    x1, y1, x2, y2 = bbox
    pad = 6
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(img_w, x2 + pad)
    cy2 = min(img_h, y2 + pad)

    crop = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    w, h = crop.size
    if min(w, h) < 56 and max(w, h) > 0:
        scale = 2
        crop = crop.resize((w * scale, h * scale), Image.Resampling.BICUBIC)
    return crop


def _is_dark_crop(crop: Image.Image) -> bool:
    """Return True if the bubble crop has a dark background (white text on black/smoky bubble)."""
    gray = np.array(crop.convert("L"))
    return bool(float(np.median(gray)) < 115.0)


def _sort_easyocr_lines(results: List[Any], is_cjk: bool = False) -> str:
    """Order EasyOCR detections top-to-bottom, left-to-right, and join cleanly."""
    items: List[Tuple[float, float, str]] = []
    for entry in results:
        if len(entry) < 3:
            continue
        quad, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text or conf < 0.15:
            continue
        xs = [pt[0] for pt in quad]
        ys = [pt[1] for pt in quad]
        y_center = sum(ys) / len(ys)
        x_center = sum(xs) / len(xs)
        line_h = max(ys) - min(ys)
        # Quantize y into row buckets proportional to character height
        y_bucket = round(y_center / max(line_h * 0.65, 8.0))
        items.append((y_bucket, x_center, text))

    if not items:
        return ""

    items.sort(key=lambda t: (t[0], t[1]))
    parts = [t[2] for t in items]
    if is_cjk:
        return "".join(parts).strip()
    return " ".join(parts).strip()


class OCRService:
    """Lazy-initialized multi-language OCR engine supporting Manga (JP), Manhwa (KR), Manhua (ZH), Comic (EN)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._manga_ocr: Any = None
        self._easyocr_readers: Dict[Tuple[str, ...], Any] = {}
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

    def _get_easyocr(self, langs: Tuple[str, ...]) -> Any:
        with self._lock:
            reader = self._easyocr_readers.get(langs)
            if reader is None:
                import easyocr

                reader = easyocr.Reader(list(langs), gpu=self._detect_gpu(), verbose=False)
                self._easyocr_readers[langs] = reader
            return reader

    def extract_text(self, crop: Image.Image, source_lang: str) -> Tuple[str, str]:
        """Run OCR on a single bubble crop; auto-inverts dark bubbles for much higher accuracy."""
        if not has_interior_text_strokes(crop):
            return "", ""

        is_dark = _is_dark_crop(crop)

        if source_lang == "ja":
            engine = self._get_manga_ocr()
            primary = ImageOps.invert(crop) if is_dark else crop
            raw_text = str(engine(primary) or "").strip()
            if not is_meaningful_text(raw_text) and is_dark:
                raw_text = str(engine(crop) or "").strip()
            return raw_text, raw_text

        lang_map: Dict[str, Tuple[str, ...]] = {
            "ko": ("ko", "en"),
            "zh": ("ch_sim", "en"),
            "en": ("en",),
        }
        langs = lang_map.get(source_lang, ("en",))
        reader = self._get_easyocr(langs)

        # EasyOCR is strongly biased toward dark text on light background:
        # invert dark/smoky bubbles so white text becomes crisp black-on-white!
        candidate_img = ImageOps.invert(crop) if is_dark else crop
        enhanced = ImageOps.autocontrast(candidate_img, cutoff=1)
        results = reader.readtext(np.array(enhanced), detail=1, paragraph=False)
        raw_text = _sort_easyocr_lines(results, is_cjk=(source_lang == "zh"))

        # Fallback retry on the opposite polarity if OCR returned empty
        if not is_meaningful_text(raw_text):
            alt_img = crop if is_dark else ImageOps.invert(crop)
            alt_enhanced = ImageOps.autocontrast(alt_img, cutoff=1)
            alt_results = reader.readtext(np.array(alt_enhanced), detail=1, paragraph=False)
            alt_text = _sort_easyocr_lines(alt_results, is_cjk=(source_lang == "zh"))
            if is_meaningful_text(alt_text):
                raw_text = alt_text

        if source_lang == "en":
            normalized = normalize_english_comic_text(raw_text)
        else:
            normalized = raw_text
        return raw_text, normalized

    def process_bubbles(
        self,
        image: Image.Image,
        bubbles: List[BubbleResult],
        source_lang: str,
    ) -> float:
        """Populate ocr_text, normalized_text, and skipped flags in-place; returns ocr_ms."""
        t0 = time.perf_counter()
        rgb = image.convert("RGB")

        for bubble in bubbles:
            crop = _prepare_bubble_crop(rgb, bubble.bbox)
            raw_text, normalized = self.extract_text(crop, source_lang=source_lang)
            bubble.ocr_text = raw_text
            bubble.normalized_text = normalized

            if not is_meaningful_text(normalized):
                bubble.skipped = True
                bubble.skip_reason = "empty_or_non_alphanumeric_ocr"
            else:
                bubble.skipped = False
                bubble.skip_reason = None

        return round((time.perf_counter() - t0) * 1000.0, 2)


ocr_service = OCRService()
