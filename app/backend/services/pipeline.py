"""End-to-End Comic Translation Pipeline Orchestrator + Real-Time Telemetry Profiling."""

from __future__ import annotations

import base64
import io
import os
import time
from typing import List, Optional

import psutil
from PIL import Image

from backend.config import DEFAULT_CONF_THRESHOLD, DEFAULT_SOURCE_LANG
from backend.schemas import (
    DetectOnlyResponse,
    RerenderBubbleInput,
    RerenderResponse,
    TelemetryData,
    TranslateResponse,
)
from backend.services.detector import detector_service, draw_debug_overlay, reorder_bubbles_reading_order
from backend.services.inpainting import inpainting_service
from backend.services.ocr import ocr_service
from backend.services.renderer import renderer_service
from backend.services.translator import translator_service


def encode_image_b64(image: Image.Image, fmt: str = "PNG") -> str:
    """Encode PIL Image into a data-URI base64 string for direct browser rendering."""
    buf = io.BytesIO()
    image.save(buf, format=fmt, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def decode_image_b64(data_uri_or_b64: str) -> Image.Image:
    """Decode base64 string (with or without data:image/... prefix) into an RGB PIL Image."""
    raw = data_uri_or_b64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    img_bytes = base64.b64decode(raw)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def get_process_memory_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 1)


def run_detect_only(
    image: Image.Image,
    model_id: Optional[str] = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    filter_edge_banners: bool = True,
    source_lang: str = DEFAULT_SOURCE_LANG,
) -> DetectOnlyResponse:
    """Run Core DL Detector + Post-Processing + Debug Overlay without OCR or MT."""
    rgb = image.convert("RGB")
    det = detector_service.detect(
        image=rgb,
        model_id=model_id,
        conf_threshold=conf_threshold,
        filter_edge=filter_edge_banners,
        source_lang=source_lang,
    )
    debug_img = draw_debug_overlay(rgb, det.bubbles)

    return DetectOnlyResponse(
        debug_image_b64=encode_image_b64(debug_img),
        bubbles=det.bubbles,
        detect_ms=det.detect_ms,
        bubbles_filtered_nested=det.filtered_nested,
        bubbles_filtered_edge=det.filtered_edge,
        model_used=det.model_used,
        device=det.device,
        image_width=rgb.width,
        image_height=rgb.height,
    )


def run_full_translation(
    image: Image.Image,
    source_lang: str = DEFAULT_SOURCE_LANG,
    target_lang: str = "id",
    model_id: Optional[str] = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    filter_edge_banners: bool = True,
    translator_engine: str = "google",
) -> TranslateResponse:
    """Execute complete end-to-end comic translation with per-stage timing telemetry."""
    t_total = time.perf_counter()
    rgb = image.convert("RGB")

    # Stage 1: Core DL Detection (YOLOv8 trained weights) + Post-Processing
    det = detector_service.detect(
        image=rgb,
        model_id=model_id,
        conf_threshold=conf_threshold,
        filter_edge=filter_edge_banners,
        source_lang=source_lang,
    )
    bubbles = det.bubbles

    # Stage 2: Per-Bubble Multi-Language OCR (with auto-language detection & empty-OCR fail-safe)
    ocr_ms, detected_lang = ocr_service.process_bubbles(rgb, bubbles, source_lang=source_lang)

    # Re-sort reading order once auto-OCR identifies the actual language (RTL for Japanese, LTR otherwise)
    if source_lang == "auto" and detected_lang:
        bubbles = reorder_bubbles_reading_order(bubbles, source_lang=detected_lang)

    # Stage 3: Batched Machine Translation (+ in-memory cache)
    translate_ms, cache_hits, resolved_lang = translator_service.translate_bubbles(
        bubbles,
        source_lang=source_lang,
        target_lang=target_lang,
        engine=translator_engine,
        detected_source_lang=detected_lang,
    )

    # Stage 4: Background-Aware Bubble Inpainting (skipped bubbles untouched)
    inpainted_img, bg_meta, inpaint_ms = inpainting_service.inpaint_bubbles(rgb, bubbles)
    for b in bubbles:
        meta = bg_meta.get(b.id)
        if meta is not None:
            b.bg_color = meta.bg_color_rgb
            b.is_dark_bubble = meta.is_dark_bubble
            b.text_box = meta.text_box

    # Stage 5: Smart Comic Text Rendering (Elliptical inset + Binary-Search wrap + Auto-Contrast)
    translated_img, font_sizes, render_ms = renderer_service.render_bubbles(inpainted_img, bubbles)
    for b in bubbles:
        if b.id in font_sizes:
            b.font_size_used = font_sizes[b.id]

    # Debug overlay reflecting final active vs skipped bubbles
    debug_img = draw_debug_overlay(rgb, bubbles)

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    bubbles_skipped = sum(1 for b in bubbles if b.skipped)
    bubbles_translated = len(bubbles) - bubbles_skipped

    det_confs = [b.confidence for b in bubbles]
    ocr_confs = [b.ocr_confidence for b in bubbles if b.ocr_confidence is not None]
    avg_detect_conf = round(sum(det_confs) / len(det_confs), 4) if det_confs else None
    min_detect_conf = round(min(det_confs), 4) if det_confs else None
    avg_ocr_conf = round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None
    min_ocr_conf = round(min(ocr_confs), 4) if ocr_confs else None

    telemetry = TelemetryData(
        detect_ms=det.detect_ms,
        ocr_ms=ocr_ms,
        translate_ms=translate_ms,
        inpaint_ms=inpaint_ms,
        render_ms=render_ms,
        total_ms=total_ms,
        memory_mb=get_process_memory_mb(),
        bubbles_detected=len(bubbles),
        bubbles_translated=bubbles_translated,
        bubbles_skipped=bubbles_skipped,
        bubbles_filtered_nested=det.filtered_nested,
        bubbles_filtered_edge=det.filtered_edge,
        model_used=det.model_used,
        device=det.device,
        image_width=rgb.width,
        image_height=rgb.height,
        translator_engine=translator_engine,
        cache_hits=cache_hits,
        detected_source_lang=resolved_lang or detected_lang,
        avg_detect_conf=avg_detect_conf,
        min_detect_conf=min_detect_conf,
        avg_ocr_conf=avg_ocr_conf,
        min_ocr_conf=min_ocr_conf,
    )

    return TranslateResponse(
        translated_image_b64=encode_image_b64(translated_img),
        inpainted_image_b64=encode_image_b64(inpainted_img),
        debug_image_b64=encode_image_b64(debug_img),
        bubbles=bubbles,
        telemetry=telemetry,
    )


def run_instant_rerender(
    inpainted_image_b64: str,
    bubbles: List[RerenderBubbleInput],
) -> RerenderResponse:
    """Re-render edited translations directly onto the clean inpainted image (< 80ms)."""
    inpainted_img = decode_image_b64(inpainted_image_b64)
    translated_img, font_sizes, render_ms = renderer_service.render_bubbles(inpainted_img, bubbles)
    return RerenderResponse(
        translated_image_b64=encode_image_b64(translated_img),
        render_ms=render_ms,
        font_sizes=font_sizes,
    )
