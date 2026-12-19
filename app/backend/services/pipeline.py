"""End-to-End Comic Translation Pipeline Orchestrator + Real-Time Telemetry Profiling."""

from __future__ import annotations

import base64
import io
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import psutil
from PIL import Image

from backend.config import DEFAULT_CONF_THRESHOLD, DEFAULT_SOURCE_LANG
from backend.schemas import (
    BubbleResult,
    DetectOnlyResponse,
    RerenderBubbleInput,
    RerenderResponse,
    SeamPatch,
    TelemetryData,
    TranslateResponse,
    TranslateSeamResponse,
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


def _rect_intersection(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _rect_area(r: Tuple[int, int, int, int]) -> int:
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _merge_overlapping_rects(
    rects: List[Tuple[int, int, int, int]],
    avoid_rects: Optional[List[Tuple[int, int, int, int]]] = None,
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping patch rects only when union does not intrude into unrelated bubbles or bloat L-shapes."""
    if len(rects) <= 1:
        return list(rects)
    avoid = avoid_rects or []
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        out: List[Tuple[int, int, int, int]] = []
        for r in merged:
            placed = False
            for idx, existing in enumerate(out):
                inter = _rect_intersection(existing, r)
                if inter <= 0:
                    continue
                cand = (
                    min(existing[0], r[0]),
                    min(existing[1], r[1]),
                    max(existing[2], r[2]),
                    max(existing[3], r[3]),
                )
                if any(_rect_intersection(cand, av) > 0 for av in avoid):
                    continue
                exact_union_area = max(1, _rect_area(existing) + _rect_area(r) - inter)
                if _rect_area(cand) > int(exact_union_area * 1.25):
                    continue
                out[idx] = cand
                placed = True
                changed = True
                break
            if not placed:
                out.append(r)
        merged = out
    return merged


def _build_half_patch_rects(
    half_boxes: List[Tuple[int, int, int, int]],
    existing_bubbles: List[Tuple[int, Tuple[int, int, int, int]]],
    min_y: int,
    max_y: int,
    max_x: int,
    seam_y: int,
    is_top_half: bool,
) -> Tuple[List[Tuple[int, int, int, int]], List[int]]:
    """Compute clean patch rects on one side of a seam, erasing overlapping old half-bubbles safely."""
    replaced_ids: List[int] = []
    replaced_set = set()
    raw_entries: List[Tuple[Tuple[int, int, int, int], bool]] = []

    for hb in half_boxes:
        orig_x1, orig_y1, orig_x2, orig_y2 = hb
        px1, py1, px2, py2 = hb
        hb_area = max(1, _rect_area(hb))
        hb_w = max(1, orig_x2 - orig_x1)
        hb_touches_seam = (seam_y - orig_y2 <= 8) if is_top_half else (orig_y1 - seam_y <= 8)

        for old_id, ob in existing_bubbles:
            ox1, oy1, ox2, oy2 = ob
            # Clip old box to this seam strip half
            cy1 = max(min_y, oy1)
            cy2 = min(max_y, oy2)
            cx1 = max(0, ox1)
            cx2 = min(max_x, ox2)
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            clipped_ob = (cx1, cy1, cx2, cy2)
            inter = _rect_intersection(hb, clipped_ob)
            if inter <= 0:
                continue
            ob_area = max(1, _rect_area(clipped_ob))
            union_area = max(1, hb_area + ob_area - inter)
            iou = inter / float(union_area)
            ios_ob = inter / float(ob_area)
            min_area = max(1, min(hb_area, ob_area))
            x_ov = max(0, min(orig_x2, cx2) - max(orig_x1, cx1)) / float(max(1, min(hb_w, cx2 - cx1)))
            ob_near_seam = (seam_y - cy2 <= 28) if is_top_half else (cy1 - seam_y <= 28)

            same_bubble = (iou >= 0.35) or (ios_ob >= 0.55)
            seam_half_match = (
                hb_touches_seam
                and ob_near_seam
                and x_ov >= 0.50
                and (inter / float(min_area) >= 0.25)
            )
            if same_bubble or seam_half_match:
                px1 = min(px1, cx1)
                py1 = min(py1, cy1)
                px2 = max(px2, cx2)
                py2 = max(py2, cy2)
                if old_id not in replaced_set:
                    replaced_set.add(old_id)
                    replaced_ids.append(old_id)

        raw_entries.append(((px1, py1, px2, py2), hb_touches_seam))

    avoid_rects = [ob for old_id, ob in existing_bubbles if old_id not in replaced_set]
    raw_rects: List[Tuple[int, int, int, int]] = []
    for (px1, py1, px2, py2), hb_touches_seam in raw_entries:
        # Small pad to cleanly cover antialiased text edges & debug labels without hitting unrelated bubbles
        pad_x = 4
        pad_top = 26 if (is_top_half or not hb_touches_seam) else 0
        pad_bot = 0 if (is_top_half and hb_touches_seam) else 4
        cand = (
            max(0, px1 - pad_x),
            max(min_y, py1 - pad_top),
            min(max_x, px2 + pad_x),
            min(max_y, py2 + pad_bot),
        )
        # Ensure padding never intrudes into unrelated existing bubbles on this half
        if any(_rect_intersection(cand, ob) > 0 for ob in avoid_rects):
            cand = (
                max(0, px1 - 2),
                max(min_y, py1 - (2 if (is_top_half or not hb_touches_seam) else 0)),
                min(max_x, px2 + 2),
                min(max_y, py2 + (0 if (is_top_half and hb_touches_seam) else 2)),
            )
        if any(_rect_intersection(cand, ob) > 0 for ob in avoid_rects):
            cand = (
                max(0, px1),
                max(min_y, py1),
                min(max_x, px2),
                min(max_y, py2),
            )

        if cand[2] > cand[0] and cand[3] > cand[1]:
            raw_rects.append(cand)

    return _merge_overlapping_rects(raw_rects, avoid_rects=avoid_rects), replaced_ids


def _boxes_coupled(a: List[int], b: List[int], pad: int = 6) -> bool:
    """Return True if two bounding boxes overlap or touch within `pad` pixels."""
    return (min(a[2], b[2]) + pad > max(a[0], b[0])) and (min(a[3], b[3]) + pad > max(a[1], b[1]))


def _collect_seam_cluster(
    all_bubbles: List[BubbleResult],
    seam_y: int,
    strip_h: int,
    has_outer_top_clip: bool,
    has_outer_bot_clip: bool,
    seam_margin: int = 4,
    couple_pad: int = 6,
) -> Tuple[List[int], List[int], bool]:
    """Find seam-crossing bubbles plus any overlapping/touching sibling bubbles coupled to them."""
    crossing_indices = [
        idx
        for idx, b in enumerate(all_bubbles)
        if b.bbox[1] < (seam_y - seam_margin) and b.bbox[3] > (seam_y + seam_margin)
    ]
    if not crossing_indices:
        return [], [], False

    selected = set(crossing_indices)
    needs_wider_band = False
    changed = True
    while changed:
        changed = False
        for j, cand in enumerate(all_bubbles):
            if j in selected:
                continue
            if not any(_boxes_coupled(all_bubbles[i].bbox, cand.bbox, pad=couple_pad) for i in selected):
                continue
            hits_outer_top = has_outer_top_clip and cand.bbox[1] <= 4
            hits_outer_bot = has_outer_bot_clip and cand.bbox[3] >= strip_h - 4
            if hits_outer_top or hits_outer_bot:
                needs_wider_band = True
                continue
            selected.add(j)
            changed = True

    return sorted(selected), crossing_indices, needs_wider_band


def _remap_bubble_to_panel(
    bubble: BubbleResult,
    new_id: int,
    offset_y: int,
    scale_x: float,
    panel_w: int,
    panel_h: int,
    is_top: bool,
) -> BubbleResult:
    """Clone a seam-strip BubbleResult into target top or bottom panel coordinates."""
    def _map_box(box: List[int]) -> List[int]:
        if is_top:
            x1 = max(0, min(panel_w - 1, int(box[0])))
            y1 = max(0, min(panel_h - 1, int(box[1]) + offset_y))
            x2 = max(x1 + 1, min(panel_w, int(box[2])))
            y2 = max(y1 + 1, min(panel_h, int(box[3]) + offset_y))
        else:
            x1 = max(0, min(panel_w - 1, int(round(int(box[0]) / scale_x))))
            y1 = max(0, min(panel_h - 1, int(round((int(box[1]) - offset_y) / scale_x))))
            x2 = max(x1 + 1, min(panel_w, int(round(int(box[2]) / scale_x))))
            y2 = max(y1 + 1, min(panel_h, int(round((int(box[3]) - offset_y) / scale_x))))
        return [x1, y1, x2, y2]

    cloned = bubble.model_copy(deep=True)
    cloned.id = new_id
    cloned.bbox = _map_box(bubble.bbox)
    if bubble.text_box and len(bubble.text_box) == 4:
        cloned.text_box = _map_box(bubble.text_box)
    if bubble.ocr_boxes:
        cloned.ocr_boxes = [_map_box(tb) for tb in bubble.ocr_boxes if len(tb) == 4]
    return cloned


def run_seam_translation(
    top_image: Image.Image,
    bottom_image: Image.Image,
    source_lang: str = DEFAULT_SOURCE_LANG,
    hint_source_lang: Optional[str] = None,
    target_lang: str = "id",
    model_id: Optional[str] = None,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    translator_engine: str = "google",
    detect_only: bool = False,
    top_existing_bubbles: Optional[List[Dict[str, Any]]] = None,
    bottom_existing_bubbles: Optional[List[Dict[str, Any]]] = None,
) -> TranslateSeamResponse:
    """Stitch the seam band between two vertically adjacent webtoon slices and repair split bubbles."""
    t_total = time.perf_counter()
    top_rgb = top_image.convert("RGB")
    bot_rgb = bottom_image.convert("RGB")
    top_w, top_h = top_rgb.size
    bot_w, bot_h = bot_rgb.size

    def _build_seam_strip(band_px_val: int) -> Tuple[Image.Image, int, int, int, int, float]:
        tb_h = min(top_h, band_px_val)
        ty_off = top_h - tb_h
        t_band = top_rgb.crop((0, ty_off, top_w, top_h))

        bb_h_orig = min(bot_h, band_px_val)
        b_band = bot_rgb.crop((0, 0, bot_w, bb_h_orig))
        b_scale_x = 1.0
        if bot_w != top_w and bot_w > 0:
            b_scale_x = top_w / float(bot_w)
            bb_h = max(1, int(round(bb_h_orig * b_scale_x)))
            b_band = b_band.resize((top_w, bb_h), Image.Resampling.LANCZOS)
        else:
            bb_h = bb_h_orig

        s_y = tb_h
        s_h = tb_h + bb_h
        s_img = Image.new("RGB", (top_w, s_h))
        s_img.paste(t_band, (0, 0))
        s_img.paste(b_band, (0, s_y))
        return s_img, s_y, s_h, ty_off, bb_h_orig, b_scale_x

    # Near-square seam strip (~1.10 aspect ratio) matches YOLOv8's 640x640 native training geometry
    # for maximum spatial detail & single-pass speed while giving ~380-520px context each side.
    band_px = max(360, min(520, int(round(top_w * 0.55))))
    seam_img, seam_y, strip_h, top_y_offset, bot_band_h_orig, bot_scale_x = _build_seam_strip(band_px)

    valid_hints = {"ja", "ko", "zh", "en"}
    # Guard against stale/hallucinated language hints from panels whose ONLY bubbles touched the seam edge
    has_interior_evidence = any(
        isinstance(item.get("bbox"), list) and len(item["bbox"]) == 4 and int(item["bbox"][3]) < top_h - 18
        for item in (top_existing_bubbles or [])
    ) or any(
        isinstance(item.get("bbox"), list) and len(item["bbox"]) == 4 and int(item["bbox"][1]) > 18
        for item in (bottom_existing_bubbles or [])
    )
    use_hint = (
        source_lang == "auto"
        and hint_source_lang in valid_hints
        and (has_interior_evidence or (not top_existing_bubbles and not bottom_existing_bubbles))
    )
    effective_lang = hint_source_lang if use_hint else source_lang

    # Stage 1: Detect bubbles on stitched seam band (edge filter disabled so edge context isn't dropped)
    det = detector_service.detect(
        image=seam_img,
        model_id=model_id,
        conf_threshold=conf_threshold,
        filter_edge=False,
        source_lang=effective_lang,
    )
    total_detect_ms = det.detect_ms

    # Collect seam-crossing bubbles plus any overlapping/coupled sibling bubbles so patching
    # never clobbers an overlapping neighbor (e.g. stepped/connected narration boxes).
    seam_margin = 4
    selected_indices, crossing_indices, needs_wider = _collect_seam_cluster(
        det.bubbles,
        seam_y=seam_y,
        strip_h=strip_h,
        has_outer_top_clip=(top_y_offset > 0),
        has_outer_bot_clip=(bot_band_h_orig < bot_h),
        seam_margin=seam_margin,
    )

    if needs_wider and band_px < max(top_h, bot_h):
        wider_band = min(max(top_h, bot_h), band_px + 280)
        if wider_band > band_px:
            seam_img, seam_y, strip_h, top_y_offset, bot_band_h_orig, bot_scale_x = _build_seam_strip(wider_band)
            det = detector_service.detect(
                image=seam_img,
                model_id=model_id,
                conf_threshold=conf_threshold,
                filter_edge=False,
                source_lang=effective_lang,
            )
            total_detect_ms = round(total_detect_ms + det.detect_ms, 2)
            selected_indices, crossing_indices, _ = _collect_seam_cluster(
                det.bubbles,
                seam_y=seam_y,
                strip_h=strip_h,
                has_outer_top_clip=(top_y_offset > 0),
                has_outer_bot_clip=(bot_band_h_orig < bot_h),
                seam_margin=seam_margin,
            )

    if not crossing_indices:
        return TranslateSeamResponse(
            seam_updated=False,
            top_image_width=top_w,
            top_image_height=top_h,
            bottom_image_width=bot_w,
            bottom_image_height=bot_h,
            detected_source_lang=effective_lang if effective_lang in valid_hints else None,
            detect_ms=total_detect_ms,
            total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
            model_used=det.model_used,
            device=det.device,
        )

    selected_set = set(selected_indices)
    seam_bubbles: List[BubbleResult] = [det.bubbles[i] for i in selected_indices]
    crossing_obj_ids = {id(det.bubbles[i]) for i in crossing_indices}
    other_context_bboxes = [det.bubbles[i].bbox for i in range(len(det.bubbles)) if i not in selected_set]

    # Re-index seam cluster bubbles 1..k cleanly
    for idx, b in enumerate(seam_bubbles, start=1):
        b.id = idx

    ocr_ms = 0.0
    translate_ms = 0.0
    inpaint_ms = 0.0
    render_ms = 0.0
    resolved_lang: Optional[str] = effective_lang if effective_lang in valid_hints else None

    translated_img: Optional[Image.Image] = None
    inpainted_img: Optional[Image.Image] = None

    if detect_only:
        active_bubbles = seam_bubbles
        debug_img = draw_debug_overlay(seam_img, active_bubbles)
    else:
        ocr_ms, detected_lang = ocr_service.process_bubbles(
            seam_img,
            seam_bubbles,
            source_lang=effective_lang,
            extra_sibling_bboxes=other_context_bboxes,
        )
        if source_lang == "auto" and detected_lang:
            seam_bubbles = reorder_bubbles_reading_order(seam_bubbles, source_lang=detected_lang)

        # Only repair the seam if at least one genuinely seam-crossing bubble has real text
        active_crossing = [b for b in seam_bubbles if (id(b) in crossing_obj_ids) and not b.skipped]
        if not active_crossing:
            return TranslateSeamResponse(
                seam_updated=False,
                top_image_width=top_w,
                top_image_height=top_h,
                bottom_image_width=bot_w,
                bottom_image_height=bot_h,
                detected_source_lang=detected_lang or resolved_lang,
                detect_ms=total_detect_ms,
                ocr_ms=ocr_ms,
                total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                model_used=det.model_used,
                device=det.device,
            )

        # Keep active crossing bubbles + any non-skipped coupled neighbors connected to them
        kept_active_objs = {id(b) for b in active_crossing}
        active_candidates = [b for b in seam_bubbles if not b.skipped]
        changed = True
        while changed:
            changed = False
            for b in active_candidates:
                if id(b) in kept_active_objs:
                    continue
                if any(_boxes_coupled(b.bbox, other.bbox, pad=6) for other in active_candidates if id(other) in kept_active_objs):
                    kept_active_objs.add(id(b))
                    changed = True

        active_bubbles = [b for b in seam_bubbles if id(b) in kept_active_objs]
        for idx, b in enumerate(active_bubbles, start=1):
            b.id = idx

        translate_ms, _cache_hits, resolved_lang = translator_service.translate_bubbles(
            active_bubbles,
            source_lang=effective_lang,
            target_lang=target_lang,
            engine=translator_engine,
            detected_source_lang=detected_lang,
        )

        inpainted_img, bg_meta, inpaint_ms = inpainting_service.inpaint_bubbles(seam_img, active_bubbles)
        for b in active_bubbles:
            meta = bg_meta.get(b.id)
            if meta is not None:
                b.bg_color = meta.bg_color_rgb
                b.is_dark_bubble = meta.is_dark_bubble
                b.text_box = meta.text_box

        translated_img, font_sizes, render_ms = renderer_service.render_bubbles(inpainted_img, active_bubbles)
        for b in active_bubbles:
            if b.id in font_sizes:
                b.font_size_used = font_sizes[b.id]

        debug_img = draw_debug_overlay(seam_img, active_bubbles)

    # Map caller's existing panel bubble boxes into seam-strip coordinates
    top_existing_mapped: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for item in top_existing_bubbles or []:
        bbox = item.get("bbox")
        bid = item.get("id")
        if isinstance(bbox, list) and len(bbox) == 4 and bid is not None:
            top_existing_mapped.append(
                (int(bid), (int(bbox[0]), int(bbox[1]) - top_y_offset, int(bbox[2]), int(bbox[3]) - top_y_offset))
            )

    bot_existing_mapped: List[Tuple[int, Tuple[int, int, int, int]]] = []
    for item in bottom_existing_bubbles or []:
        bbox = item.get("bbox")
        bid = item.get("id")
        if isinstance(bbox, list) and len(bbox) == 4 and bid is not None:
            bot_existing_mapped.append(
                (
                    int(bid),
                    (
                        int(round(int(bbox[0]) * bot_scale_x)),
                        seam_y + int(round(int(bbox[1]) * bot_scale_x)),
                        int(round(int(bbox[2]) * bot_scale_x)),
                        seam_y + int(round(int(bbox[3]) * bot_scale_x)),
                    ),
                )
            )

    top_half_boxes = [
        (b.bbox[0], b.bbox[1], b.bbox[2], min(seam_y, b.bbox[3]))
        for b in active_bubbles
        if b.bbox[1] < seam_y
    ]
    bot_half_boxes = [
        (b.bbox[0], max(seam_y, b.bbox[1]), b.bbox[2], b.bbox[3])
        for b in active_bubbles
        if b.bbox[3] > seam_y
    ]

    top_rects, replaced_top_ids = _build_half_patch_rects(
        half_boxes=top_half_boxes,
        existing_bubbles=top_existing_mapped,
        min_y=0,
        max_y=seam_y,
        max_x=top_w,
        seam_y=seam_y,
        is_top_half=True,
    )
    bot_rects, replaced_bot_ids = _build_half_patch_rects(
        half_boxes=bot_half_boxes,
        existing_bubbles=bot_existing_mapped,
        min_y=seam_y,
        max_y=strip_h,
        max_x=top_w,
        seam_y=seam_y,
        is_top_half=False,
    )

    top_patches: List[SeamPatch] = []
    for px1, py1, px2, py2 in top_rects:
        top_patches.append(
            SeamPatch(
                bbox=[px1, py1 + top_y_offset, px2, py2 + top_y_offset],
                translated_b64=encode_image_b64(translated_img.crop((px1, py1, px2, py2))) if translated_img else None,
                inpainted_b64=encode_image_b64(inpainted_img.crop((px1, py1, px2, py2))) if inpainted_img else None,
                debug_b64=encode_image_b64(debug_img.crop((px1, py1, px2, py2))),
            )
        )

    bot_patches: List[SeamPatch] = []
    for px1, py1, px2, py2 in bot_rects:
        bx1 = max(0, min(bot_w - 1, int(round(px1 / bot_scale_x))))
        by1 = max(0, min(bot_h - 1, int(round((py1 - seam_y) / bot_scale_x))))
        bx2 = max(bx1 + 1, min(bot_w, int(round(px2 / bot_scale_x))))
        by2 = max(by1 + 1, min(bot_h, int(round((py2 - seam_y) / bot_scale_x))))
        target_sz = (bx2 - bx1, by2 - by1)

        def _crop_bot(src: Optional[Image.Image]) -> Optional[str]:
            if src is None:
                return None
            patch = src.crop((px1, py1, px2, py2))
            if patch.size != target_sz:
                patch = patch.resize(target_sz, Image.Resampling.LANCZOS)
            return encode_image_b64(patch)

        bot_patches.append(
            SeamPatch(
                bbox=[bx1, by1, bx2, by2],
                translated_b64=_crop_bot(translated_img),
                inpainted_b64=_crop_bot(inpainted_img),
                debug_b64=_crop_bot(debug_img),
            )
        )

    # Partition repaired bubbles into target panels with panel-space coordinates:
    # - Crossing bubbles + top-only coupled bubbles -> top_added_bubbles
    # - Bottom-only coupled bubbles -> bottom_added_bubbles (so they stay on the bottom panel!)
    top_added_bubbles: List[BubbleResult] = []
    bottom_added_bubbles: List[BubbleResult] = []
    for b in active_bubbles:
        is_crossing = id(b) in crossing_obj_ids
        if is_crossing or b.bbox[3] <= (seam_y + seam_margin):
            top_added_bubbles.append(
                _remap_bubble_to_panel(
                    b,
                    new_id=len(top_added_bubbles) + 1,
                    offset_y=top_y_offset,
                    scale_x=1.0,
                    panel_w=top_w,
                    panel_h=top_h,
                    is_top=True,
                )
            )
        else:
            bottom_added_bubbles.append(
                _remap_bubble_to_panel(
                    b,
                    new_id=len(bottom_added_bubbles) + 1,
                    offset_y=seam_y,
                    scale_x=bot_scale_x,
                    panel_w=bot_w,
                    panel_h=bot_h,
                    is_top=False,
                )
            )

    return TranslateSeamResponse(
        seam_updated=True,
        top_patches=top_patches,
        bottom_patches=bot_patches,
        seam_bubbles=active_bubbles,
        top_added_bubbles=top_added_bubbles,
        bottom_added_bubbles=bottom_added_bubbles,
        replaced_top_bubble_ids=replaced_top_ids,
        replaced_bottom_bubble_ids=replaced_bot_ids,
        top_image_width=top_w,
        top_image_height=top_h,
        bottom_image_width=bot_w,
        bottom_image_height=bot_h,
        detected_source_lang=resolved_lang,
        detect_ms=total_detect_ms,
        ocr_ms=ocr_ms,
        translate_ms=translate_ms,
        inpaint_ms=inpaint_ms,
        render_ms=render_ms,
        total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
        model_used=det.model_used,
        device=det.device,
    )
