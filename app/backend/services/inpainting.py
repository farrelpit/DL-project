"""Bubble-Aware Interior Segmentation, CRAFT-Guided Surgical Text Removal, and Safe Text-Box Extraction.

Handles all real-world comic bubble types without damaging borders, smearing panel corners, or leaving double text:
  1. Framed solid / gradient bubbles (white manga ovals, rounded manhwa bubbles, colored/dark narration boxes,
     including bubbles with long speech tails): detects the enclosed smooth interior contour, validates that
     it actually contains the bubble's text, preserves the outline 100%, erases all text/halos cleanly,
     and extracts the largest inscribed rectangle (ignoring speech tails) for typesetting.
  2. Borderless / smoky / glowing system windows (black splatter clouds crossing panel borders, translucent
     blue/colored Manhwa system boxes): uses exact CRAFT text-line boxes (`ocr_boxes`) from OCR for surgical
     per-line local polarity masking + Telea inpainting—guaranteeing 100% erasure of original text without
     ever touching outside white corners, panel artwork, or holographic window borders.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.schemas import BubbleResult


@dataclass
class InpaintMetadata:
    bg_color_rgb: List[int]
    is_dark_bubble: bool
    pixels_inpainted: int
    text_box: Optional[List[int]] = None


def _wcag_is_dark(r: float, g: float, b: float) -> bool:
    """Perceptually accurate dark-background test using WCAG relative luminance."""
    def _lin(c: float) -> float:
        s = max(0.0, min(1.0, c / 255.0))
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    rel_lum = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return rel_lum < 0.179


def _compute_color_gradient(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute per-pixel max-channel morphological gradient (detects both dark and bright borders)."""
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    grad_bgr = cv2.morphologyEx(roi_bgr, cv2.MORPH_GRADIENT, k3)
    return np.max(grad_bgr, axis=2)


def _segment_framed_interior(
    img_bgr: np.ndarray,
    bbox: List[int],
    ocr_boxes: Optional[List[List[int]]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detect an enclosed framed speech-bubble interior inside the padded bbox.

    Returns:
        (safe_interior_mask, smooth_bg_mask) in bbox-local coordinates (h, w) uint8 {0, 255},
        or None if the bubble is borderless / smoky / open-edged / translucent system window.
    """
    img_h, img_w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 16:
        return None

    pad = max(4, min(10, min(bw, bh) // 16))
    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(img_w, x2 + pad)
    py2 = min(img_h, y2 + pad)

    pad_roi = img_bgr[py1:py2, px1:px2]
    if pad_roi.size == 0:
        return None

    bordered = cv2.copyMakeBorder(pad_roi, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    off_x = (x1 - px1) + 2
    off_y = (y1 - py1) + 2
    bh_b, bw_b = bordered.shape[:2]

    grad = _compute_color_gradient(bordered)
    edge_mask = (grad >= 22).astype(np.uint8) * 255
    edge_sealed = cv2.dilate(edge_mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=1)
    smooth_mask = cv2.bitwise_not(edge_sealed)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(smooth_mask, connectivity=4)
    if num_labels <= 1:
        return None

    bbox_area = float(bw * bh)
    best_lbl = -1
    best_score = 0.0

    for lbl in range(1, num_labels):
        cx = stats[lbl, cv2.CC_STAT_LEFT]
        cy = stats[lbl, cv2.CC_STAT_TOP]
        cw = stats[lbl, cv2.CC_STAT_WIDTH]
        ch = stats[lbl, cv2.CC_STAT_HEIGHT]
        area = float(stats[lbl, cv2.CC_STAT_AREA])

        if area < max(48.0, bbox_area * 0.12):
            continue
        touches_rim = (cx <= 0) or (cy <= 0) or (cx + cw >= bw_b) or (cy + ch >= bh_b)
        if touches_rim:
            continue

        comp_box_overlap = (
            max(0, min(cx + cw, off_x + bw) - max(cx, off_x))
            * max(0, min(cy + ch, off_y + bh) - max(cy, off_y))
        )
        if comp_box_overlap <= 0:
            continue
        score = area * (comp_box_overlap / max(float(cw * ch), 1.0))
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return None

    comp_mask = (labels == best_lbl).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    filled_b = np.zeros((bh_b, bw_b), dtype=np.uint8)
    cv2.drawContours(filled_b, contours, -1, 255, thickness=cv2.FILLED)

    filled_local = filled_b[off_y : off_y + bh, off_x : off_x + bw]
    smooth_local = cv2.bitwise_and(comp_mask[off_y : off_y + bh, off_x : off_x + bw], filled_local)

    filled_ratio = float(np.count_nonzero(filled_local)) / max(bbox_area, 1.0)
    if filled_ratio < 0.28:
        return None

    erode_px = max(2, min(4, min(bw, bh) // 48))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    safe_interior = cv2.erode(filled_local, erode_k, iterations=1)
    if np.count_nonzero(safe_interior) < max(36, int(bbox_area * 0.16)):
        safe_interior = filled_local

    # Critical safety validation: if OCR detected text boxes, verify safe_interior actually
    # encloses EVERY detected line (>= 75% overall AND >= 55% per line). Prevents wide text lines
    # touching a bubble rim from pinching off a sub-region and leaving un-erased double text!
    if ocr_boxes:
        total_tb_area = 0
        covered_tb_area = 0
        for bx1, by1, bx2, by2 in ocr_boxes:
            lx1 = max(0, min(bw, bx1 - x1))
            ly1 = max(0, min(bh, by1 - y1))
            lx2 = max(lx1, min(bw, bx2 - x1))
            ly2 = max(ly1, min(bh, by2 - y1))
            box_area = (lx2 - lx1) * (ly2 - ly1)
            if box_area <= 0:
                continue
            cov_px = int(np.count_nonzero(safe_interior[ly1:ly2, lx1:lx2]))
            if (cov_px / float(box_area)) < 0.55:
                return None
            total_tb_area += box_area
            covered_tb_area += cov_px
        if total_tb_area > 0 and (covered_tb_area / float(total_tb_area)) < 0.75:
            return None

    return safe_interior, smooth_local


def _largest_inscribed_rectangle(mask_u8: np.ndarray, grid_max: int = 72) -> Optional[Tuple[int, int, int, int]]:
    """Find the largest axis-aligned rectangle inscribed inside a binary mask (O(N^2) on downsampled grid)."""
    h, w = mask_u8.shape[:2]
    if h < 12 or w < 12 or np.count_nonzero(mask_u8) < 40:
        return None

    scale = min(1.0, float(grid_max) / float(max(h, w)))
    gw = max(8, int(round(w * scale)))
    gh = max(8, int(round(h * scale)))

    small = cv2.resize(mask_u8, (gw, gh), interpolation=cv2.INTER_AREA)
    grid = (small >= 180).astype(np.int32)

    heights = [0] * gw
    best_score = 0.0
    best_rect: Optional[Tuple[int, int, int, int]] = None

    for r in range(gh):
        row = grid[r]
        for c in range(gw):
            heights[c] = heights[c] + 1 if row[c] else 0

        stack: List[Tuple[int, int]] = []
        for c in range(gw + 1):
            cur_h = heights[c] if c < gw else 0
            start = c
            while stack and stack[-1][1] > cur_h:
                s_col, s_h = stack.pop()
                rect_w = c - s_col
                if rect_w >= 2 and s_h >= 2:
                    ar = max(rect_w / float(s_h), s_h / float(rect_w))
                    ar_penalty = 1.0 if ar <= 4.5 else max(0.55, 4.5 / ar)
                    tall_penalty = 1.0 if s_h <= rect_w * 1.10 else ((rect_w * 1.10) / float(s_h)) ** 0.35
                    score = float(rect_w * s_h) * ar_penalty * tall_penalty
                    if score > best_score:
                        best_score = score
                        best_rect = (s_col, r - s_h + 1, c, r + 1)
                start = s_col
            if cur_h > 0:
                stack.append((start, cur_h))

    if best_rect is None:
        return None

    gx1, gy1, gx2, gy2 = best_rect
    rx1 = max(0, min(w - 2, int(round(gx1 / scale))))
    ry1 = max(0, min(h - 2, int(round(gy1 / scale))))
    rx2 = max(rx1 + 2, min(w, int(round(gx2 / scale))))
    ry2 = max(ry1 + 2, min(h, int(round(gy2 / scale))))
    return rx1, ry1, rx2, ry2


def _estimate_bg_from_pixels(
    pixels_bgr: np.ndarray,
    pixels_lab: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
    """Compute dominant background color via luminance-histogram mode + cluster median."""
    if len(pixels_bgr) == 0:
        white_bgr = np.array([255, 255, 255], dtype=np.uint8)
        white_lab = np.array([255.0, 128.0, 128.0], dtype=np.float32)
        return white_bgr, white_lab, False, 0.0, 0.0

    l_vals = pixels_lab[:, 0]
    hist, bin_edges = np.histogram(l_vals, bins=32, range=(0.0, 256.0))
    peak_idx = int(np.argmax(hist))
    peak_center = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) * 0.5

    in_cluster = np.abs(l_vals - peak_center) <= 18.0
    if np.count_nonzero(in_cluster) < max(12, int(len(pixels_bgr) * 0.15)):
        in_cluster = np.ones(len(pixels_bgr), dtype=bool)

    bg_bgr = np.median(pixels_bgr[in_cluster], axis=0).astype(np.uint8)
    bg_lab = np.median(pixels_lab[in_cluster], axis=0).astype(np.float32)

    all_dist = np.linalg.norm(pixels_lab - bg_lab[None, :], axis=1)
    bg_mad = float(np.median(all_dist))
    bg_p90 = float(np.percentile(all_dist, 90.0))

    b, g, r = float(bg_bgr[0]), float(bg_bgr[1]), float(bg_bgr[2])
    is_dark = _wcag_is_dark(r, g, b)
    return bg_bgr, bg_lab, is_dark, bg_mad, bg_p90


def _estimate_borderless_background(roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, float, float]:
    """Estimate background color of a borderless/smoky bubble using inner ellipse + perimeter topology check."""
    h, w = roi_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = max(h / 2.0, 1.0), max(w / 2.0, 1.0)
    norm_r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    inner_mask = norm_r2 <= (0.78**2)
    if np.count_nonzero(inner_mask) < 24:
        inner_mask = np.ones((h, w), dtype=bool)

    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_bgr, bg_lab, is_dark, bg_mad, bg_p90 = _estimate_bg_from_pixels(roi_bgr[inner_mask], roi_lab[inner_mask])

    # Guard against tightly-cropped bold borderless lettering (e.g. heavy black kanji on white paper)
    # whose ink occupies >50% of the inner ellipse and fools the histogram peak into is_dark=True.
    # True dark clouds/boxes block the outer perimeter from reaching the inner core (flood_reach ~0.00-0.05),
    # whereas borderless text on a uniform canvas lets the perimeter canvas flood between glyphs (>=0.20).
    t = min(3, h // 4, w // 4)
    if t >= 1:
        perim_mask = np.zeros((h, w), dtype=bool)
        perim_mask[:t, :] = True
        perim_mask[-t:, :] = True
        perim_mask[:, :t] = True
        perim_mask[:, -t:] = True

        p_bgr, p_lab, p_dark, p_mad, _ = _estimate_bg_from_pixels(roi_bgr[perim_mask], roi_lab[perim_mask])
        dist_to_perim = np.linalg.norm(roi_lab - p_lab[None, None, :], axis=2)
        sim_thresh = max(24.0, p_mad * 2.5 + 16.0)
        sim_u8 = (dist_to_perim <= sim_thresh).astype(np.uint8)
        perim_unif = float(np.mean(sim_u8[perim_mask]))

        if perim_unif >= 0.65:
            _, cc_labels = cv2.connectedComponents(sim_u8, connectivity=4)
            border_lbls = np.unique(cc_labels[perim_mask])
            border_lbls = border_lbls[border_lbls > 0]
            if border_lbls.size > 0:
                conn_mask = np.isin(cc_labels, border_lbls)
                flood_reach_inner = float(np.mean(conn_mask[inner_mask]))
                if (p_dark != is_dark and flood_reach_inner >= 0.12) or flood_reach_inner >= 0.45:
                    return _estimate_bg_from_pixels(roi_bgr[conn_mask], roi_lab[conn_mask])

    return bg_bgr, bg_lab, is_dark, bg_mad, bg_p90


def _clean_framed_bubble(
    roi_bgr: np.ndarray,
    safe_interior: np.ndarray,
    smooth_bg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool, int]:
    """Clean text inside a framed bubble while keeping the outer bubble outline 100% untouched."""
    h, w = roi_bgr.shape[:2]
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    sample_mask = smooth_bg > 0
    if np.count_nonzero(sample_mask) < 20:
        sample_mask = safe_interior > 0

    bg_bgr, bg_lab, is_dark, bg_mad, bg_p90 = _estimate_bg_from_pixels(
        roi_bgr[sample_mask],
        roi_lab[sample_mask],
    )

    is_solid_interior = (bg_mad < 4.5) and (bg_p90 < 10.5)

    if is_solid_interior:
        dist_lab = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=2)
        thresh = max(11.0, min(28.0, 11.0 + bg_p90 * 1.4))
        text_mask = ((dist_lab > thresh) & (safe_interior > 0)).astype(np.uint8) * 255

        grad = _compute_color_gradient(roi_bgr)
        edge_hits = ((grad >= 16) & (safe_interior > 0)).astype(np.uint8) * 255
        text_mask = cv2.bitwise_or(text_mask, edge_hits)

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, k_close)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        text_mask = cv2.dilate(text_mask, k_dil, iterations=2)
        text_mask = cv2.bitwise_and(text_mask, safe_interior)

        pixels = int(np.count_nonzero(text_mask))
        if pixels == 0:
            return roi_bgr, bg_bgr, is_dark, 0

        alpha = cv2.GaussianBlur(text_mask.astype(np.float32) / 255.0, (3, 3), 0)
        alpha = np.where(text_mask > 0, 1.0, alpha)
        alpha = np.where(safe_interior > 0, alpha, 0.0)[:, :, None]

        fill_layer = np.empty_like(roi_bgr, dtype=np.float32)
        fill_layer[:, :] = bg_bgr.astype(np.float32)
        cleaned = (roi_bgr.astype(np.float32) * (1.0 - alpha) + fill_layer * alpha).clip(0, 255).astype(np.uint8)
        return cleaned, bg_bgr, is_dark, pixels

    # Gradient / textured framed bubble
    grad = _compute_color_gradient(roi_bgr)
    edge_mask = ((grad >= 15) & (safe_interior > 0)).astype(np.uint8) * 255

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_letters = closed.copy()
    interior_area = float(max(np.count_nonzero(safe_interior), 1))
    for cnt in contours:
        c_area = cv2.contourArea(cnt)
        if 4.0 <= c_area <= interior_area * 0.45:
            cv2.drawContours(filled_letters, [cnt], -1, 255, thickness=cv2.FILLED)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    block_size = max(11, (min(h, w) // 6) | 1)
    if block_size > min(h, w):
        block_size = max(3, (min(h, w) - 1) | 1)
    adapt_flags = cv2.THRESH_BINARY if is_dark else cv2.THRESH_BINARY_INV
    adapt_c = -12 if is_dark else 12
    adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, adapt_flags, block_size, adapt_c)
    adapt = cv2.bitwise_and(adapt, safe_interior)

    text_mask = cv2.bitwise_or(filled_letters, adapt)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    text_mask = cv2.dilate(text_mask, k_dil, iterations=2)
    text_mask = cv2.bitwise_and(text_mask, safe_interior)

    pixels = int(np.count_nonzero(text_mask))
    if pixels == 0:
        return roi_bgr, bg_bgr, is_dark, 0

    inpainted = cv2.inpaint(roi_bgr, text_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    out = np.where(safe_interior[:, :, None] > 0, inpainted, roi_bgr)
    return out, bg_bgr, is_dark, pixels


def _inpaint_via_ocr_boxes(
    img_bgr: np.ndarray,
    bubble_bbox: List[int],
    ocr_boxes: List[List[int]],
) -> Tuple[List[int], bool, int, List[int]]:
    """Surgically erase text strictly inside CRAFT-detected text-line boxes (in-place on img_bgr).

    Ideal for smoky dark splatter clouds crossing panel seams AND glowing translucent blue/colored
    Manhwa system windows: never smears outside white corners, never destroys holographic frames,
    and guarantees 100% erasure of every detected line (no double text!).

    Returns:
        (bg_color_rgb, is_dark_bubble, pixels_inpainted, safe_text_box)
    """
    img_h, img_w = img_bgr.shape[:2]
    bx1, by1, bx2, by2 = bubble_bbox

    # Filter OCR boxes to sane boxes overlapping the bubble region (with small slack for tight YOLO boxes)
    valid_boxes: List[List[int]] = []
    for tx1, ty1, tx2, ty2 in ocr_boxes:
        tx1 = max(0, min(img_w - 1, int(tx1)))
        ty1 = max(0, min(img_h - 1, int(ty1)))
        tx2 = max(tx1 + 1, min(img_w, int(tx2)))
        ty2 = max(ty1 + 1, min(img_h, int(ty2)))
        if (tx2 - tx1) < 4 or (ty2 - ty1) < 4:
            continue
        valid_boxes.append([tx1, ty1, tx2, ty2])

    ux1 = min(b[0] for b in valid_boxes)
    uy1 = min(b[1] for b in valid_boxes)
    ux2 = max(b[2] for b in valid_boxes)
    uy2 = max(b[3] for b in valid_boxes)

    # Work ROI around the union of detected text boxes with comfortable context for Telea
    ctx = 18
    wx1 = max(0, ux1 - ctx)
    wy1 = max(0, uy1 - ctx)
    wx2 = min(img_w, ux2 + ctx)
    wy2 = min(img_h, uy2 + ctx)

    work_bgr = img_bgr[wy1:wy2, wx1:wx2]
    wh, ww = work_bgr.shape[:2]
    work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    work_lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    work_min_rgb = np.min(work_bgr, axis=2).astype(np.float32)

    # Exclusion mask of ALL text-box interiors so local background sampling NEVER samples neighboring lines
    all_tb_mask = np.zeros((wh, ww), dtype=bool)
    for tx1, ty1, tx2, ty2 in valid_boxes:
        all_tb_mask[max(0, ty1 - wy1) : min(wh, ty2 - wy1), max(0, tx1 - wx1) : min(ww, tx2 - wx1)] = True

    union_mask = np.zeros((wh, ww), dtype=np.uint8)
    bright_votes = 0.0
    dark_votes = 0.0
    bg_samples_bgr: List[np.ndarray] = []

    for tx1, ty1, tx2, ty2 in valid_boxes:
        lx1 = max(0, tx1 - wx1)
        ly1 = max(0, ty1 - wy1)
        lx2 = min(ww, tx2 - wx1)
        ly2 = min(wh, ty2 - wy1)
        tw, th = lx2 - lx1, ly2 - ly1
        if tw < 3 or th < 3:
            continue

        # Sample a 7px ring immediately outside this text box (excluding all text boxes!)
        ring = 7
        rx1 = max(0, lx1 - ring)
        ry1 = max(0, ly1 - ring)
        rx2 = min(ww, lx2 + ring)
        ry2 = min(wh, ly2 + ring)

        ring_mask = np.zeros((wh, ww), dtype=bool)
        ring_mask[ry1:ry2, rx1:rx2] = True
        ring_mask &= ~all_tb_mask

        if np.count_nonzero(ring_mask) >= 16:
            bg_bgr_arr = work_bgr[ring_mask]
            bg_gray_val = float(np.median(work_gray[ring_mask]))
            bg_min_val = float(np.median(work_min_rgb[ring_mask]))
            bg_lab_val = np.median(work_lab[ring_mask], axis=0)
            bg_samples_bgr.append(np.median(bg_bgr_arr, axis=0))
        else:
            patch_bgr = work_bgr[ly1:ly2, lx1:lx2]
            patch_lab = work_lab[ly1:ly2, lx1:lx2]
            med_bgr, bg_lab_val, _, _, _ = _estimate_bg_from_pixels(
                patch_bgr.reshape(-1, 3), patch_lab.reshape(-1, 3)
            )
            bg_gray_val = float(0.114 * med_bgr[0] + 0.587 * med_bgr[1] + 0.299 * med_bgr[2])
            bg_min_val = float(np.min(med_bgr))
            bg_samples_bgr.append(med_bgr.astype(np.float32))

        # Determine text polarity (bright/white text vs dark text) locally for THIS line!
        inner_gray = work_gray[ly1:ly2, lx1:lx2]
        inner_min = work_min_rgb[ly1:ly2, lx1:lx2]

        bright_diff = float(np.percentile(inner_gray, 97.0)) - bg_gray_val
        dark_diff = bg_gray_val - float(np.percentile(inner_gray, 3.0))
        white_on_color = (float(np.percentile(inner_min, 97.0)) - bg_min_val) >= 52.0

        is_bright_text = white_on_color or (bright_diff > dark_diff * 1.05 and bright_diff >= 32.0)
        area_w = float(tw * th)
        if is_bright_text:
            bright_votes += area_w
        else:
            dark_votes += area_w

        # Segment strokes inside slightly padded text box (captures drop-shadows & glowing halos!)
        pad = max(4, min(9, th // 5))
        px1 = max(0, lx1 - pad)
        py1 = max(0, ly1 - pad)
        px2 = min(ww, lx2 + pad)
        py2 = min(wh, ly2 + pad)

        p_gray = work_gray[py1:py2, px1:px2]
        p_min = work_min_rgb[py1:py2, px1:px2]
        p_lab = work_lab[py1:py2, px1:px2]
        p_dist = np.linalg.norm(p_lab - bg_lab_val[None, None, :], axis=2)

        ph, pw = p_gray.shape[:2]
        blk = max(11, (min(ph, pw) // 3) | 1)
        if blk > min(ph, pw):
            blk = max(3, (min(ph, pw) - 1) | 1)
        p_gray_u8 = p_gray.astype(np.uint8)

        if is_bright_text:
            # Catches white text on black smoke AND white text on bright glowing cyan/blue/red windows!
            m_lum = p_gray > (bg_gray_val + 24.0)
            m_white = p_min > (bg_min_val + 24.0)
            adapt = cv2.adaptiveThreshold(
                p_gray_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, -8
            ) > 0
            gate = (p_gray > (bg_gray_val + 14.0)) | (p_min > (bg_min_val + 14.0))
            local_mask = ((m_lum | m_white | (adapt & gate))).astype(np.uint8) * 255
        else:
            m_lum = p_gray < (bg_gray_val - 24.0)
            m_col = p_dist > 22.0
            adapt = cv2.adaptiveThreshold(
                p_gray_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 8
            ) > 0
            gate = (p_gray < (bg_gray_val - 12.0)) | (p_dist > 14.0)
            local_mask = ((m_lum | (m_col & gate) | (adapt & gate))).astype(np.uint8) * 255

        # Close internal letter holes & dilate generously to wipe out dark outlines / drop-shadows / halos
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, k5)
        dil_iters = 2 if th >= 24 else 1
        local_mask = cv2.dilate(local_mask, k5, iterations=dil_iters)

        # Zero-survivor guarantee: if stroke segmentation missed most of a known CRAFT text box,
        # directly mask the inner text box so original text can NEVER survive underneath replacement text!
        inner_slice = local_mask[(ly1 - py1) : (ly2 - py1), (lx1 - px1) : (lx2 - px1)]
        if inner_slice.size > 0 and (np.count_nonzero(inner_slice) / float(inner_slice.size)) < 0.22:
            local_mask[(ly1 - py1) : (ly2 - py1), (lx1 - px1) : (lx2 - px1)] = 255
            local_mask = cv2.dilate(local_mask, k5, iterations=1)

        # Restrict strictly to padded box (protects outer frames/panel borders)
        union_mask[py1:py2, px1:px2] = cv2.bitwise_or(union_mask[py1:py2, px1:px2], local_mask)

    pixels = int(np.count_nonzero(union_mask))
    if pixels > 0:
        # Smooth Telea inpainting strictly inside the text-line mask
        inpainted = cv2.inpaint(work_bgr, union_mask, inpaintRadius=8, flags=cv2.INPAINT_TELEA)
        img_bgr[wy1:wy2, wx1:wx2] = np.where(union_mask[:, :, None] > 0, inpainted, work_bgr)

    if bg_samples_bgr:
        med_bg = np.median(np.stack(bg_samples_bgr, axis=0), axis=0).astype(np.uint8)
        bg_rgb = [int(med_bg[2]), int(med_bg[1]), int(med_bg[0])]
    else:
        bg_rgb = [25, 28, 35] if bright_votes >= dark_votes else [255, 255, 255]

    # Match replacement text polarity directly to the original text polarity (white-on-blue stays white!)
    is_dark = (bright_votes >= dark_votes) if (bright_votes + dark_votes) > 0 else _wcag_is_dark(*bg_rgb)

    # Center replacement text right over where the erased original text lived (with gentle breathing room,
    # staying clear of outer window borders / white outside margins!)
    uw = max(12, ux2 - ux1)
    uh = max(12, uy2 - uy1)
    exp_x = max(8, int(round(uw * 0.10)))
    exp_y = max(6, int(round(uh * 0.16)))
    # Clamp gently within bubble interior (leaving 10px margin from bubble outer edge to protect glowing borders)
    clamp_x1 = min(ux1, bx1 + max(6, int((bx2 - bx1) * 0.05)))
    clamp_y1 = min(uy1, by1 + max(6, int((by2 - by1) * 0.06)))
    clamp_x2 = max(ux2, bx2 - max(6, int((bx2 - bx1) * 0.05)))
    clamp_y2 = max(uy2, by2 - max(6, int((by2 - by1) * 0.06)))

    tb_x1 = max(clamp_x1, ux1 - exp_x)
    tb_y1 = max(clamp_y1, uy1 - exp_y)
    tb_x2 = min(clamp_x2, ux2 + exp_x)
    tb_y2 = min(clamp_y2, uy2 + exp_y)

    text_box = [
        max(0, min(img_w - 12, tb_x1)),
        max(0, min(img_h - 12, tb_y1)),
        max(12, min(img_w, tb_x2)),
        max(12, min(img_h, tb_y2)),
    ]
    return bg_rgb, is_dark, pixels, text_box


def _build_borderless_text_mask(
    roi_bgr: np.ndarray,
    bg_lab: np.ndarray,
    bg_lum: float,
    is_dark: bool,
    bg_mad: float,
) -> np.ndarray:
    """Fallback stroke mask for borderless bubbles when no CRAFT ocr_boxes were provided."""
    h, w = roi_bgr.shape[:2]
    if h < 6 or w < 6:
        return np.zeros((h, w), dtype=np.uint8)

    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist_lab = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=2)

    color_thresh = max(20.0, min(55.0, 22.0 + bg_mad * 2.2))
    color_mask = (dist_lab > color_thresh).astype(np.uint8) * 255

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    min_rgb = np.min(roi_bgr, axis=2)
    block_size = max(11, (min(h, w) // 6) | 1)
    if block_size > min(h, w):
        block_size = max(3, (min(h, w) - 1) | 1)

    if is_dark:
        lum_thresh = min(205.0, max(bg_lum + 36.0, 72.0) if bg_lum < 65.0 else (bg_lum + 38.0))
        bright_gate = ((gray.astype(np.float32) > lum_thresh) | (min_rgb > 165)).astype(np.uint8) * 255
        adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, -10)
        combined = cv2.bitwise_and(cv2.bitwise_or(color_mask, adapt), bright_gate)
    else:
        adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 11)
        combined = cv2.bitwise_or(color_mask, cv2.bitwise_and(adapt, (dist_lab > 12.0).astype(np.uint8) * 255))

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k3)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    clean_mask = np.zeros((h, w), dtype=np.uint8)

    for lbl in range(1, num_labels):
        cx = stats[lbl, cv2.CC_STAT_LEFT]
        cy = stats[lbl, cv2.CC_STAT_TOP]
        cw = stats[lbl, cv2.CC_STAT_WIDTH]
        ch = stats[lbl, cv2.CC_STAT_HEIGHT]
        area = stats[lbl, cv2.CC_STAT_AREA]

        if area < 3 or area > (h * w * 0.55):
            continue

        touches_border = (cx <= 0) or (cy <= 0) or (cx + cw >= w) or (cy + ch >= h)
        if touches_border:
            if is_dark:
                # Reject exterior white panel corners / frame bars touching the outer ROI edges
                is_frame_or_corner = (cw >= w * 0.65) or (ch >= h * 0.65) or (area >= h * w * 0.14)
            else:
                # On light borderless text (e.g. narrow vertical kanji columns), only reject full-span
                # panel frame bars or large corner wedges, not centered glyphs clipping one edge.
                touches_horiz = (cx <= 0) or (cx + cw >= w)
                touches_vert = (cy <= 0) or (cy + ch >= h)
                is_frame_or_corner = (
                    (cw >= w * 0.88)
                    or (ch >= h * 0.88)
                    or (area >= h * w * 0.30)
                    or (touches_horiz and touches_vert and area >= h * w * 0.14)
                )
            if is_frame_or_corner:
                continue

        clean_mask[labels == lbl] = 255

    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(clean_mask, k_dil, iterations=2 if is_dark else 1)
    if not is_dark:
        dilated = cv2.dilate(dilated, k3, iterations=1)
    return dilated


class InpaintingService:
    """Removes original comic text cleanly via framed-interior + CRAFT-guided surgical inpainting."""

    def inpaint_bubbles(
        self,
        image: Image.Image,
        bubbles: List[BubbleResult],
    ) -> Tuple[Image.Image, Dict[int, InpaintMetadata], float]:
        t0 = time.perf_counter()
        rgb = np.array(image.convert("RGB"))
        img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        img_h, img_w = img_bgr.shape[:2]

        metadata: Dict[int, InpaintMetadata] = {}

        for bubble in bubbles:
            x1, y1, x2, y2 = bubble.bbox
            x1 = max(0, min(img_w - 1, int(x1)))
            y1 = max(0, min(img_h - 1, int(y1)))
            x2 = max(x1 + 1, min(img_w, int(x2)))
            y2 = max(y1 + 1, min(img_h, int(y2)))
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < 8 or box_h < 8:
                continue

            ocr_boxes = list(getattr(bubble, "ocr_boxes", None) or [])

            # 1. Try framed-bubble interior segmentation (validated against ocr_boxes so partial sub-patches never win!)
            framed = _segment_framed_interior(img_bgr, [x1, y1, x2, y2], ocr_boxes=ocr_boxes)
            if framed is not None:
                safe_interior, smooth_bg = framed
                roi = img_bgr[y1:y2, x1:x2]

                inscribed = _largest_inscribed_rectangle(safe_interior)
                text_box = (
                    [x1 + inscribed[0], y1 + inscribed[1], x1 + inscribed[2], y1 + inscribed[3]]
                    if inscribed is not None
                    else None
                )

                if bubble.skipped:
                    roi_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
                    s_mask = (smooth_bg > 0) if np.count_nonzero(smooth_bg) >= 20 else (safe_interior > 0)
                    bg_bgr, _, is_dark, _, _ = _estimate_bg_from_pixels(roi[s_mask], roi_lab[s_mask])
                    metadata[bubble.id] = InpaintMetadata(
                        bg_color_rgb=[int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])],
                        is_dark_bubble=is_dark,
                        pixels_inpainted=0,
                        text_box=text_box,
                    )
                    continue

                cleaned_roi, bg_bgr, is_dark, pixels = _clean_framed_bubble(roi, safe_interior, smooth_bg)
                if pixels > 0:
                    img_bgr[y1:y2, x1:x2] = cleaned_roi

                metadata[bubble.id] = InpaintMetadata(
                    bg_color_rgb=[int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])],
                    is_dark_bubble=is_dark,
                    pixels_inpainted=pixels,
                    text_box=text_box,
                )
                continue

            # 2. Borderless / smoky / glowing system window with CRAFT ocr_boxes -> SURGICAL per-line erasure!
            if not bubble.skipped and ocr_boxes:
                bg_rgb, is_dark, pixels, text_box = _inpaint_via_ocr_boxes(
                    img_bgr, [x1, y1, x2, y2], ocr_boxes
                )
                metadata[bubble.id] = InpaintMetadata(
                    bg_color_rgb=bg_rgb,
                    is_dark_bubble=is_dark,
                    pixels_inpainted=pixels,
                    text_box=text_box,
                )
                continue

            # 3. Fallback for borderless bubbles without ocr_boxes (e.g. skipped bubbles or standalone calls)
            pad = 4
            rx1 = max(0, x1 - pad)
            ry1 = max(0, y1 - pad)
            rx2 = min(img_w, x2 + pad)
            ry2 = min(img_h, y2 + pad)
            roi = img_bgr[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue

            bg_bgr, bg_lab, is_dark, bg_mad, bg_p90 = _estimate_borderless_background(roi)
            bg_rgb = [int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])]
            bg_lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]

            if bubble.skipped:
                metadata[bubble.id] = InpaintMetadata(
                    bg_color_rgb=bg_rgb,
                    is_dark_bubble=is_dark,
                    pixels_inpainted=0,
                    text_box=None,
                )
                continue

            text_mask = _build_borderless_text_mask(
                roi,
                bg_lab=bg_lab,
                bg_lum=bg_lum,
                is_dark=is_dark,
                bg_mad=bg_mad,
            )
            pixels = int(np.count_nonzero(text_mask))
            if pixels > 0:
                is_solid_canvas = (bg_mad < 4.5) and (bg_p90 < 10.5)
                if is_solid_canvas:
                    alpha = cv2.GaussianBlur(text_mask.astype(np.float32) / 255.0, (3, 3), 0)
                    alpha = np.where(text_mask > 0, 1.0, alpha)[:, :, None]
                    fill_layer = np.empty_like(roi, dtype=np.float32)
                    fill_layer[:, :] = bg_bgr.astype(np.float32)
                    inpainted_roi = (
                        roi.astype(np.float32) * (1.0 - alpha) + fill_layer * alpha
                    ).clip(0, 255).astype(np.uint8)
                else:
                    inpainted_roi = cv2.inpaint(roi, text_mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
                img_bgr[ry1:ry2, rx1:rx2] = inpainted_roi

            margin_x = max(4, int(round(box_w * 0.06)))
            margin_y = max(4, int(round(box_h * 0.06)))
            borderless_text_box = [
                x1 + margin_x,
                y1 + margin_y,
                max(x1 + margin_x + 12, x2 - margin_x),
                max(y1 + margin_y + 12, y2 - margin_y),
            ]

            metadata[bubble.id] = InpaintMetadata(
                bg_color_rgb=bg_rgb,
                is_dark_bubble=is_dark,
                pixels_inpainted=pixels,
                text_box=borderless_text_box,
            )

        inpaint_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clean_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(clean_rgb), metadata, inpaint_ms


inpainting_service = InpaintingService()
