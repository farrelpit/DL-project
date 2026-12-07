"""Bubble-Aware Text Masking and OpenCV Telea Inpainting service."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.schemas import BubbleResult


@dataclass
class InpaintMetadata:
    bg_color_rgb: List[int]
    is_dark_bubble: bool
    pixels_inpainted: int


def _estimate_bubble_background(roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Estimate background color from an elliptical inner ring inside the bubble crop.

    Using an elliptical ring avoids both outer corners (which may fall outside oval bubbles)
    and center text strokes, making color estimation reliable across Manga, Manhwa, and Comics.
    """
    h, w = roi_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ry, rx = max(h / 2.0, 1.0), max(w / 2.0, 1.0)
    norm_r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    # Elliptical inner ring (radius 0.72 .. 0.94)
    ring_mask = (norm_r2 >= 0.72**2) & (norm_r2 <= 0.94**2)
    if np.count_nonzero(ring_mask) < 16:
        # Fallback for tiny bubbles: thin rectangular perimeter inside crop
        ring_mask = np.zeros((h, w), dtype=bool)
        t = max(1, min(h, w) // 10)
        ring_mask[:t, :] = True
        ring_mask[-t:, :] = True
        ring_mask[:, :t] = True
        ring_mask[:, -t:] = True

    ring_bgr = roi_bgr[ring_mask]
    bg_bgr = np.median(ring_bgr, axis=0).astype(np.uint8)

    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_lab = roi_lab[ring_mask]
    bg_lab = np.median(ring_lab, axis=0)
    ring_dist = np.linalg.norm(ring_lab - bg_lab, axis=1)
    ring_mad = float(np.median(ring_dist))

    b, g, r = float(bg_bgr[0]), float(bg_bgr[1]), float(bg_bgr[2])
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return bg_bgr, bg_lab, luminance, ring_mad


def _build_text_mask(
    roi_bgr: np.ndarray,
    bg_lab: np.ndarray,
    bg_lum: float,
    is_dark: bool,
    ring_mad: float,
) -> np.ndarray:
    """Segment interior text strokes while preserving outer bubble borders."""
    h, w = roi_bgr.shape[:2]
    if h < 6 or w < 6:
        return np.zeros((h, w), dtype=np.uint8)

    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist_lab = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=2)

    # Adaptive color-distance threshold scaled to bubble background texture variance
    color_thresh = max(20.0, min(55.0, 22.0 + ring_mad * 2.4))
    color_mask = (dist_lab > color_thresh).astype(np.uint8) * 255

    # Luminance adaptive threshold to catch crisp anti-aliased strokes
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    block_size = max(11, (min(h, w) // 6) | 1)
    if block_size > min(h, w):
        block_size = max(3, (min(h, w) - 1) | 1)

    if is_dark:
        # Bright text on dark/smoky bubble: require pixel luminance significantly brighter
        # than the dark background so colored artwork outside smoky edges is never smeared.
        lum_thresh = min(215.0, max(bg_lum + 55.0, 100.0) if bg_lum < 60.0 else (bg_lum + 45.0))
        bright_gate = (gray.astype(np.float32) > lum_thresh).astype(np.uint8) * 255
        adapt = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            -12,
        )
        combined = cv2.bitwise_and(cv2.bitwise_or(color_mask, adapt), bright_gate)
    else:
        # Dark text on light bubble
        adapt = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            12,
        )
        combined = cv2.bitwise_or(color_mask, cv2.bitwise_and(adapt, (dist_lab > 12.0).astype(np.uint8) * 255))

    # Remove connected components that look like bubble outlines or panel frames.
    # On dark/borderless bubbles with tight YOLO boxes, individual white letters often touch
    # the ROI boundary — so only reject border-touching components that are frame-sized!
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    clean_mask = np.zeros((h, w), dtype=np.uint8)

    for lbl in range(1, num_labels):
        cx = stats[lbl, cv2.CC_STAT_LEFT]
        cy = stats[lbl, cv2.CC_STAT_TOP]
        cw = stats[lbl, cv2.CC_STAT_WIDTH]
        ch = stats[lbl, cv2.CC_STAT_HEIGHT]
        area = stats[lbl, cv2.CC_STAT_AREA]

        if area < 3:
            continue
        # Guard against accidentally masking an entire background region if segmentation inverted
        if area > (h * w * 0.65):
            continue

        touches_border = (cx <= 0) or (cy <= 0) or (cx + cw >= w) or (cy + ch >= h)
        if touches_border:
            if is_dark:
                # For dark bubbles (white text on dark/smoky bg), only reject large frame-like shapes
                is_frame_like = (cw >= w * 0.65) or (ch >= h * 0.65) or (area >= h * w * 0.25)
                if is_frame_like:
                    continue
            else:
                # For light bubbles, protect the black bubble contour outline
                is_small_glyph = (cw < w * 0.28) and (ch < h * 0.35) and (area < h * w * 0.06)
                if not is_small_glyph:
                    continue

        clean_mask[labels == lbl] = 255

    # Dilate to swallow anti-aliasing halos around letter edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilate_iters = 3 if is_dark else 2
    dilated = cv2.dilate(clean_mask, kernel, iterations=dilate_iters)

    # Keep a 1px unmasked border around ROI only for light bubbles (protects black outline);
    # for dark bubbles, let Telea clean strokes right up to tight bbox edges.
    if not is_dark:
        dilated[0, :] = 0
        dilated[-1, :] = 0
        dilated[:, 0] = 0
        dilated[:, -1] = 0
    return dilated


class InpaintingService:
    """Removes original comic text inside detected bubbles via background-aware OpenCV Telea."""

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
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w < 8 or box_h < 8:
                continue

            # Preliminary background probe on full bbox to distinguish light vs dark/borderless bubbles
            probe_roi = img_bgr[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
            if probe_roi.size == 0:
                continue
            _, _, probe_lum, _ = _estimate_bubble_background(probe_roi)
            is_dark_probe = probe_lum < 128.0

            if is_dark_probe:
                # Dark/smoky bubbles often have tight YOLO boxes without a dark outline:
                # expand slightly (+4px) so letters touching the bbox edge are completely erased.
                pad = 4
                rx1 = max(0, x1 - pad)
                ry1 = max(0, y1 - pad)
                rx2 = min(img_w, x2 + pad)
                ry2 = min(img_h, y2 + pad)
            else:
                # Light bubbles: 3% inner inset protects the outer black bubble contour
                inset_x = max(2, int(round(box_w * 0.03)))
                inset_y = max(2, int(round(box_h * 0.03)))
                rx1 = max(0, min(img_w - 2, x1 + inset_x))
                ry1 = max(0, min(img_h - 2, y1 + inset_y))
                rx2 = max(rx1 + 2, min(img_w, x2 - inset_x))
                ry2 = max(ry1 + 2, min(img_h, y2 - inset_y))

            roi = img_bgr[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue

            bg_bgr, bg_lab, luminance, ring_mad = _estimate_bubble_background(roi)
            is_dark = luminance < 128.0
            bg_rgb = [int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0])]

            if bubble.skipped:
                # Fail-safe: never erase artwork on skipped/empty-OCR bubbles
                metadata[bubble.id] = InpaintMetadata(
                    bg_color_rgb=bg_rgb,
                    is_dark_bubble=is_dark,
                    pixels_inpainted=0,
                )
                continue

            text_mask = _build_text_mask(
                roi,
                bg_lab=bg_lab,
                bg_lum=luminance,
                is_dark=is_dark,
                ring_mad=ring_mad,
            )
            pixels = int(np.count_nonzero(text_mask))
            if pixels > 0:
                radius = 5 if is_dark else 4
                inpainted_roi = cv2.inpaint(roi, text_mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
                img_bgr[ry1:ry2, rx1:rx2] = inpainted_roi

            metadata[bubble.id] = InpaintMetadata(
                bg_color_rgb=bg_rgb,
                is_dark_bubble=is_dark,
                pixels_inpainted=pixels,
            )

        inpaint_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clean_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(clean_rgb), metadata, inpaint_ms


inpainting_service = InpaintingService()
