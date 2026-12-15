"""Smart Comic Text Renderer (Elliptical Safe Zone, Binary-Search Font Size, Auto-Contrast)."""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from backend.config import FONTS_DIR
from backend.schemas import BubbleResult, RerenderBubbleInput


def resolve_font_path() -> Optional[Path]:
    """Find bundled comic font first, then clean cross-platform bold fallbacks."""
    candidates = [
        FONTS_DIR / "BalsamiqSans-Bold.ttf",
        FONTS_DIR / "ComicRelief-Bold.ttf",
        FONTS_DIR / "AnimeAce.ttf",
        FONTS_DIR / "NotoSans-Bold.ttf",
        FONTS_DIR / "ComicNeue-Bold.ttf",
    ]
    if FONTS_DIR.exists():
        for extra in sorted(FONTS_DIR.glob("*.ttf")):
            if extra not in candidates:
                candidates.append(extra)
        for extra in sorted(FONTS_DIR.glob("*.otf")):
            if extra not in candidates:
                candidates.append(extra)

    # System fallbacks (Windows & Linux)
    candidates.extend(
        [
            Path("C:/Windows/Fonts/comicbd.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ]
    )

    for path in candidates:
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=64)
def _get_font(font_path_str: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path_str:
        try:
            return ImageFont.truetype(font_path_str, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _measure_text_width(font: ImageFont.FreeTypeFont | ImageFont.ImageFont, text: str) -> float:
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = font.getbbox(text)
    return float(bbox[2] - bbox[0])


def _break_long_word(
    word: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> List[str]:
    """Break a single word that exceeds max_width into fitting chunks."""
    if not word:
        return []
    chunks: List[str] = []
    current = ""
    for ch in word:
        candidate = current + ch
        if current and _measure_text_width(font, candidate) > max_width:
            chunks.append(current)
            current = ch
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def wrap_text_to_width(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
    allow_word_break: bool = False,
) -> List[str]:
    """Pixel-accurate word wrapping using actual rendered glyph widths."""
    lines: List[str] = []
    paragraphs = text.replace("\r\n", "\n").split("\n")

    for para in paragraphs:
        words = para.strip().split()
        if not words:
            if len(paragraphs) > 1:
                lines.append("")
            continue

        current_line = ""
        for word in words:
            if _measure_text_width(font, word) > max_width:
                if current_line:
                    lines.append(current_line)
                    current_line = ""
                if allow_word_break:
                    broken = _break_long_word(word, font, max_width)
                    lines.extend(broken[:-1])
                    current_line = broken[-1] if broken else ""
                else:
                    # Keep the word intact so _layout_fits rejects oversized fonts
                    lines.append(word)
                continue

            candidate = word if not current_line else f"{current_line} {word}"
            if _measure_text_width(font, candidate) <= max_width:
                current_line = candidate
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word

        if current_line:
            lines.append(current_line)

    return lines


def _layout_fits(
    text: str,
    font_path_str: str,
    size: int,
    safe_w: int,
    safe_h: int,
    line_spacing: float = 1.12,
    allow_word_break: bool = False,
) -> Tuple[bool, List[str], int]:
    font = _get_font(font_path_str, size)
    lines = wrap_text_to_width(text, font, max_width=float(safe_w), allow_word_break=allow_word_break)
    if not lines:
        return True, [], 0

    ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (size, int(size * 0.25))
    line_h = max(1, int(round((ascent + descent) * line_spacing)))
    total_h = line_h * len(lines) - int(round((ascent + descent) * (line_spacing - 1.0)))

    max_line_w = max((_measure_text_width(font, ln) for ln in lines), default=0.0)
    fits = (total_h <= safe_h) and (max_line_w <= safe_w + 1.0)
    return fits, lines, line_h


def find_optimal_font_layout(
    text: str,
    font_path_str: str,
    safe_w: int,
    safe_h: int,
    box_h: int,
) -> Tuple[int, List[str], int]:
    """Binary-search largest font size in [10, min(42, 0.45*box_h)] that fits the safe zone.

    Keeps whole words intact during binary search; only falls back to tighter sizes (9px/8px)
    or mid-word breaking if a word is physically wider than safe_w even at 8px.
    """
    min_px = 10
    max_px = max(min_px, min(42, int(box_h * 0.45)))

    lo, hi = min_px, max_px
    best_size: Optional[int] = None
    best_lines: List[str] = []
    best_line_h: int = 12

    while lo <= hi:
        mid = (lo + hi) // 2
        fits, lines, line_h = _layout_fits(
            text, font_path_str, mid, safe_w, safe_h, line_spacing=1.12, allow_word_break=False
        )
        if fits:
            best_size = mid
            best_lines = lines
            best_line_h = line_h
            lo = mid + 1
        else:
            hi = mid - 1

    if best_size is not None:
        return best_size, best_lines, best_line_h

    # Tight fallback down to 8px keeping words whole first
    for size in (9, 8):
        fits, lines, line_h = _layout_fits(
            text, font_path_str, size, safe_w, safe_h, line_spacing=1.08, allow_word_break=False
        )
        if fits:
            return size, lines, line_h

    # Last-resort fallback: allow breaking ultra-long words only at 8px
    _, lines, line_h = _layout_fits(
        text, font_path_str, 8, safe_w, safe_h, line_spacing=1.08, allow_word_break=True
    )
    return 8, lines, line_h


class TextRendererService:
    """Renders translated text cleanly into inpainted comic bubbles."""

    def render_bubbles(
        self,
        inpainted_image: Image.Image,
        bubbles: Sequence[BubbleResult | RerenderBubbleInput],
    ) -> Tuple[Image.Image, Dict[int, int], float]:
        t0 = time.perf_counter()
        canvas = inpainted_image.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)

        font_path = resolve_font_path()
        font_path_str = str(font_path) if font_path else ""
        font_sizes: Dict[int, int] = {}

        for bubble in bubbles:
            if bubble.skipped:
                continue
            text = (bubble.translated_text or "").strip()
            if not text:
                continue

            x1, y1, x2, y2 = bubble.bbox
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)

            # Elliptical inner safe zone (14% inset, min 4px)
            margin_x = max(4, int(round(box_w * 0.14)))
            margin_y = max(4, int(round(box_h * 0.14)))
            safe_w = max(16, box_w - 2 * margin_x)
            safe_h = max(14, box_h - 2 * margin_y)

            safe_x1 = x1 + (box_w - safe_w) // 2
            safe_y1 = y1 + (box_h - safe_h) // 2

            font_size, lines, line_h = find_optimal_font_layout(
                text=text,
                font_path_str=font_path_str,
                safe_w=safe_w,
                safe_h=safe_h,
                box_h=box_h,
            )
            font = _get_font(font_path_str, font_size)
            font_sizes[bubble.id] = font_size

            # Auto-contrast ink & subtle readability stroke
            if bubble.is_dark_bubble:
                text_fill = (255, 255, 255)
                stroke_fill = (17, 17, 17)
                stroke_w = 2 if font_size >= 14 else 1
            else:
                text_fill = (17, 17, 17)
                stroke_fill = (255, 255, 255)
                stroke_w = 1

            total_block_h = line_h * len(lines)
            start_y = safe_y1 + max(0, (safe_h - total_block_h) // 2)

            for idx, line in enumerate(lines):
                if not line:
                    continue
                line_w = _measure_text_width(font, line)
                draw_x = safe_x1 + max(0.0, (safe_w - line_w) / 2.0)
                draw_y = start_y + idx * line_h
                draw.text(
                    (draw_x, draw_y),
                    line,
                    font=font,
                    fill=text_fill,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_fill,
                )

        render_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return canvas, font_sizes, render_ms


renderer_service = TextRendererService()
