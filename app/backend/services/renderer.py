"""Smart Comic Text Renderer (Interior Safe Box, Balanced Line Wrapping, Pixel-Accurate Centering)."""

from __future__ import annotations

import math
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


@lru_cache(maxsize=96)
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
    """Break a single word that exceeds max_width into fitting chunks (hyphenated when possible)."""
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


def _wrap_balanced_words(
    words: List[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
) -> Optional[List[str]]:
    """Use dynamic programming to wrap words into visually balanced comic lines (avoids orphan words).

    Returns None if any single word exceeds max_width.
    """
    n = len(words)
    if n == 0:
        return []
    if n == 1:
        return words if _measure_text_width(font, words[0]) <= max_width else None

    word_widths = [_measure_text_width(font, w) for w in words]
    if any(w > max_width for w in word_widths):
        return None
    space_w = _measure_text_width(font, " ")

    # First find greedy line count so we keep minimum line count while balancing line widths
    greedy_lines = 1
    cur = word_widths[0]
    for w in word_widths[1:]:
        if cur + space_w + w <= max_width:
            cur += space_w + w
        else:
            greedy_lines += 1
            cur = w

    if greedy_lines <= 1:
        return [" ".join(words)]

    # DP over (line_count, word_index) minimizing variance of line widths around ideal mean width
    total_text_w = sum(word_widths) + space_w * (n - 1)
    ideal_w = min(max_width, total_text_w / float(greedy_lines))

    # Precompute line widths line_w[i][j] for words[i:j]
    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(greedy_lines + 1)]
    parent = [[-1] * (n + 1) for _ in range(greedy_lines + 1)]
    dp[0][0] = 0.0

    for k in range(1, greedy_lines + 1):
        for j in range(k, n + 1):
            w_acc = 0.0
            for i in range(j - 1, k - 2, -1):
                w_acc = word_widths[i] if i == j - 1 else (word_widths[i] + space_w + w_acc)
                if w_acc > max_width:
                    break
                if dp[k - 1][i] == inf:
                    continue
                # Penalize deviation from ideal balanced width + discourage lonely 1-word orphan last line
                diff = w_acc - ideal_w
                cost = diff * diff
                if k == greedy_lines and (j - i) == 1 and w_acc < ideal_w * 0.45:
                    cost += (ideal_w * 0.40) ** 2
                total_cost = dp[k - 1][i] + cost
                if total_cost < dp[k][j]:
                    dp[k][j] = total_cost
                    parent[k][j] = i

    if dp[greedy_lines][n] == inf:
        return None

    lines: List[str] = []
    idx = n
    for k in range(greedy_lines, 0, -1):
        prev = parent[k][idx]
        lines.append(" ".join(words[prev:idx]))
        idx = prev
    lines.reverse()
    return lines


def wrap_text_to_width(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
    allow_word_break: bool = False,
) -> List[str]:
    """Pixel-accurate balanced comic word wrapping using actual rendered glyph widths."""
    lines: List[str] = []
    paragraphs = text.replace("\r\n", "\n").split("\n")

    for para in paragraphs:
        words = para.strip().split()
        if not words:
            if len(paragraphs) > 1:
                lines.append("")
            continue

        balanced = _wrap_balanced_words(words, font, max_width)
        if balanced is not None:
            lines.extend(balanced)
            continue

        # Fallback greedy wrap (with optional mid-word break for extreme narrow bubbles)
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


def _measure_block_metrics(
    lines: List[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    size: int,
    line_spacing: float,
    stroke_w: int,
) -> Tuple[float, float, int, int]:
    """Return (max_line_w, total_visual_h, line_step, top_bearing) using actual glyph bboxes."""
    if not lines:
        return 0.0, 0.0, max(1, size), 0

    ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (size, int(size * 0.25))
    glyph_h = max(1, ascent + descent)
    line_step = max(1, int(round(glyph_h * line_spacing)))

    max_line_w = 0.0
    first_top: Optional[int] = None
    last_bottom: int = glyph_h

    for idx, ln in enumerate(lines):
        if not ln:
            continue
        bb = font.getbbox(ln, stroke_width=stroke_w)
        lw = float(bb[2] - bb[0])
        if lw > max_line_w:
            max_line_w = lw
        if first_top is None:
            first_top = int(bb[1])
        last_bottom = idx * line_step + int(bb[3])

    top_bearing = first_top if first_top is not None else 0
    total_visual_h = float(max(1, last_bottom - top_bearing))
    return max_line_w, total_visual_h, line_step, top_bearing


def _stroke_width_for(size: int, is_dark: bool) -> int:
    if is_dark:
        return 2 if size >= 22 else 1
    return 1


def _layout_fits(
    text: str,
    font_path_str: str,
    size: int,
    safe_w: int,
    safe_h: int,
    line_spacing: float = 1.18,
    allow_word_break: bool = False,
    is_dark: bool = False,
) -> Tuple[bool, List[str], int, int, float]:
    font = _get_font(font_path_str, size)
    stroke_w = _stroke_width_for(size, is_dark)
    usable_w = max(8.0, float(safe_w) - 2.0 * stroke_w)
    lines = wrap_text_to_width(text, font, max_width=usable_w, allow_word_break=allow_word_break)
    if not lines:
        return True, [], max(1, size), 0, 0.0

    max_line_w, total_visual_h, line_step, top_bearing = _measure_block_metrics(
        lines, font, size, line_spacing=line_spacing, stroke_w=stroke_w
    )
    fits = (total_visual_h <= safe_h) and (max_line_w <= safe_w + 1.0)
    return fits, lines, line_step, top_bearing, total_visual_h


def find_optimal_font_layout(
    text: str,
    font_path_str: str,
    safe_w: int,
    safe_h: int,
    box_h: int,
    max_cap_px: int = 34,
    is_dark: bool = False,
) -> Tuple[int, List[str], int, int, float]:
    """Binary-search largest balanced readable font size in [11, max_cap_px] that fits the safe zone."""
    word_count = len(text.split())
    # Allow short 1–2 word punchy exclamations slightly larger, keep normal sentences harmonious
    height_ratio = 0.46 if word_count <= 2 else 0.36
    max_px = max(11, min(max_cap_px, int(round(max(safe_h, box_h * 0.7) * height_ratio))))

    # Pass 1: Airy, comfortable 1.18x line spacing in [11, max_px] keeping words whole
    lo, hi = 11, max_px
    best: Optional[Tuple[int, List[str], int, int, float]] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        fits, lines, line_step, top_b, vis_h = _layout_fits(
            text, font_path_str, mid, safe_w, safe_h, line_spacing=1.18, allow_word_break=False, is_dark=is_dark
        )
        if fits:
            best = (mid, lines, line_step, top_b, vis_h)
            lo = mid + 1
        else:
            hi = mid - 1

    if best is not None:
        return best

    # Pass 2: Slightly tighter 1.10x spacing down to 9px keeping words whole
    for size in (11, 10, 9):
        fits, lines, line_step, top_b, vis_h = _layout_fits(
            text, font_path_str, size, safe_w, safe_h, line_spacing=1.10, allow_word_break=False, is_dark=is_dark
        )
        if fits:
            return size, lines, line_step, top_b, vis_h

    # Pass 3: Last-resort 8px with word breaking for ultra-tiny bubbles
    _, lines, line_step, top_b, vis_h = _layout_fits(
        text, font_path_str, 8, safe_w, safe_h, line_spacing=1.08, allow_word_break=True, is_dark=is_dark
    )
    return 8, lines, line_step, top_b, vis_h


def _resolve_safe_box(
    bubble: BubbleResult | RerenderBubbleInput,
    img_w: int,
    img_h: int,
    relax: bool = False,
) -> Tuple[int, int, int, int]:
    """Compute safe rendering rectangle using exact interior text_box when available."""
    tb = getattr(bubble, "text_box", None)
    if tb and len(tb) == 4:
        tx1, ty1, tx2, ty2 = [int(v) for v in tb]
        tw = max(1, tx2 - tx1)
        th = max(1, ty2 - ty1)
        # text_box is already inscribed inside the safe bubble contour -> only need subtle breathing margin
        pad_ratio = 0.03 if relax else 0.06
        mx = max(2, int(round(tw * pad_ratio)))
        my = max(2, int(round(th * pad_ratio)))
        sx1 = max(0, min(img_w - 12, tx1 + mx))
        sy1 = max(0, min(img_h - 12, ty1 + my))
        sx2 = max(sx1 + 12, min(img_w, tx2 - mx))
        sy2 = max(sy1 + 12, min(img_h, ty2 - my))
        return sx1, sy1, sx2, sy2

    x1, y1, x2, y2 = [int(v) for v in bubble.bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_ratio = 0.08 if relax else 0.13
    mx = max(4, int(round(bw * pad_ratio)))
    my = max(4, int(round(bh * pad_ratio)))
    sx1 = max(0, min(img_w - 16, x1 + mx))
    sy1 = max(0, min(img_h - 14, y1 + my))
    sx2 = max(sx1 + 16, min(img_w, x2 - mx))
    sy2 = max(sy1 + 14, min(img_h, y2 - my))
    return sx1, sy1, sx2, sy2


def _choose_ink_colors(bubble: BubbleResult | RerenderBubbleInput) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Select crisp, high-contrast text fill and subtle readability stroke."""
    bg = getattr(bubble, "bg_color", [255, 255, 255])
    r, g, b = (int(bg[0]), int(bg[1]), int(bg[2])) if len(bg) >= 3 else (255, 255, 255)

    if bubble.is_dark_bubble:
        # Crisp off-white text + subtly darkened bubble-tinted outline (avoids harsh sticker look)
        stroke = (max(8, int(r * 0.25)), max(8, int(g * 0.25)), max(12, int(b * 0.25)))
        return (252, 253, 255), stroke

    # Crisp deep charcoal ink + clean subtle light halo matching bubble tint
    stroke = (min(255, int(r * 0.35 + 166)), min(255, int(g * 0.35 + 166)), min(255, int(b * 0.35 + 166)))
    return (18, 20, 26), stroke


_LATIN_RENDER_PUNCT_MAP = str.maketrans(
    {
        "\u30fb": " · ",
        "\u3001": ", ",
        "\u3002": ". ",
        "\u300c": '"',
        "\u300d": '"',
        "\u300e": '"',
        "\u300f": '"',
        "\uff01": "!",
        "\uff1f": "?",
        "\uff1a": ":",
        "\uff0c": ",",
        "\uff0e": ".",
        "\u3000": " ",
    }
)


def _sanitize_render_text(text: str) -> str:
    """Replace CJK punctuation absent from Latin comic fonts so glyphs never render as tofu boxes."""
    cleaned = text.translate(_LATIN_RENDER_PUNCT_MAP)
    return "\n".join(" ".join(line.split()) for line in cleaned.replace("\r\n", "\n").split("\n")).strip()


class TextRendererService:
    """Renders translated text cleanly and readably into inpainted comic bubbles."""

    def render_bubbles(
        self,
        inpainted_image: Image.Image,
        bubbles: Sequence[BubbleResult | RerenderBubbleInput],
    ) -> Tuple[Image.Image, Dict[int, int], float]:
        t0 = time.perf_counter()
        canvas = inpainted_image.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        img_w, img_h = canvas.size

        font_path = resolve_font_path()
        font_path_str = str(font_path) if font_path else ""
        font_sizes: Dict[int, int] = {}

        # Page-harmonized max font cap so short bubbles don't look disproportionately giant next to normal ones
        page_cap_px = max(24, min(36, int(round(img_w * 0.036))))

        for bubble in bubbles:
            if bubble.skipped:
                continue
            text = _sanitize_render_text(bubble.translated_text or "")
            if not text:
                continue

            x1, y1, x2, y2 = bubble.bbox
            box_h = max(1, y2 - y1)

            sx1, sy1, sx2, sy2 = _resolve_safe_box(bubble, img_w, img_h, relax=False)
            safe_w = max(12, sx2 - sx1)
            safe_h = max(12, sy2 - sy1)

            font_size, lines, line_step, top_bearing, visual_h = find_optimal_font_layout(
                text=text,
                font_path_str=font_path_str,
                safe_w=safe_w,
                safe_h=safe_h,
                box_h=box_h,
                max_cap_px=page_cap_px,
                is_dark=bubble.is_dark_bubble,
            )

            # If a long translation squeezed below 13px, relax margin gently inside the safe interior box
            if font_size < 13:
                rx1, ry1, rx2, ry2 = _resolve_safe_box(bubble, img_w, img_h, relax=True)
                rw, rh = max(12, rx2 - rx1), max(12, ry2 - ry1)
                r_size, r_lines, r_step, r_top, r_vis = find_optimal_font_layout(
                    text=text,
                    font_path_str=font_path_str,
                    safe_w=rw,
                    safe_h=rh,
                    box_h=box_h,
                    max_cap_px=page_cap_px,
                    is_dark=bubble.is_dark_bubble,
                )
                if r_size > font_size:
                    sx1, sy1, sx2, sy2 = rx1, ry1, rx2, ry2
                    safe_w, safe_h = rw, rh
                    font_size, lines, line_step, top_bearing, visual_h = r_size, r_lines, r_step, r_top, r_vis

            font = _get_font(font_path_str, font_size)
            font_sizes[bubble.id] = font_size

            text_fill, stroke_fill = _choose_ink_colors(bubble)
            stroke_w = _stroke_width_for(font_size, bubble.is_dark_bubble)

            # True visual vertical centering (compensates for font ascender top bearing!)
            start_y = sy1 + (safe_h - visual_h) / 2.0 - top_bearing

            for idx, line in enumerate(lines):
                if not line:
                    continue
                bb = font.getbbox(line, stroke_width=stroke_w)
                line_w = float(bb[2] - bb[0])
                draw_x = sx1 + (safe_w - line_w) / 2.0 - float(bb[0])
                draw_y = start_y + idx * line_step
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
