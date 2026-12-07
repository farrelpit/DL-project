"""Generate 3 copyright-free multi-domain comic demo pages (Manga JP, Manhwa KR, Western Comic EN).

Run from workspace root:
    app\\.venv\\Scripts\\python.exe app\\scripts\\generate_demo_samples.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image, ImageDraw, ImageFont

APP_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = APP_DIR / "assets" / "samples"
FONTS_DIR = APP_DIR / "assets" / "fonts"


def _pick_font(candidates: Iterable[Path], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _jp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _pick_font(
        [
            Path("C:/Windows/Fonts/YuGothB.ttc"),
            Path("C:/Windows/Fonts/msgothic.ttc"),
            Path("C:/Windows/Fonts/meiryob.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ],
        size,
    )


def _kr_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _pick_font(
        [
            Path("C:/Windows/Fonts/malgunbd.ttf"),
            Path("C:/Windows/Fonts/malgun.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        ],
        size,
    )


def _comic_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _pick_font(
        [
            FONTS_DIR / "ComicNeue-Bold.ttf",
            Path("C:/Windows/Fonts/comicbd.ttf"),
            FONTS_DIR / "NotoSans-Bold.ttf",
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
        size,
    )


def _draw_halftone_dots(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], step: int, r: int, color: Tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    for y in range(y1, y2, step):
        offset = (step // 2) if ((y // step) % 2 == 1) else 0
        for x in range(x1 + offset, x2, step):
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def _draw_vertical_jp(
    draw: ImageDraw.ImageDraw,
    columns: list[str],
    center_x: int,
    center_y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    col_spacing: int = 34,
    char_spacing: int = 32,
    fill: Tuple[int, int, int] = (15, 15, 15),
) -> None:
    """Draw right-to-left vertical Japanese text columns centered inside a manga bubble."""
    num_cols = len(columns)
    total_w = (num_cols - 1) * col_spacing
    start_x = center_x + total_w / 2.0

    for col_idx, col_text in enumerate(columns):
        cx = start_x - col_idx * col_spacing
        total_h = len(col_text) * char_spacing
        start_y = center_y - total_h / 2.0
        for row_idx, ch in enumerate(col_text):
            display_ch = "︱" if ch == "ー" else ch
            bbox = draw.textbbox((0, 0), display_ch, font=font)
            cw = bbox[2] - bbox[0]
            ch_h = bbox[3] - bbox[1]
            draw.text(
                (cx - cw / 2.0, start_y + row_idx * char_spacing + (char_spacing - ch_h) / 2.0 - bbox[1]),
                display_ch,
                font=font,
                fill=fill,
            )


def _draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    center_x: int,
    center_y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    line_gap: int = 8,
    fill: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    metrics = []
    for ln in lines:
        b = draw.textbbox((0, 0), ln, font=font)
        metrics.append((ln, b[2] - b[0], b[3] - b[1], b[1]))
    total_h = sum(m[2] for m in metrics) + line_gap * max(0, len(metrics) - 1)
    y = center_y - total_h / 2.0
    for ln, w, h, top_off in metrics:
        draw.text((center_x - w / 2.0, y - top_off), ln, font=font, fill=fill)
        y += h + line_gap


def generate_manga_jp(output_path: Path) -> None:
    """Generate a B&W Japanese Manga page with vertical speech bubbles & RTL layout."""
    w, h = 760, 1020
    img = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    # Top panel (dramatic sky + speed lines)
    p1 = (32, 32, w - 32, 500)
    draw.rectangle(p1, fill=(225, 225, 225), outline=(15, 15, 15), width=5)
    _draw_halftone_dots(draw, (38, 38, w - 38, 250), step=14, r=2, color=(175, 175, 175))
    # Action speed lines converging near center-bottom
    cx, cy = w // 2, 410
    for deg in range(0, 360, 9):
        rad = math.radians(deg)
        x1 = cx + int(math.cos(rad) * 145)
        y1 = cy + int(math.sin(rad) * 110)
        x2 = cx + int(math.cos(rad) * 420)
        y2 = cy + int(math.sin(rad) * 320)
        x2 = max(36, min(w - 36, x2))
        y2 = max(36, min(496, y2))
        if y1 < 496 and y1 > 36:
            draw.line([(x1, y1), (x2, y2)], fill=(95, 95, 95), width=2)
    # Stylized hero silhouette in top panel
    draw.ellipse([325, 260, 435, 375], fill=(35, 35, 35))
    draw.polygon([(270, 498), (335, 370), (425, 370), (490, 498)], fill=(28, 28, 28))

    # Bottom-right & bottom-left panels
    p2 = (390, 526, w - 32, h - 32)
    p3 = (32, 526, 366, h - 32)
    draw.rectangle(p2, fill=(235, 235, 235), outline=(15, 15, 15), width=5)
    draw.rectangle(p3, fill=(212, 212, 212), outline=(15, 15, 15), width=5)
    _draw_halftone_dots(draw, (38, 532, 360, h - 38), step=12, r=2, color=(165, 165, 165))
    # Simple character shoulder shapes
    draw.ellipse([545, 760, 645, 865], fill=(40, 40, 40))
    draw.polygon([(495, h - 34), (550, 860), (645, 860), (700, h - 34)], fill=(30, 30, 30))
    draw.ellipse([120, 775, 225, 880], fill=(50, 50, 50))
    draw.polygon([(70, h - 34), (125, 875), (225, 875), (280, h - 34)], fill=(38, 38, 38))

    # Bubble #1 (Top Right — RTL first)
    b1 = (500, 62, 692, 340)
    draw.polygon([(525, 285), (460, 330), (545, 315)], fill=(255, 255, 255), outline=(15, 15, 15))
    draw.ellipse(b1, fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_vertical_jp(draw, ["今日こそ", "決着を", "つけるぞ！"], 596, 200, _jp_font(28), col_spacing=38, char_spacing=34)

    # Bubble #2 (Top Left — RTL second)
    b2 = (66, 74, 246, 326)
    draw.polygon([(222, 275), (290, 325), (205, 305)], fill=(255, 255, 255), outline=(15, 15, 15))
    draw.ellipse(b2, fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_vertical_jp(draw, ["まだ", "諦めるな！"], 156, 200, _jp_font(28), col_spacing=42, char_spacing=36)

    # Bubble #3 (Bottom Right — RTL third)
    b3 = (414, 548, 616, 778)
    draw.ellipse(b3, fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_vertical_jp(draw, ["本当に", "勝てるのか？"], 515, 664, _jp_font(24), col_spacing=38, char_spacing=27)

    # Bubble #4 (Bottom Left — RTL fourth)
    b4 = (62, 552, 264, 780)
    draw.ellipse(b4, fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_vertical_jp(draw, ["信じて", "待っている。"], 163, 666, _jp_font(24), col_spacing=38, char_spacing=27)

    img.save(output_path, format="PNG")


def generate_manhwa_kr(output_path: Path) -> None:
    """Generate a full-color Korean Manhwa panel with light/dark bubbles & bottom edge banner."""
    w, h = 680, 1080
    img = Image.new("RGB", (w, h), (22, 30, 48))
    draw = ImageDraw.Draw(img)

    # Rich dusk gradient sky (Manhwa color style)
    for y in range(h):
        t = y / float(h)
        r = int(28 + 150 * (1 - t) ** 2)
        g = int(42 + 80 * (1 - t) * t * 2.5)
        b = int(78 + 95 * (1 - t))
        draw.line([(0, y), (w, y)], fill=(min(255, r), min(255, g), min(255, b)))

    # Glowing moon & stylized city skyline
    draw.ellipse([485, 90, 595, 200], fill=(254, 240, 199))
    buildings = [(0, 440, 110, 1080), (110, 520, 215, 1080), (215, 470, 345, 1080), (345, 560, 475, 1080), (475, 420, 680, 1080)]
    for bx1, by1, bx2, by2 in buildings:
        draw.rectangle([bx1, by1, bx2, by2], fill=(20, 27, 45), outline=(38, 50, 78), width=2)
        for wy in range(by1 + 25, by2 - 60, 36):
            for wx in range(bx1 + 18, bx2 - 20, 28):
                if (wx + wy) % 3 != 0:
                    draw.rectangle([wx, wy, wx + 12, wy + 18], fill=(245, 202, 105))

    # Bubble #1 (Wide rounded white Manhwa bubble)
    draw.rounded_rectangle([70, 88, 515, 232], radius=58, fill=(252, 253, 255), outline=(28, 35, 52), width=4)
    _draw_centered_lines(
        draw,
        ["잠깐만! 여기는 너무 위험해!"],
        292,
        160,
        _kr_font(28),
        fill=(18, 22, 32),
    )

    # Bubble #2 (Soft pastel-tinted Manhwa bubble)
    draw.rounded_rectangle([145, 385, 610, 535], radius=62, fill=(242, 247, 255), outline=(30, 41, 59), width=4)
    _draw_centered_lines(
        draw,
        ["걱정 마, 내가 끝까지", "지켜줄게."],
        378,
        460,
        _kr_font(28),
        line_gap=10,
        fill=(15, 23, 42),
    )

    # Bubble #3 (Dark narration box — tests auto-contrast white ink + stroke!)
    draw.rounded_rectangle([85, 690, 595, 845], radius=16, fill=(18, 22, 34), outline=(148, 163, 184), width=3)
    _draw_centered_lines(
        draw,
        ["그 순간, 세상의 모든 것이", "완전히 변하기 시작했다."],
        340,
        768,
        _kr_font(27),
        line_gap=10,
        fill=(248, 250, 252),
    )

    # Bottom 3% flat scanlator watermark banner (demonstrates Edge-Banner Filter toggle!)
    draw.rectangle([24, h - 34, w - 24, h - 6], fill=(15, 23, 42), outline=(71, 85, 105), width=1)
    _draw_centered_lines(
        draw,
        ["READ THIS CHAPTER AT DEMO-SCANS.ORG"],
        w // 2,
        h - 20,
        _comic_font(15),
        fill=(226, 232, 240),
    )

    img.save(output_path, format="PNG")


def generate_comic_en(output_path: Path) -> None:
    """Generate a vibrant full-color Western Comic page with ALL CAPS speech bubbles (LTR)."""
    w, h = 800, 1060
    img = Image.new("RGB", (w, h), (250, 247, 238))
    draw = ImageDraw.Draw(img)

    # Panel 1 (Top full width — vibrant blue/orange action scene)
    draw.rectangle([28, 28, w - 28, 495], fill=(42, 114, 198), outline=(15, 15, 15), width=6)
    draw.ellipse([260, 145, 540, 425], fill=(246, 173, 55), outline=(217, 72, 15), width=8)
    draw.ellipse([315, 200, 485, 370], fill=(254, 243, 199))
    _draw_halftone_dots(draw, (34, 34, w - 34, 150), step=14, r=3, color=(29, 86, 158))

    # Panel 2 (Bottom-left — warm comic crimson)
    draw.rectangle([28, 520, 392, h - 28], fill=(196, 58, 58), outline=(15, 15, 15), width=6)
    _draw_halftone_dots(draw, (34, 526, 386, h - 34), step=16, r=3, color=(158, 38, 38))
    draw.polygon([(90, h - 34), (175, 815), (275, 815), (345, h - 34)], fill=(30, 41, 59))
    draw.ellipse([175, 725, 270, 825], fill=(245, 208, 175), outline=(15, 15, 15), width=4)

    # Panel 3 (Bottom-right — teal/green comic tech lab)
    draw.rectangle([414, 520, w - 28, h - 28], fill=(24, 134, 128), outline=(15, 15, 15), width=6)
    _draw_halftone_dots(draw, (420, 526, w - 34, h - 34), step=16, r=3, color=(17, 102, 98))
    draw.polygon([(475, h - 34), (555, 825), (655, 825), (725, h - 34)], fill=(51, 65, 85))
    draw.ellipse([558, 730, 652, 830], fill=(238, 198, 165), outline=(15, 15, 15), width=4)

    # Bubble #1 (Top Left — LTR first)
    draw.polygon([(220, 215), (268, 268), (195, 228)], fill=(255, 255, 255), outline=(15, 15, 15))
    draw.ellipse([54, 56, 372, 232], fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_centered_lines(
        draw,
        ["HOLD ON! THE", "PORTAL IS OPENING!"],
        213,
        144,
        _comic_font(24),
        line_gap=8,
        fill=(17, 17, 17),
    )

    # Bubble #2 (Top Right — LTR second)
    draw.polygon([(565, 240), (508, 286), (590, 252)], fill=(255, 255, 255), outline=(15, 15, 15))
    draw.ellipse([442, 68, 756, 256], fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_centered_lines(
        draw,
        ["WE ONLY HAVE ONE", "CHANCE TO STOP IT!"],
        599,
        162,
        _comic_font(23),
        line_gap=8,
        fill=(17, 17, 17),
    )

    # Bubble #3 (Bottom Left — LTR third)
    draw.ellipse([52, 548, 368, 712], fill=(255, 253, 240), outline=(15, 15, 15), width=4)
    _draw_centered_lines(
        draw,
        ["ARE YOU SURE THIS", "PLAN WILL WORK?"],
        210,
        630,
        _comic_font(23),
        line_gap=8,
        fill=(17, 17, 17),
    )

    # Bubble #4 (Bottom Right — LTR fourth)
    draw.ellipse([438, 548, 754, 712], fill=(255, 255, 255), outline=(15, 15, 15), width=4)
    _draw_centered_lines(
        draw,
        ["TRUST ME, I AM", "READY FOR THIS!"],
        596,
        630,
        _comic_font(24),
        line_gap=8,
        fill=(17, 17, 17),
    )

    img.save(output_path, format="PNG")


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_manga_jp(SAMPLES_DIR / "sample_manga_jp.png")
    generate_manhwa_kr(SAMPLES_DIR / "sample_manhwa_kr.png")
    generate_comic_en(SAMPLES_DIR / "sample_comic_en.png")
    print(f"Generated 3 multi-domain demo samples in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
