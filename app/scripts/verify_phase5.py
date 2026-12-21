"""Comprehensive verification suite for Phase 5 Comic Bubble Translator Application."""

from __future__ import annotations

import asyncio
import io
import json
import re
import sys
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.config import SAMPLES_DIR
from backend.main import app
from backend.schemas import BubbleResult
from backend.services.detector import (
    DetectorService,
    RawDetection,
    _TileCandidate,
    draw_debug_overlay,
    filter_edge_banners,
    reorder_bubbles_reading_order,
    sort_reading_order,
    suppress_nested_boxes,
)
from backend.services.inpainting import inpainting_service
from backend.services.ocr import (
    _filter_sibling_craft_boxes,
    _prepare_bubble_crop_with_meta,
    analyze_text_script,
    has_interior_text_strokes,
    is_meaningful_text,
    normalize_english_comic_text,
    normalize_japanese_comic_text,
)
from backend.services.pipeline import (
    _build_half_patch_rects,
    _collect_seam_cluster,
    decode_image_b64,
    encode_image_b64,
)
from backend.services.renderer import renderer_service


def test_detector_postprocessing() -> None:
    # 1. Nested-box containment suppression (IoS >= 0.80)
    outer = RawDetection(100, 100, 300, 300, 0.92)
    nested_sub = RawDetection(130, 210, 270, 285, 0.31)  # 100% inside outer -> must drop
    sibling = RawDetection(340, 110, 500, 290, 0.86)     # distinct bubble -> must keep
    kept, dropped = suppress_nested_boxes([nested_sub, outer, sibling])
    assert len(kept) == 2 and dropped == 1, f"Expected 2 kept & 1 dropped, got {len(kept)}, {dropped}"

    # 2. Edge-banner watermark filter (top/bottom 4% edge, flat AR > 5 or height < 4%)
    banner_bottom = RawDetection(24, 1046, 656, 1074, 0.42)  # AR=22.5, bottom edge -> must drop
    normal_top = RawDetection(70, 30, 320, 210, 0.91)        # height=16.7%, AR=1.39 -> must keep
    kept_edge, dropped_edge = filter_edge_banners([banner_bottom, normal_top], img_w=680, img_h=1080)
    assert len(kept_edge) == 1 and dropped_edge == 1, f"Edge filter failed: {len(kept_edge)}, {dropped_edge}"

    # 3. Reading order: RTL for Manga ('ja'), LTR for Manhwa/Comic ('ko', 'en')
    tr = RawDetection(500, 60, 690, 320, 0.95)
    tl = RawDetection(65, 75, 245, 315, 0.94)
    br = RawDetection(420, 560, 610, 770, 0.93)
    bl = RawDetection(70, 565, 255, 770, 0.91)

    rtl = sort_reading_order([bl, tl, br, tr], source_lang="ja")
    assert [b.x1 for b in rtl] == [500, 65, 420, 70], f"RTL order mismatch: {[b.x1 for b in rtl]}"

    ltr = sort_reading_order([bl, tl, br, tr], source_lang="en")
    assert [b.x1 for b in ltr] == [65, 500, 70, 420], f"LTR order mismatch: {[b.x1 for b in ltr]}"

    # 4. Cross-tile seam-split reconciliation (merges split fragments, keeps distinct adjacent bubbles)
    split_top = _TileCandidate(det=RawDetection(319, 614, 684, 773, 0.69), tile_idx=0)
    split_bot = _TileCandidate(det=RawDetection(290, 668, 690, 886, 0.68), tile_idx=1, clipped_top=True)
    merged = DetectorService._merge_tile_detections([split_top, split_bot])
    assert len(merged) == 1, f"Expected 1 merged dark bubble, got {merged}"
    assert (merged[0].x1, merged[0].y1, merged[0].x2, merged[0].y2) == (290, 614, 690, 886), merged

    # Clipped subset inside unclipped full box -> drop clipped slice without bloating
    full_box = _TileCandidate(det=RawDetection(100, 700, 350, 1000, 0.90), tile_idx=1)
    clipped_slice = _TileCandidate(det=RawDetection(96, 700, 352, 800, 0.85), tile_idx=0, clipped_bottom=True)
    deduped = DetectorService._merge_tile_detections([full_box, clipped_slice])
    assert len(deduped) == 1 and (deduped[0].x1, deduped[0].y1, deduped[0].x2, deduped[0].y2) == (100, 700, 350, 1000), deduped

    # Two distinct stacked bubbles in the same tile -> must NOT merge
    b_upper = _TileCandidate(det=RawDetection(100, 400, 340, 560, 0.92), tile_idx=0)
    b_lower = _TileCandidate(det=RawDetection(110, 545, 350, 710, 0.91), tile_idx=0)
    distinct = DetectorService._merge_tile_detections([b_upper, b_lower])
    assert len(distinct) == 2, f"Distinct same-tile bubbles should never merge: {distinct}"
    print("[PASS] Detector post-processing (nested IoS, edge-banner, RTL/LTR, cross-tile seam merge)")


def test_ocr_helpers() -> None:
    assert not is_meaningful_text("")
    assert not is_meaningful_text("   ... !? — ")
    assert is_meaningful_text("今日こそ決着をつけるぞ！")
    assert is_meaningful_text("잠깐만!")
    assert is_meaningful_text("HOLD ON!")

    norm = normalize_english_comic_text("HOLD ON! I'M CALLING THE FBI RIGHT NOW!")
    assert norm == "Hold on! I'm calling the FBI right now!", f"Unexpected normalization: {norm}"

    assert normalize_japanese_comic_text("「赫鱗躍動°載」") == "「赫鱗躍動・載」"
    assert normalize_japanese_comic_text("気温は30°だった") == "気温は30°だった"

    # Auto-detect script classifier checks across KO / JA / ZH / EN
    assert analyze_text_script("今日こそ決着をつけるぞ！")["kana"] >= 5
    assert analyze_text_script("잠깐만! 여기는 너무 위험해!")["hangul"] >= 10
    assert analyze_text_script("你别过来！这里太危险了！")["cjk"] >= 9
    assert analyze_text_script("HOLD ON! THE PORTAL IS OPENING!")["english"] >= 20

    # Re-sorting BubbleResult objects after auto-OCR detects Japanese vs LTR
    b_left = BubbleResult(id=1, bbox=[65, 75, 245, 315], confidence=0.94)
    b_right = BubbleResult(id=2, bbox=[500, 60, 690, 320], confidence=0.95)
    reordered_rtl = reorder_bubbles_reading_order([b_left, b_right], source_lang="ja")
    assert [b.bbox[0] for b in reordered_rtl] == [500, 65] and [b.id for b in reordered_rtl] == [1, 2]
    reordered_ltr = reorder_bubbles_reading_order(reordered_rtl, source_lang="ko")
    assert [b.bbox[0] for b in reordered_ltr] == [65, 500] and [b.id for b in reordered_ltr] == [1, 2]

    # Edge-clipped dark bubble with cut-off text hugging bottom edge vs blank negative control
    edge_canvas = Image.new("RGB", (400, 200), (255, 255, 255))
    d_edge = ImageDraw.Draw(edge_canvas)
    d_edge.rectangle([50, 120, 350, 200], fill=(0, 0, 0), outline=(255, 255, 255), width=2)
    meta_blank = _prepare_bubble_crop_with_meta(edge_canvas, [50, 120, 350, 200])
    assert not has_interior_text_strokes(meta_blank.crop, meta_blank.bbox_in_crop, meta_blank.clipped_edges)
    d_edge.rectangle([110, 182, 290, 199], fill=(245, 245, 245))
    meta_text = _prepare_bubble_crop_with_meta(edge_canvas, [50, 120, 350, 200])
    assert has_interior_text_strokes(meta_text.crop, meta_text.bbox_in_crop, meta_text.clipped_edges)

    # Overlapping sibling CRAFT box filtering (prevents padding bleed into adjacent overlapping bubble)
    b1_box = [106, 301, 402, 493]
    b2_box = [228, 435, 565, 657]
    dummy_strip = Image.new("RGB", (690, 760), (0, 0, 0))
    meta_b1 = _prepare_bubble_crop_with_meta(dummy_strip, b1_box)
    ox, oy = meta_b1.origin_x, meta_b1.origin_y
    kept_h, _ = _filter_sibling_craft_boxes(
        [
            [156 - ox, 353 - ox, 360 - oy, 395 - oy],  # own line 1
            [191 - ox, 353 - ox, 400 - oy, 435 - oy],  # own line 2
            [293 - ox, 412 - ox, 484 - oy, 503 - oy],  # leaked from b2 in bottom crop pad
        ],
        [],
        meta_b1,
        b1_box,
        [b2_box],
        690,
        760,
    )
    assert len(kept_h) == 2, f"Expected sibling leak box to be dropped, got {kept_h}"

    # Seam cluster coupling + safe half-patch rects (coupled neighbor included, unrelated corner bubble untouched)
    cluster_bubbles = [
        BubbleResult(id=1, bbox=b1_box, confidence=0.94),
        BubbleResult(id=2, bbox=b2_box, confidence=0.96),
        BubbleResult(id=3, bbox=[110, 520, 210, 640], confidence=0.90),  # unrelated bubble in L-corner
    ]
    sel_idx, cross_idx, wider = _collect_seam_cluster(
        cluster_bubbles,
        seam_y=380,
        strip_h=760,
        has_outer_top_clip=True,
        has_outer_bot_clip=True,
    )
    assert sel_idx == [0, 1] and cross_idx == [0] and not wider, (sel_idx, cross_idx, wider)

    # Unrelated non-seam bubble overlapping only corner of half_box must NOT be swallowed if not coupled
    _, rep_only1 = _build_half_patch_rects(
        half_boxes=[(106, 380, 402, 493)],
        existing_bubbles=[(1, (105, 380, 403, 494)), (2, (228, 435, 567, 657))],
        min_y=380,
        max_y=760,
        max_x=690,
        seam_y=380,
        is_top_half=False,
    )
    assert rep_only1 == [1], f"Non-seam neighbor bubble 2 must not be swallowed: {rep_only1}"

    # Coupled pair patches must keep L-corner bubble 3 untouched
    rects_l, rep_l = _build_half_patch_rects(
        half_boxes=[(106, 380, 402, 493), (228, 435, 565, 657)],
        existing_bubbles=[(1, (105, 380, 403, 494)), (2, (228, 435, 567, 657)), (3, (110, 520, 210, 640))],
        min_y=380,
        max_y=760,
        max_x=690,
        seam_y=380,
        is_top_half=False,
    )
    assert set(rep_l) == {1, 2} and len(rects_l) == 2, (rects_l, rep_l)
    print("[PASS] OCR text helpers & seam-overlap guards (edge-clipped strokes, sibling CRAFT filter, L-corner patch safety)")


async def _verify_api_and_rerender(clean_img: Image.Image, bubbles: list[BubbleResult]) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Verify /api/rerender
        inpainted_b64 = encode_image_b64(clean_img)
        resp = await client.post(
            "/api/rerender",
            json={
                "inpainted_image_b64": inpainted_b64,
                "bubbles": [
                    {
                        "id": b.id,
                        "bbox": b.bbox,
                        "translated_text": b.translated_text + " (Edited)" if not b.skipped else "",
                        "skipped": b.skipped,
                        "is_dark_bubble": b.is_dark_bubble,
                        "bg_color": b.bg_color,
                        "text_box": b.text_box,
                    }
                    for b in bubbles
                ],
            },
        )
        assert resp.status_code == 200, f"/api/rerender failed: {resp.text}"
        payload = resp.json()
        decoded = decode_image_b64(payload["translated_image_b64"])
        assert decoded.size == clean_img.size
        print(f"[PASS] POST /api/rerender -> {payload['render_ms']}ms, valid PNG {decoded.size}")

        # 2. Health check
        h = await client.get("/api/health")
        assert h.status_code == 200, f"/api/health failed: {h.text}"
        h_json = h.json()
        assert "device" in h_json and "all_models" in h_json and "versions" in h_json
        print(
            f"[PASS] GET /api/health -> status={h_json['status']}, device={h_json['device']}, "
            f"available_models={[m['id'] for m in h_json['available_models']]}"
        )

        # 3. Samples endpoint
        s = await client.get("/api/samples")
        assert s.status_code == 200
        samples = s.json()
        assert len(samples) == 3 and all(item["available"] for item in samples), f"Samples incomplete: {samples}"
        img_resp = await client.get(samples[0]["url"])
        assert img_resp.status_code == 200 and img_resp.headers["content-type"].startswith("image/")
        print(f"[PASS] GET /api/samples -> {len(samples)} built-in samples verified")

        # 4. Detect-only behavior check (standard page + tiled tall webtoon strip)
        with (SAMPLES_DIR / "sample_comic_en.png").open("rb") as f:
            d = await client.post("/api/detect-only", files={"file": ("sample_comic_en.png", f, "image/png")})
        if h_json["ready_for_inference"]:
            assert d.status_code == 200, f"/api/detect-only failed: {d.text}"
            print(f"[PASS] POST /api/detect-only -> {len(d.json()['bubbles'])} bubbles in {d.json()['detect_ms']}ms")

            # Verify tall webtoon strip tiled detection via HTTP multipart upload
            tall_buf = io.BytesIO()
            base_sample = Image.open(SAMPLES_DIR / "sample_manhwa_kr.png").convert("RGB")
            tall_strip = Image.new("RGB", (700, 3600), (245, 245, 245))
            tall_strip.paste(base_sample.resize((700, 1110)), (0, 100))
            tall_strip.paste(base_sample.resize((700, 1110)), (0, 2200))
            tall_strip.save(tall_buf, format="PNG")
            tall_buf.seek(0)
            d_tall = await client.post(
                "/api/detect-only",
                files={"file": ("tall_webtoon.png", tall_buf, "image/png")},
            )
            assert d_tall.status_code == 200, f"/api/detect-only tall strip failed: {d_tall.text}"
            tall_payload = d_tall.json()
            assert len(tall_payload["bubbles"]) >= 4, f"Expected >=4 tiled bubbles, got {len(tall_payload['bubbles'])}"
            print(
                f"[PASS] POST /api/detect-only (tall webtoon 700x3600 tiled) -> "
                f"{len(tall_payload['bubbles'])} bubbles in {tall_payload['detect_ms']}ms"
            )

            # Verify POST /api/translate-seam: split sample_manhwa_kr.png across bubble #2 (y=460)
            top_slice = base_sample.crop((0, 0, base_sample.width, 460))
            bot_slice = base_sample.crop((0, 460, base_sample.width, base_sample.height))
            top_buf, bot_buf = io.BytesIO(), io.BytesIO()
            top_slice.save(top_buf, format="PNG")
            bot_slice.save(bot_buf, format="PNG")
            top_buf.seek(0)
            bot_buf.seek(0)

            seam_resp = await client.post(
                "/api/translate-seam",
                files={
                    "top_file": ("slice_top.png", top_buf, "image/png"),
                    "bottom_file": ("slice_bot.png", bot_buf, "image/png"),
                },
                data={
                    "detect_only": "true",
                    "top_existing_bubbles": json.dumps([{"id": 99, "bbox": [145, 385, 610, 460]}]),
                },
            )
            assert seam_resp.status_code == 200, f"/api/translate-seam failed: {seam_resp.text}"
            seam_data = seam_resp.json()
            assert seam_data["seam_updated"] is True, f"Expected seam_updated=True, got {seam_data}"
            assert len(seam_data["seam_bubbles"]) >= 1
            assert len(seam_data["top_patches"]) >= 1 and len(seam_data["bottom_patches"]) >= 1
            assert 99 in seam_data["replaced_top_bubble_ids"], seam_data["replaced_top_bubble_ids"]
            assert seam_data["top_patches"][0]["bbox"][3] == 460
            assert seam_data["bottom_patches"][0]["bbox"][1] == 0
            print(
                f"[PASS] POST /api/translate-seam (split bubble y=460) -> "
                f"{len(seam_data['seam_bubbles'])} repaired, patches={len(seam_data['top_patches'])}+{len(seam_data['bottom_patches'])}"
            )

            # Verify fast-path when slice cuts cleanly between bubbles (y=310, no bubble crossing seam)
            clean_top = base_sample.crop((0, 0, base_sample.width, 310))
            clean_bot = base_sample.crop((0, 310, base_sample.width, base_sample.height))
            ct_buf, cb_buf = io.BytesIO(), io.BytesIO()
            clean_top.save(ct_buf, format="PNG")
            clean_bot.save(cb_buf, format="PNG")
            ct_buf.seek(0)
            cb_buf.seek(0)
            clean_seam = await client.post(
                "/api/translate-seam",
                files={
                    "top_file": ("clean_top.png", ct_buf, "image/png"),
                    "bottom_file": ("clean_bot.png", cb_buf, "image/png"),
                },
                data={"detect_only": "true"},
            )
            assert clean_seam.status_code == 200 and clean_seam.json()["seam_updated"] is False
            print("[PASS] POST /api/translate-seam fast-path (no split bubble -> seam_updated=False)")
        else:
            assert d.status_code == 503, f"Expected 503 when weights missing, got {d.status_code}"
            print("[PASS] POST /api/detect-only gracefully returns 503 with weight-placement guidance")

        # 5. Model reload endpoint & Chrome Extension endpoints (/demo-reader + PNA header)
        rel = await client.post("/api/models/reload")
        assert rel.status_code == 200, f"/api/models/reload failed: {rel.text}"
        print(f"[PASS] POST /api/models/reload -> {len(rel.json()['available_models'])} models")

        demo = await client.get(
            "/demo-reader",
            headers={"Access-Control-Request-Private-Network": "true"},
        )
        assert demo.status_code == 200 and "Comic DL Extension Demo Reader" in demo.text
        assert demo.headers.get("access-control-allow-private-network") == "true"
        print("[PASS] GET /demo-reader -> 200 OK + Chrome Private-Network-Access header verified")

        # 6. Frontend static serving check (index.html + built JS/CSS assets)
        root = await client.get("/")
        assert root.status_code == 200 and "Comic Bubble Translator" in root.text
        asset_paths = re.findall(r'(?:src|href)="(/assets/[^"]+)"', root.text)
        assert len(asset_paths) >= 2, f"Built JS/CSS assets missing in dist/index.html: {root.text}"
        for asset_path in asset_paths:
            a_resp = await client.get(asset_path)
            assert a_resp.status_code == 200 and len(a_resp.content) > 1000, f"Failed serving {asset_path}"
        print(f"[PASS] GET / serves built React frontend + {len(asset_paths)} static asset bundles")


def test_inpainting_rendering_and_api() -> None:
    sample_path = SAMPLES_DIR / "sample_manhwa_kr.png"
    assert sample_path.is_file(), f"Missing sample image: {sample_path}"
    img = Image.open(sample_path).convert("RGB")

    bubbles = [
        BubbleResult(
            id=1,
            bbox=[70, 88, 515, 232],
            confidence=0.96,
            ocr_text="잠깐만! 여기는 너무 위험해!",
            translated_text="Tunggu sebentar! Di sini terlalu berbahaya!",
            skipped=False,
        ),
        BubbleResult(
            id=2,
            bbox=[145, 385, 610, 535],
            confidence=0.94,
            ocr_text="걱정 마, 내가 끝까지 지켜줄게.",
            translated_text="Jangan khawatir, aku akan melindungimu sampai akhir.",
            skipped=False,
        ),
        BubbleResult(
            id=3,
            bbox=[85, 690, 595, 845],
            confidence=0.91,
            ocr_text="그 순간, 세상의 모든 것이 완전히 변하기 시작했다.",
            translated_text="Pada saat itu, segala sesuatu di dunia mulai berubah sepenuhnya.",
            skipped=False,
        ),
        BubbleResult(
            id=4,
            bbox=[20, 20, 60, 60],
            confidence=0.31,
            ocr_text="...",
            translated_text="",
            skipped=True,
            skip_reason="empty_or_non_alphanumeric_ocr",
        ),
    ]

    clean_img, bg_meta, inpaint_ms = inpainting_service.inpaint_bubbles(img, bubbles)
    assert clean_img.size == img.size
    assert bg_meta[1].is_dark_bubble is False, "Light bubble #1 misclassified as dark"
    assert bg_meta[3].is_dark_bubble is True, "Dark bubble #3 misclassified as light"
    assert bg_meta[1].pixels_inpainted > 0, "No text strokes masked in bubble #1"
    assert bg_meta[3].pixels_inpainted > 0, "No text strokes masked in dark bubble #3"
    assert bg_meta[4].pixels_inpainted == 0, "Skipped bubble #4 must NOT be inpainted"

    # Borderless heavy black lettering tightly cropped on pure white canvas must stay light (is_dark=False)
    bold_canvas = Image.new("RGB", (140, 260), (255, 255, 255))
    d_bold = ImageDraw.Draw(bold_canvas)
    for y_top in (25, 95, 165):
        d_bold.rectangle([30, y_top, 110, y_top + 56], fill=(10, 10, 10))
    bold_bubbles = [BubbleResult(id=1, bbox=[24, 20, 116, 228], confidence=0.83, translated_text="Tes", skipped=False)]
    _, bold_meta, _ = inpainting_service.inpaint_bubbles(bold_canvas, bold_bubbles)
    assert bold_meta[1].is_dark_bubble is False, f"Borderless dark lettering on white misclassified: {bold_meta[1]}"
    assert bold_meta[1].pixels_inpainted > 10000, f"Borderless dark lettering not erased: {bold_meta[1]}"

    for b in bubbles:
        b.bg_color = bg_meta[b.id].bg_color_rgb
        b.is_dark_bubble = bg_meta[b.id].is_dark_bubble
        b.text_box = bg_meta[b.id].text_box

    rendered_img, font_sizes, render_ms = renderer_service.render_bubbles(clean_img, bubbles)
    assert rendered_img.size == img.size
    assert set(font_sizes.keys()) == {1, 2, 3}, f"Unexpected rendered font sizes: {font_sizes}"

    debug_img = draw_debug_overlay(img, bubbles)
    assert debug_img.size == img.size
    print(f"[PASS] Inpainting ({inpaint_ms}ms) & Rendering ({render_ms}ms, fonts={font_sizes})")

    asyncio.run(_verify_api_and_rerender(clean_img, bubbles))


def main() -> None:
    test_detector_postprocessing()
    test_ocr_helpers()
    test_inpainting_rendering_and_api()
    print("\n=== ALL PHASE 5 VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
