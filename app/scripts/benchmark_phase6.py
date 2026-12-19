"""Phase 6 Automated End-to-End OOD Benchmark Script.

Runs the real Comic Bubble Translator pipeline across a folder of Out-of-Distribution (OOD)
comic pages, comparing available trained models (e.g., manwga_exp5_dark_yolov8s vs manwga_exp1_yolov8n vs manwga_exp4_yolov8s) and
exporting per-image & aggregated latency/memory/confidence CSV reports for Technical Report Chapter 8.

Example usage:
    app\\.venv\\Scripts\\python.exe app\\scripts\\benchmark_phase6.py ^
        --input-dir app\\assets\\samples ^
        --output-dir app\\scripts\\outputs ^
        --save-outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.config import DEFAULT_CONF_THRESHOLD, SAMPLES_DIR
from backend.services.detector import detector_service
from backend.services.ocr import ocr_service
from backend.services.pipeline import (
    decode_image_b64,
    get_process_memory_mb,
    run_detect_only,
    run_full_translation,
)
from backend.services.translator import translator_service

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def infer_source_lang(path: Path, default_lang: str) -> str:
    name = path.stem.lower()
    # Explicit language tags take precedence over comic style prefixes (e.g. manga_en-5.png -> 'en')
    if any(k in name for k in ("_en", "-en", "english")):
        return "en"
    if any(k in name for k in ("_jp", "-jp", "_ja", "-ja", "japanese")):
        return "ja"
    if any(k in name for k in ("_kr", "-kr", "_ko", "-ko", "korean")):
        return "ko"
    if any(k in name for k in ("_zh", "-zh", "_cn", "-cn", "chinese")):
        return "zh"
    if "manga" in name:
        return "ja"
    if any(k in name for k in ("manhwa", "webtoon")):
        return "ko"
    if "manhua" in name:
        return "zh"
    if any(k in name for k in ("comic", "western")):
        return "en"
    return default_lang


def warmup_ocr_engines(langs: Set[str]) -> None:
    """Pre-load required OCR engines before timed runs so the first model is not penalized by cold startup."""
    if not langs:
        return
    print(f"[Warmup] Pre-loading OCR engines for languages: {sorted(langs)} ...")
    need_craft = any(lang in {"ko", "en", "zh", "detect"} for lang in langs)
    if need_craft:
        ocr_service._get_easyocr_detector()
    if "ja" in langs or "detect" in langs:
        try:
            ocr_service._get_manga_ocr()
        except Exception as exc:
            print(f"[Warmup] manga-ocr unavailable (will fallback if needed): {exc}")
    rec_langs = {"ko", "en", "ja", "zh"} if "detect" in langs else (langs & {"ko", "en", "zh"})
    for lang in sorted(rec_langs):
        ocr_service._get_easyocr_recognizer(lang)
    print(f"[Warmup] OCR engines ready (RSS={get_process_memory_mb()} MB).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 End-to-End Computational & OOD Benchmark")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=SAMPLES_DIR,
        help="Folder containing OOD comic pages (.png/.jpg/.webp).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=APP_DIR / "scripts" / "outputs",
        help="Output folder for phase6_e2e_benchmark.csv and summary CSV.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Specific model IDs to benchmark (default: all available models in app/models/).",
    )
    parser.add_argument(
        "--source-lang",
        default="auto",
        choices=["auto", "detect", "ja", "ko", "zh", "en"],
        help=(
            "Source language mode: 'auto' infers explicit lang from filename prefix, "
            "'detect' uses true backend OCR auto-detection, or force 'ja'/'ko'/'zh'/'en'."
        ),
    )
    parser.add_argument("--default-lang", default="en", choices=["ja", "ko", "zh", "en"])
    parser.add_argument("--target-lang", default="id", choices=["id", "en"])
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--no-edge-filter", action="store_true")
    parser.add_argument("--translator", default="google", choices=["google", "marian_local"])
    parser.add_argument("--detect-only", action="store_true", help="Benchmark detector only without OCR/MT.")
    parser.add_argument("--save-outputs", action="store_true", help="Save translated & debug PNGs for visual inspection.")
    parser.add_argument(
        "--keep-mt-cache",
        action="store_true",
        help="Keep translation cache across models (default clears cache per model for fair E2E timing).",
    )
    args = parser.parse_args()

    available, _, _ = detector_service.scan_models()
    if not available:
        print(
            "[ERROR] Tidak ada file .pt ditemukan di app/models/. "
            "Unduh manwga_exp5_dark_yolov8s_best.pt (serta manwga_exp1_yolov8n_best.pt / manwga_exp4_yolov8s_best.pt) terlebih dahulu."
        )
        sys.exit(1)

    target_models = args.models if args.models else [m.id for m in available]
    images = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"[ERROR] Tidak ada gambar ditemukan di {args.input_dir}")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    bubbles_detail: List[Dict[str, Any]] = []

    print(f"Benchmarking {len(images)} image(s) across {len(target_models)} model(s): {target_models}")

    if not args.detect_only:
        if args.source_lang == "detect":
            needed_langs: Set[str] = {"detect"}
        elif args.source_lang == "auto":
            needed_langs = {infer_source_lang(p, args.default_lang) for p in images}
        else:
            needed_langs = {args.source_lang}
        warmup_ocr_engines(needed_langs)

    for model_id in target_models:
        print(f"\n=== Model: {model_id} (warmup...) ===")
        if not args.keep_mt_cache:
            translator_service._cache.clear()

        # 1 warmup detection pass on first image to exclude cold model load time
        first_img = Image.open(images[0]).convert("RGB")
        run_detect_only(
            first_img,
            model_id=model_id,
            conf_threshold=args.conf,
            filter_edge_banners=not args.no_edge_filter,
        )

        for img_path in images:
            pil_img = Image.open(img_path).convert("RGB")
            expected_lang = infer_source_lang(img_path, args.default_lang)
            if args.source_lang == "detect":
                src_lang = "auto"
            elif args.source_lang == "auto":
                src_lang = expected_lang
            else:
                src_lang = args.source_lang

            if args.detect_only:
                det_res = run_detect_only(
                    pil_img,
                    model_id=model_id,
                    conf_threshold=args.conf,
                    filter_edge_banners=not args.no_edge_filter,
                    source_lang=expected_lang if src_lang == "auto" else src_lang,
                )
                row = {
                    "model_id": det_res.model_used,
                    "device": det_res.device,
                    "image": img_path.name,
                    "width": det_res.image_width,
                    "height": det_res.image_height,
                    "expected_lang": expected_lang,
                    "source_lang": src_lang,
                    "detected_source_lang": expected_lang if src_lang == "auto" else src_lang,
                    "lang_match": True,
                    "target_lang": args.target_lang,
                    "translator_engine": "none",
                    "bubbles_detected": len(det_res.bubbles),
                    "bubbles_translated": 0,
                    "bubbles_skipped": 0,
                    "filtered_nested": det_res.bubbles_filtered_nested,
                    "filtered_edge": det_res.bubbles_filtered_edge,
                    "avg_detect_conf": (
                        round(statistics.mean(b.confidence for b in det_res.bubbles), 4)
                        if det_res.bubbles
                        else None
                    ),
                    "avg_ocr_conf": None,
                    "detect_ms": det_res.detect_ms,
                    "ocr_ms": 0.0,
                    "translate_ms": 0.0,
                    "inpaint_ms": 0.0,
                    "render_ms": 0.0,
                    "total_ms": det_res.detect_ms,
                    "memory_mb": get_process_memory_mb(),
                }
                bubbles_detail.append(
                    {
                        "model_id": det_res.model_used,
                        "image": img_path.name,
                        "expected_lang": expected_lang,
                        "detected_source_lang": row["detected_source_lang"],
                        "bubbles": [
                            {
                                "id": b.id,
                                "bbox": b.bbox,
                                "confidence": b.confidence,
                                "ocr_confidence": b.ocr_confidence,
                                "ocr_text": b.ocr_text,
                                "normalized_text": b.normalized_text,
                                "translated_text": b.translated_text,
                                "skipped": b.skipped,
                            }
                            for b in det_res.bubbles
                        ],
                    }
                )
                if args.save_outputs:
                    vis_dir = args.output_dir / "visuals" / model_id
                    vis_dir.mkdir(parents=True, exist_ok=True)
                    decode_image_b64(det_res.debug_image_b64).save(vis_dir / f"{img_path.stem}_debug.png")
            else:
                res = run_full_translation(
                    pil_img,
                    source_lang=src_lang,
                    target_lang=args.target_lang,
                    model_id=model_id,
                    conf_threshold=args.conf,
                    filter_edge_banners=not args.no_edge_filter,
                    translator_engine=args.translator,
                )
                t = res.telemetry
                resolved_lang = t.detected_source_lang or src_lang
                row = {
                    "model_id": t.model_used,
                    "device": t.device,
                    "image": img_path.name,
                    "width": t.image_width,
                    "height": t.image_height,
                    "expected_lang": expected_lang,
                    "source_lang": src_lang,
                    "detected_source_lang": resolved_lang,
                    "lang_match": (resolved_lang == expected_lang),
                    "target_lang": args.target_lang,
                    "translator_engine": t.translator_engine,
                    "bubbles_detected": t.bubbles_detected,
                    "bubbles_translated": t.bubbles_translated,
                    "bubbles_skipped": t.bubbles_skipped,
                    "filtered_nested": t.bubbles_filtered_nested,
                    "filtered_edge": t.bubbles_filtered_edge,
                    "avg_detect_conf": t.avg_detect_conf,
                    "avg_ocr_conf": t.avg_ocr_conf,
                    "detect_ms": t.detect_ms,
                    "ocr_ms": t.ocr_ms,
                    "translate_ms": t.translate_ms,
                    "inpaint_ms": t.inpaint_ms,
                    "render_ms": t.render_ms,
                    "total_ms": t.total_ms,
                    "memory_mb": t.memory_mb,
                }
                bubbles_detail.append(
                    {
                        "model_id": t.model_used,
                        "image": img_path.name,
                        "expected_lang": expected_lang,
                        "detected_source_lang": resolved_lang,
                        "bubbles": [
                            {
                                "id": b.id,
                                "bbox": b.bbox,
                                "confidence": b.confidence,
                                "ocr_confidence": b.ocr_confidence,
                                "ocr_text": b.ocr_text,
                                "normalized_text": b.normalized_text,
                                "translated_text": b.translated_text,
                                "skipped": b.skipped,
                            }
                            for b in res.bubbles
                        ],
                    }
                )
                if args.save_outputs:
                    vis_dir = args.output_dir / "visuals" / model_id
                    vis_dir.mkdir(parents=True, exist_ok=True)
                    decode_image_b64(res.translated_image_b64).save(vis_dir / f"{img_path.stem}_translated.png")
                    decode_image_b64(res.debug_image_b64).save(vis_dir / f"{img_path.stem}_debug.png")
                    decode_image_b64(res.inpainted_image_b64).save(vis_dir / f"{img_path.stem}_inpainted.png")

            rows.append(row)
            print(
                f"  [{img_path.name} | {row['detected_source_lang']}->{args.target_lang}] "
                f"bubbles={row['bubbles_detected']} (tr={row['bubbles_translated']}, sk={row['bubbles_skipped']}) | "
                f"det={row['detect_ms']}ms ocr={row['ocr_ms']}ms "
                f"mt={row['translate_ms']}ms inp={row['inpaint_ms']}ms "
                f"ren={row['render_ms']}ms | total={row['total_ms']}ms | mem={row['memory_mb']}MB"
            )

    # Save detailed CSV
    detail_csv = args.output_dir / "phase6_e2e_benchmark.csv"
    fieldnames = list(rows[0].keys())
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Save per-bubble OCR/MT audit JSON
    bubbles_json = args.output_dir / "phase6_bubbles_detail.json"
    bubbles_json.write_text(json.dumps(bubbles_detail, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save aggregated summary per model
    summary_rows = []
    for model_id in target_models:
        m_rows = [r for r in rows if r["model_id"] == model_id]
        if not m_rows:
            continue

        def _mean(col: str) -> float:
            return round(statistics.mean(float(r[col]) for r in m_rows), 2)

        def _mean_opt(col: str) -> float | None:
            vals = [float(r[col]) for r in m_rows if r[col] is not None]
            return round(statistics.mean(vals), 4) if vals else None

        summary_rows.append(
            {
                "model_id": model_id,
                "device": m_rows[0]["device"],
                "num_pages": len(m_rows),
                "total_bubbles_detected": sum(int(r["bubbles_detected"]) for r in m_rows),
                "total_bubbles_translated": sum(int(r["bubbles_translated"]) for r in m_rows),
                "total_bubbles_skipped": sum(int(r["bubbles_skipped"]) for r in m_rows),
                "avg_bubbles": _mean("bubbles_detected"),
                "mean_detect_conf": _mean_opt("avg_detect_conf"),
                "mean_ocr_conf": _mean_opt("avg_ocr_conf"),
                "mean_detect_ms": _mean("detect_ms"),
                "mean_ocr_ms": _mean("ocr_ms"),
                "mean_translate_ms": _mean("translate_ms"),
                "mean_inpaint_ms": _mean("inpaint_ms"),
                "mean_render_ms": _mean("render_ms"),
                "mean_total_ms": _mean("total_ms"),
                "median_total_ms": round(statistics.median(float(r["total_ms"]) for r in m_rows), 2),
                "peak_memory_mb": round(max(float(r["memory_mb"]) for r in m_rows), 1),
            }
        )

    summary_csv = args.output_dir / "phase6_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n[DONE] Detail CSV  : {detail_csv}")
    print(f"[DONE] Summary CSV : {summary_csv}")
    print(f"[DONE] Bubbles JSON: {bubbles_json}")


if __name__ == "__main__":
    main()