"""FastAPI Entrypoint for Multi-Domain Comic Bubble Translator Application."""

from __future__ import annotations

import io
import json
import platform
from importlib import metadata as pkg_metadata
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_SOURCE_LANG,
    DEFAULT_TARGET_LANG,
    FRONTEND_DIST_DIR,
    MAX_CONF_THRESHOLD,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_WEBTOON_HEIGHT,
    MAX_WEBTOON_WIDTH,
    MIN_CONF_THRESHOLD,
    MODELS_DIR,
    SAMPLE_GALLERY,
    SAMPLES_DIR,
    SUPPORTED_SOURCE_LANGS,
    SUPPORTED_TARGET_LANGS,
    SUPPORTED_TRANSLATOR_ENGINES,
)
from backend.schemas import (
    DetectOnlyResponse,
    HealthResponse,
    RerenderRequest,
    RerenderResponse,
    SampleInfo,
    TranslateResponse,
    TranslateSeamResponse,
)
from backend.services.detector import ModelNotFoundError, detector_service
from backend.services.pipeline import (
    run_detect_only,
    run_full_translation,
    run_instant_rerender,
    run_seam_translation,
)
from backend.services.translator import TranslationError


def _pkg_version(name: str) -> str:
    try:
        return pkg_metadata.version(name)
    except pkg_metadata.PackageNotFoundError:
        return "not-installed"


def _load_uploaded_image(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Ukuran gambar melebihi batas {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Format gambar tidak valid (gunakan JPG, PNG, atau WEBP): {exc}",
        ) from exc

    # Guard against ultra-huge canvases while preserving sharp width on tall webtoon strips
    is_tall_strip = img.height > int(img.width * 1.8)
    max_w = MAX_WEBTOON_WIDTH if is_tall_strip else MAX_IMAGE_SIDE
    max_h = MAX_WEBTOON_HEIGHT if is_tall_strip else MAX_IMAGE_SIDE

    scale = 1.0
    if img.width > max_w:
        scale = min(scale, max_w / float(img.width))
    if img.height > max_h:
        scale = min(scale, max_h / float(img.height))
    if (img.width * scale) * (img.height * scale) > MAX_IMAGE_PIXELS:
        scale = min(scale, (MAX_IMAGE_PIXELS / float(img.width * img.height)) ** 0.5)

    if scale < 1.0:
        new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def _validate_conf(conf: float) -> float:
    return max(MIN_CONF_THRESHOLD, min(MAX_CONF_THRESHOLD, float(conf)))


app = FastAPI(
    title="Multi-Domain Comic Bubble Translator API",
    description=(
        "End-to-End Deep Learning Web Application (COMP6826001) — "
        "Trained YOLOv8 Speech Bubble Detector + Multi-Language OCR + Batch MT + "
        "Bubble-Aware Telea Inpainting + Smart Comic Text Rendering."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_header(request: Request, call_next):
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    available, all_models, active_default = detector_service.scan_models()
    versions = {
        "python": platform.python_version(),
        "fastapi": _pkg_version("fastapi"),
        "ultralytics": _pkg_version("ultralytics"),
        "torch": _pkg_version("torch"),
        "rapidocr": _pkg_version("rapidocr"),
        "opencv": _pkg_version("opencv-python-headless"),
        "pillow": _pkg_version("pillow"),
    }
    return HealthResponse(
        status="ok" if available else "weights_missing",
        device=detector_service.get_device(),
        ready_for_inference=len(available) > 0,
        active_default=active_default,
        available_models=available,
        all_models=all_models,
        models_dir=str(MODELS_DIR),
        versions=versions,
    )


@app.post("/api/models/reload", response_model=HealthResponse, tags=["System"])
def reload_models() -> HealthResponse:
    detector_service.reload_models()
    return health_check()


@app.get("/api/samples", response_model=List[SampleInfo], tags=["Samples"])
def list_samples() -> List[SampleInfo]:
    items: List[SampleInfo] = []
    for item in SAMPLE_GALLERY:
        path = SAMPLES_DIR / item["filename"]
        items.append(
            SampleInfo(
                id=item["id"],
                title=item["title"],
                domain=item["domain"],
                source_lang=item["source_lang"],
                target_lang=item["target_lang"],
                filename=item["filename"],
                description=item["description"],
                available=path.is_file(),
                url=f"/api/samples/{item['id']}/image",
            )
        )
    return items


@app.get("/api/samples/{sample_id}/image", tags=["Samples"])
def get_sample_image(sample_id: str) -> FileResponse:
    entry = next((s for s in SAMPLE_GALLERY if s["id"] == sample_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Sampel '{sample_id}' tidak ditemukan.")
    path = SAMPLES_DIR / entry["filename"]
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File sampel belum tersedia: {entry['filename']}")
    return FileResponse(path, media_type="image/png", filename=entry["filename"])


@app.post("/api/detect-only", response_model=DetectOnlyResponse, tags=["Inference"])
async def detect_only(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(default=None),
    conf_threshold: float = Form(default=DEFAULT_CONF_THRESHOLD),
    filter_edge_banners: bool = Form(default=True),
    source_lang: str = Form(default=DEFAULT_SOURCE_LANG),
) -> DetectOnlyResponse:
    if source_lang not in SUPPORTED_SOURCE_LANGS:
        raise HTTPException(status_code=400, detail=f"Bahasa sumber tidak didukung: {source_lang}")
    raw = await file.read()
    image = _load_uploaded_image(raw)
    try:
        return run_detect_only(
            image=image,
            model_id=model_id,
            conf_threshold=_validate_conf(conf_threshold),
            filter_edge_banners=filter_edge_banners,
            source_lang=source_lang,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/translate", response_model=TranslateResponse, tags=["Inference"])
async def translate_page(
    file: UploadFile = File(...),
    source_lang: str = Form(default=DEFAULT_SOURCE_LANG),
    target_lang: str = Form(default=DEFAULT_TARGET_LANG),
    model_id: Optional[str] = Form(default=None),
    conf_threshold: float = Form(default=DEFAULT_CONF_THRESHOLD),
    filter_edge_banners: bool = Form(default=True),
    translator_engine: str = Form(default="google"),
) -> TranslateResponse:
    if source_lang not in SUPPORTED_SOURCE_LANGS:
        raise HTTPException(status_code=400, detail=f"Bahasa sumber tidak didukung: {source_lang}")
    if target_lang not in SUPPORTED_TARGET_LANGS:
        raise HTTPException(status_code=400, detail=f"Bahasa target tidak didukung: {target_lang}")
    if translator_engine not in SUPPORTED_TRANSLATOR_ENGINES:
        raise HTTPException(status_code=400, detail=f"Engine terjemahan tidak didukung: {translator_engine}")

    raw = await file.read()
    image = _load_uploaded_image(raw)
    try:
        return run_full_translation(
            image=image,
            source_lang=source_lang,
            target_lang=target_lang,
            model_id=model_id,
            conf_threshold=_validate_conf(conf_threshold),
            filter_edge_banners=filter_edge_banners,
            translator_engine=translator_engine,
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TranslationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _parse_existing_bubbles_json(raw_json: Optional[str]) -> List[Dict[str, Any]]:
    if not raw_json:
        return []
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except Exception:
        pass
    return []


@app.post("/api/translate-seam", response_model=TranslateSeamResponse, tags=["Inference"])
async def translate_seam(
    top_file: UploadFile = File(...),
    bottom_file: UploadFile = File(...),
    source_lang: str = Form(default=DEFAULT_SOURCE_LANG),
    hint_source_lang: Optional[str] = Form(default=None),
    target_lang: str = Form(default=DEFAULT_TARGET_LANG),
    model_id: Optional[str] = Form(default=None),
    conf_threshold: float = Form(default=DEFAULT_CONF_THRESHOLD),
    translator_engine: str = Form(default="google"),
    detect_only: bool = Form(default=False),
    top_existing_bubbles: Optional[str] = Form(default=None),
    bottom_existing_bubbles: Optional[str] = Form(default=None),
) -> TranslateSeamResponse:
    if source_lang not in SUPPORTED_SOURCE_LANGS:
        raise HTTPException(status_code=400, detail=f"Bahasa sumber tidak didukung: {source_lang}")
    if target_lang not in SUPPORTED_TARGET_LANGS:
        raise HTTPException(status_code=400, detail=f"Bahasa target tidak didukung: {target_lang}")
    if translator_engine not in SUPPORTED_TRANSLATOR_ENGINES:
        raise HTTPException(status_code=400, detail=f"Engine terjemahan tidak didukung: {translator_engine}")

    top_img = _load_uploaded_image(await top_file.read())
    bot_img = _load_uploaded_image(await bottom_file.read())
    try:
        return run_seam_translation(
            top_image=top_img,
            bottom_image=bot_img,
            source_lang=source_lang,
            hint_source_lang=hint_source_lang,
            target_lang=target_lang,
            model_id=model_id,
            conf_threshold=_validate_conf(conf_threshold),
            translator_engine=translator_engine,
            detect_only=detect_only,
            top_existing_bubbles=_parse_existing_bubbles_json(top_existing_bubbles),
            bottom_existing_bubbles=_parse_existing_bubbles_json(bottom_existing_bubbles),
        )
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TranslationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/rerender", response_model=RerenderResponse, tags=["Inference"])
def rerender_page(payload: RerenderRequest) -> RerenderResponse:
    try:
        return run_instant_rerender(
            inpainted_image_b64=payload.inpainted_image_b64,
            bubbles=payload.bubbles,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal merender ulang gambar: {exc}") from exc


@app.get("/demo-reader", response_class=HTMLResponse, include_in_schema=False)
def serve_demo_reader() -> HTMLResponse:
    panels_html = "\n".join(
        f'''
        <figure class="panel">
          <figcaption>{s["title"].replace(" — ", " ")} (Source: {s["source_lang"].upper()})</figcaption>
          <img src="/api/samples/{s["id"]}/image" alt="{s["title"]}" />
        </figure>
        '''
        for s in SAMPLE_GALLERY
        if (SAMPLES_DIR / s["filename"]).is_file()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Comic DL Translator Demo Reader</title>
  <style>
    body {{
      margin: 0;
      background: #0f1117;
      color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(15, 17, 23, 0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid #242936;
      padding: 12px 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
    }}
    .reader {{
      max-width: 780px;
      margin: 24px auto 80px;
      padding: 0 16px;
      display: flex;
      flex-direction: column;
      gap: 28px;
    }}
    .panel {{
      margin: 0;
      background: #171a22;
      border: 1px solid #262b38;
      border-radius: 12px;
      overflow: hidden;
    }}
    .panel figcaption {{
      padding: 8px 14px;
      font-size: 12px;
      color: #94a3b8;
      border-bottom: 1px solid #262b38;
    }}
    .panel img {{
      display: block;
      width: 100%;
      height: auto;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <strong>Comic DL Extension Demo Reader</strong>
    <span style="color:#94a3b8;">Hover over any comic panel to open the Floating Translator</span>
  </div>
  <main class="reader">
    {panels_html}
  </main>
</body>
</html>"""
    return HTMLResponse(content=html)


# Serve built React frontend (single-server deployment on localhost & HF Spaces)
if FRONTEND_DIST_DIR.is_dir():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def serve_frontend_root() -> FileResponse:
        return FileResponse(FRONTEND_DIST_DIR / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/") or full_path in {"docs", "redoc", "openapi.json"}:
            raise HTTPException(status_code=404, detail="Endpoint tidak ditemukan.")
        candidate = FRONTEND_DIST_DIR / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST_DIR / "index.html")
