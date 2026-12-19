"""Pydantic API schemas for requests, responses, bubbles, and real-time telemetry."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    id: str
    name: str
    short_name: str
    filename: str
    mode_label: str
    imgsz: int = 640
    available: bool
    file_size_mb: Optional[float] = None
    description: str = ""
    metrics: Dict[str, float] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    device: str
    ready_for_inference: bool
    active_default: Optional[str] = None
    available_models: List[ModelInfo] = Field(default_factory=list)
    all_models: List[ModelInfo] = Field(default_factory=list)
    models_dir: str
    versions: Dict[str, str] = Field(default_factory=dict)


class BubbleResult(BaseModel):
    id: int = Field(..., description="1-indexed reading order ID")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    confidence: float
    ocr_confidence: Optional[float] = Field(
        default=None,
        description="Area-weighted OCR confidence (0..1) when available from EasyOCR",
    )
    ocr_text: str = ""
    normalized_text: str = ""
    translated_text: str = ""
    skipped: bool = False
    skip_reason: Optional[str] = None
    is_dark_bubble: bool = False
    bg_color: List[int] = Field(default_factory=lambda: [255, 255, 255], description="Estimated RGB background")
    text_box: Optional[List[int]] = Field(
        default=None,
        description="Safe interior [tx1, ty1, tx2, ty2] inside the bubble contour (ignoring speech tails)",
    )
    ocr_boxes: List[List[int]] = Field(
        default_factory=list,
        description="Detected page-space text-line boxes [x1, y1, x2, y2] used for surgical inpainting",
    )
    font_size_used: Optional[int] = None


class TelemetryData(BaseModel):
    detect_ms: float
    ocr_ms: float
    translate_ms: float
    inpaint_ms: float
    render_ms: float
    total_ms: float
    memory_mb: float
    bubbles_detected: int
    bubbles_translated: int
    bubbles_skipped: int
    bubbles_filtered_nested: int
    bubbles_filtered_edge: int
    model_used: str
    device: str
    image_width: int
    image_height: int
    translator_engine: str
    cache_hits: int = 0
    detected_source_lang: Optional[str] = None
    avg_detect_conf: Optional[float] = None
    min_detect_conf: Optional[float] = None
    avg_ocr_conf: Optional[float] = None
    min_ocr_conf: Optional[float] = None


class TranslateResponse(BaseModel):
    translated_image_b64: str
    inpainted_image_b64: str
    debug_image_b64: str
    bubbles: List[BubbleResult]
    telemetry: TelemetryData


class DetectOnlyResponse(BaseModel):
    debug_image_b64: str
    bubbles: List[BubbleResult]
    detect_ms: float
    bubbles_filtered_nested: int
    bubbles_filtered_edge: int
    model_used: str
    device: str
    image_width: int
    image_height: int


class RerenderBubbleInput(BaseModel):
    id: int
    bbox: List[int] = Field(..., min_length=4, max_length=4)
    translated_text: str = ""
    skipped: bool = False
    is_dark_bubble: bool = False
    bg_color: List[int] = Field(default_factory=lambda: [255, 255, 255])
    text_box: Optional[List[int]] = None


class RerenderRequest(BaseModel):
    inpainted_image_b64: str
    bubbles: List[RerenderBubbleInput]


class RerenderResponse(BaseModel):
    translated_image_b64: str
    render_ms: float
    font_sizes: Dict[int, int] = Field(default_factory=dict)


class SeamPatch(BaseModel):
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] in target panel space")
    translated_b64: Optional[str] = None
    inpainted_b64: Optional[str] = None
    debug_b64: Optional[str] = None


class TranslateSeamResponse(BaseModel):
    seam_updated: bool
    top_patches: List[SeamPatch] = Field(default_factory=list)
    bottom_patches: List[SeamPatch] = Field(default_factory=list)
    seam_bubbles: List[BubbleResult] = Field(default_factory=list)
    top_added_bubbles: List[BubbleResult] = Field(default_factory=list)
    bottom_added_bubbles: List[BubbleResult] = Field(default_factory=list)
    replaced_top_bubble_ids: List[int] = Field(default_factory=list)
    replaced_bottom_bubble_ids: List[int] = Field(default_factory=list)
    top_image_width: int = 0
    top_image_height: int = 0
    bottom_image_width: int = 0
    bottom_image_height: int = 0
    detected_source_lang: Optional[str] = None
    detect_ms: float = 0.0
    ocr_ms: float = 0.0
    translate_ms: float = 0.0
    inpaint_ms: float = 0.0
    render_ms: float = 0.0
    total_ms: float = 0.0
    model_used: str = ""
    device: str = ""


class SampleInfo(BaseModel):
    id: str
    title: str
    domain: str
    source_lang: str
    target_lang: str
    filename: str
    description: str
    available: bool
    url: str
