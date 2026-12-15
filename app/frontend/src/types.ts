export type SourceLang = "auto" | "ja" | "ko" | "zh" | "en";
export type TargetLang = "id" | "en";
export type TranslatorEngine = "google" | "marian_local";
export type ViewMode = "compare" | "translated" | "debug" | "inpainted";

export interface ModelInfo {
  id: string;
  name: string;
  short_name: string;
  filename: string;
  mode_label: string;
  imgsz: number;
  available: boolean;
  file_size_mb: number | null;
  description: string;
  metrics: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  device: string;
  ready_for_inference: boolean;
  active_default: string | null;
  available_models: ModelInfo[];
  all_models: ModelInfo[];
  models_dir: string;
  versions: Record<string, string>;
}

export interface BubbleResult {
  id: number;
  bbox: [number, number, number, number];
  confidence: number;
  ocr_confidence?: number | null;
  ocr_text: string;
  normalized_text: string;
  translated_text: string;
  skipped: boolean;
  skip_reason: string | null;
  is_dark_bubble: boolean;
  bg_color: [number, number, number];
  text_box?: [number, number, number, number] | null;
  font_size_used: number | null;
}

export interface TelemetryData {
  detect_ms: number;
  ocr_ms: number;
  translate_ms: number;
  inpaint_ms: number;
  render_ms: number;
  total_ms: number;
  memory_mb: number;
  bubbles_detected: number;
  bubbles_translated: number;
  bubbles_skipped: number;
  bubbles_filtered_nested: number;
  bubbles_filtered_edge: number;
  model_used: string;
  device: string;
  image_width: number;
  image_height: number;
  translator_engine: string;
  cache_hits: number;
  detected_source_lang?: string | null;
  avg_detect_conf?: number | null;
  min_detect_conf?: number | null;
  avg_ocr_conf?: number | null;
  min_ocr_conf?: number | null;
}

export interface TranslateResponse {
  translated_image_b64: string;
  inpainted_image_b64: string;
  debug_image_b64: string;
  bubbles: BubbleResult[];
  telemetry: TelemetryData;
}

export interface DetectOnlyResponse {
  debug_image_b64: string;
  bubbles: BubbleResult[];
  detect_ms: number;
  bubbles_filtered_nested: number;
  bubbles_filtered_edge: number;
  model_used: string;
  device: string;
  image_width: number;
  image_height: number;
}

export interface RerenderBubbleInput {
  id: number;
  bbox: [number, number, number, number];
  translated_text: string;
  skipped: boolean;
  is_dark_bubble: boolean;
  bg_color: [number, number, number];
  text_box?: [number, number, number, number] | null;
}

export interface RerenderResponse {
  translated_image_b64: string;
  render_ms: number;
  font_sizes: Record<string, number>;
}

export interface SampleInfo {
  id: string;
  title: string;
  domain: string;
  source_lang: SourceLang;
  target_lang: TargetLang;
  filename: string;
  description: string;
  available: boolean;
  url: string;
}

export interface TranslationConfig {
  sourceLang: SourceLang;
  targetLang: TargetLang;
  modelId: string;
  confThreshold: number;
  filterEdgeBanners: boolean;
  translatorEngine: TranslatorEngine;
  showDebugMetrics: boolean;
}
