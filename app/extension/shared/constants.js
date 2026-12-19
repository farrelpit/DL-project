/* Shared configuration & GitHub-aligned Deep Learning options for Comic DL Translator */
(function (root) {
  "use strict";

  const STORAGE_KEY_SETTINGS = "cbt_settings";
  const STORAGE_KEY_HISTORY = "cbt_history";
  const MAX_HISTORY_ITEMS = 20;
  const SETTINGS_VERSION = 3;

  const DEFAULT_SETTINGS = {
    settingsVersion: SETTINGS_VERSION,
    enabled: true,
    disabledHosts: [],
    autoTranslate: true,
    apiBaseUrl: "http://127.0.0.1:8000",
    modelId: "manwga_exp5_dark_yolov8s",
    translatorEngine: "google",
    sourceLang: "auto",
    targetLang: "id",
    confThreshold: 0.30,
    filterEdgeBanners: true,
    viewMode: "translated",
    showFloatingToolbar: true,
    showDebugMetrics: false,
    stitchSeams: true,
    minImageSize: 220,
  };

  // Aligned with app/backend/config.py (farrelpit/DL-project)
  const FALLBACK_MODELS = [
    {
      id: "manwga_exp5_dark_yolov8s",
      name: "YOLOv8s exp5 (All-Domain + Dark)",
      short_name: "YOLOv8s exp5",
      mode_label: "Best All-Domain",
      available: true,
      metrics: { map50: 0.9862, dark_stress_map50: 0.9839, cpu_ms_ref: 342.9, size_mb: 21.46 },
    },
    {
      id: "manwga_exp1_yolov8n",
      name: "YOLOv8n exp1 (Fast CPU)",
      short_name: "YOLOv8n exp1",
      mode_label: "Fast CPU",
      available: true,
      metrics: { map50: 0.9865, map50_95: 0.8402, cpu_ms_ref: 158.8, size_mb: 6.21 },
    },
    {
      id: "manwga_exp4_yolov8s",
      name: "YOLOv8s exp4 (Baseline)",
      short_name: "YOLOv8s exp4",
      mode_label: "Baseline",
      available: true,
      metrics: { map50: 0.9873, dark_stress_map50: 0.7210, cpu_ms_ref: 363.7, size_mb: 21.48 },
    },
    {
      id: "manwga_exp2_color_yolov8n",
      name: "YOLOv8n exp2 (Color-Aug)",
      short_name: "YOLOv8n exp2",
      mode_label: "Color-Aug",
      available: true,
      metrics: { map50: 0.9855, dark_stress_map50: 0.8280, cpu_ms_ref: 124.2, size_mb: 6.21 },
    },
  ];

  const SOURCE_LANGS = [
    { value: "auto", label: "Auto Detect" },
    { value: "ja", label: "Japanese (RTL)" },
    { value: "ko", label: "Korean (LTR)" },
    { value: "zh", label: "Chinese (LTR)" },
    { value: "en", label: "English (LTR)" },
  ];

  const TARGET_LANGS = [
    { value: "id", label: "Indonesian" },
    { value: "en", label: "English" },
  ];

  const TRANSLATOR_ENGINES = [
    { value: "google", label: "Online Batch" },
    { value: "marian_local", label: "Local MarianMT" },
  ];

  const VIEW_MODES = [
    { value: "translated", label: "Translated" },
    { value: "debug", label: "Debug Boxes" },
    { value: "inpainted", label: "Inpainted" },
  ];

  const OPTION_TOOLTIPS = {
    model: "Trained YOLOv8 detector weights: exp5 (best accuracy & dark bubbles) or exp1 (2.2x faster CPU).",
    engine: "Online Batch uses fast Google/MyMemory MT; Local MarianMT runs offline seq2seq.",
    source: "Auto Detect chooses between Korean, Japanese, Chinese, or English automatically, or pick one manually.",
    target: "Target output language rendered inside speech bubbles.",
    auto: "Automatically translate visible and newly scrolled panels.",
    edge: "Filter flat scanlator watermarks in top/bottom 4% edges.",
    debug: "Overlay YOLOv8 bounding boxes, confidence scores, and reading order.",
    metrics: "Show per-stage timing (Detect, OCR, Translate, Inpaint, Render) and Detect/OCR confidence stats.",
    toolbar: "Show compact floating toolbar over comic panels on web pages.",
    seam: "Automatically stitch speech bubbles split across adjacent webtoon image slices.",
    conf: "Detection confidence (0.15 = higher recall, 0.85 = stricter precision).",
    view: "Switch display between Translated, Debug Boxes, or Clean Inpainted.",
    minsize: "Minimum width & height (px) for an image to be treated as a comic panel.",
  };

  const VALID_SOURCE_LANGS = new Set(SOURCE_LANGS.map((l) => l.value));

  function mergeSettings(raw) {
    const merged = Object.assign({}, DEFAULT_SETTINGS, raw || {});
    const prevVersion = raw ? Number(raw.settingsVersion || 1) : SETTINGS_VERSION;
    if (prevVersion < 2) {
      // One-time migration from v1 default ('ja') to v2 default ('auto')
      merged.sourceLang = "auto";
    }
    if (prevVersion < 3) {
      // One-time migration to v3 defaults: Auto Translate ON, Edge Filter ON, Debug View OFF
      merged.autoTranslate = true;
      merged.filterEdgeBanners = true;
      if (merged.viewMode === "debug") {
        merged.viewMode = "translated";
      }
    }
    merged.settingsVersion = SETTINGS_VERSION;
    if (!VALID_SOURCE_LANGS.has(merged.sourceLang)) {
      merged.sourceLang = DEFAULT_SETTINGS.sourceLang;
    }
    if (!Array.isArray(merged.disabledHosts)) {
      merged.disabledHosts = [];
    }
    merged.showDebugMetrics = Boolean(merged.showDebugMetrics);
    merged.stitchSeams = merged.stitchSeams !== false;
    merged.confThreshold = Math.max(0.15, Math.min(0.85, Number(merged.confThreshold) || 0.30));
    merged.minImageSize = Math.max(100, Math.min(800, Number(merged.minImageSize) || 220));
    merged.apiBaseUrl = String(merged.apiBaseUrl || DEFAULT_SETTINGS.apiBaseUrl).replace(/\/+$/, "");
    return merged;
  }

  function isHostEnabled(settings, hostname) {
    if (!settings || !settings.enabled) return false;
    if (!hostname) return true;
    return !settings.disabledHosts.includes(hostname);
  }

  root.CBT_SHARED = {
    STORAGE_KEY_SETTINGS,
    STORAGE_KEY_HISTORY,
    MAX_HISTORY_ITEMS,
    SETTINGS_VERSION,
    DEFAULT_SETTINGS,
    FALLBACK_MODELS,
    SOURCE_LANGS,
    TARGET_LANGS,
    TRANSLATOR_ENGINES,
    VIEW_MODES,
    OPTION_TOOLTIPS,
    mergeSettings,
    isHostEnabled,
  };
})(typeof globalThis !== "undefined" ? globalThis : self);
