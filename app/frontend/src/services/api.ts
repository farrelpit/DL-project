import type {
  DetectOnlyResponse,
  HealthResponse,
  RerenderBubbleInput,
  RerenderResponse,
  SampleInfo,
  TranslateResponse,
  TranslationConfig,
} from "../types";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `HTTP ${res.status} (${res.statusText})`;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function reloadModels(): Promise<HealthResponse> {
  const res = await fetch("/api/models/reload", { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSamples(): Promise<SampleInfo[]> {
  const res = await fetch("/api/samples");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSampleFile(sample: SampleInfo): Promise<File> {
  const res = await fetch(sample.url);
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  return new File([blob], sample.filename, { type: blob.type || "image/png" });
}

export async function translatePage(
  file: File,
  config: TranslationConfig,
): Promise<TranslateResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("source_lang", config.sourceLang);
  form.append("target_lang", config.targetLang);
  if (config.modelId) form.append("model_id", config.modelId);
  form.append("conf_threshold", String(config.confThreshold));
  form.append("filter_edge_banners", String(config.filterEdgeBanners));
  form.append("translator_engine", config.translatorEngine);

  const res = await fetch("/api/translate", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function detectBubblesOnly(
  file: File,
  config: TranslationConfig,
): Promise<DetectOnlyResponse> {
  const form = new FormData();
  form.append("file", file);
  if (config.modelId) form.append("model_id", config.modelId);
  form.append("conf_threshold", String(config.confThreshold));
  form.append("filter_edge_banners", String(config.filterEdgeBanners));
  form.append("source_lang", config.sourceLang);

  const res = await fetch("/api/detect-only", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function rerenderPage(
  inpaintedImageB64: string,
  bubbles: RerenderBubbleInput[],
): Promise<RerenderResponse> {
  const res = await fetch("/api/rerender", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      inpainted_image_b64: inpaintedImageB64,
      bubbles,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
