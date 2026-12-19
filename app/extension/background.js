importScripts("shared/constants.js");

const {
  STORAGE_KEY_SETTINGS,
  STORAGE_KEY_HISTORY,
  MAX_HISTORY_ITEMS,
  SETTINGS_VERSION,
  DEFAULT_SETTINGS,
  mergeSettings,
} = self.CBT_SHARED;

async function reinjectOpenTabs() {
  if (!chrome.scripting || !chrome.tabs) return;
  try {
    const tabs = await chrome.tabs.query({ url: ["http://*/*", "https://*/*"] });
    for (const tab of tabs) {
      if (!tab.id || tab.discarded) continue;
      try {
        await chrome.scripting.insertCSS({
          target: { tabId: tab.id },
          files: ["content/content.css"],
        });
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ["shared/constants.js", "content/content.js"],
        });
      } catch {
        // Ignore protected or unloaded tabs
      }
    }
  } catch (err) {
    console.warn("[ComicDL] Auto-reinject skipped:", err);
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  const existing = await chrome.storage.local.get(STORAGE_KEY_SETTINGS);
  const raw = existing[STORAGE_KEY_SETTINGS];
  if (!raw || Number(raw.settingsVersion || 1) < SETTINGS_VERSION) {
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: mergeSettings(raw) });
  }
  // Automatically re-inject fresh content scripts into open tabs so Reload never leaves stale invalidated bars
  await reinjectOpenTabs();
});

async function getSettings() {
  const res = await chrome.storage.local.get(STORAGE_KEY_SETTINGS);
  const raw = res[STORAGE_KEY_SETTINGS];
  const merged = mergeSettings(raw);
  if (!raw || Number(raw.settingsVersion || 1) < SETTINGS_VERSION) {
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: merged });
  }
  return merged;
}

function extractImageLabel(imageUrl) {
  if (!imageUrl || typeof imageUrl !== "string" || imageUrl.startsWith("data:")) return "";
  try {
    const u = new URL(imageUrl);
    const seg = decodeURIComponent(u.pathname.split("/").filter(Boolean).pop() || "");
    if (!seg) return "";
    return seg.length > 36 ? `${seg.slice(0, 22)}...${seg.slice(-11)}` : seg;
  } catch {
    return "";
  }
}

async function appendHistory(entry) {
  try {
    const res = await chrome.storage.local.get(STORAGE_KEY_HISTORY);
    const list = Array.isArray(res[STORAGE_KEY_HISTORY]) ? res[STORAGE_KEY_HISTORY] : [];
    list.unshift(entry);
    await chrome.storage.local.set({
      [STORAGE_KEY_HISTORY]: list.slice(0, MAX_HISTORY_ITEMS),
    });
  } catch (err) {
    console.warn("[ComicDL] Failed to save history:", err);
  }
}

async function updateHistoryEntry(historyId, patch) {
  if (!historyId) return false;
  try {
    const res = await chrome.storage.local.get(STORAGE_KEY_HISTORY);
    const list = Array.isArray(res[STORAGE_KEY_HISTORY]) ? res[STORAGE_KEY_HISTORY] : [];
    const idx = list.findIndex((item) => item && item.id === historyId);
    if (idx === -1) return false;
    const prev = list[idx];
    const nextTelemetry = patch.telemetry
      ? Object.assign({}, prev.telemetry || {}, patch.telemetry)
      : prev.telemetry;
    list[idx] = Object.assign({}, prev, {
      ...(Array.isArray(patch.bubbles) ? { bubbles: patch.bubbles } : {}),
      ...(nextTelemetry ? { telemetry: nextTelemetry } : {}),
      ...(patch.detectedSourceLang ? { detectedSourceLang: patch.detectedSourceLang } : {}),
      ...(patch.seamStitched !== undefined ? { seamStitched: Boolean(patch.seamStitched) } : {}),
    });
    await chrome.storage.local.set({ [STORAGE_KEY_HISTORY]: list });
    return true;
  } catch (err) {
    console.warn("[ComicDL] Failed to update history entry:", err);
    return false;
  }
}

async function dataUrlToBlob(dataUrl) {
  const resp = await fetch(dataUrl);
  return await resp.blob();
}

async function fetchImageAsBlob(imageUrl, pageUrl) {
  const headers = {};
  const resp = await fetch(imageUrl, {
    method: "GET",
    credentials: "include",
    referrer: pageUrl || undefined,
    headers,
  });
  if (!resp.ok) {
    throw new Error(`Failed to fetch source image (HTTP ${resp.status})`);
  }
  const blob = await resp.blob();
  if (!blob || blob.size === 0) {
    throw new Error("Source image from page is empty.");
  }
  return blob;
}

function guessExtension(mimeType) {
  if (!mimeType) return "png";
  if (mimeType.includes("jpeg") || mimeType.includes("jpg")) return "jpg";
  if (mimeType.includes("webp")) return "webp";
  return "png";
}

async function handleApiTranslate(payload) {
  // Keep MV3 service worker awake during long local CPU inference (>30s)
  const keepAlive = setInterval(() => {
    try {
      chrome.runtime.getPlatformInfo(() => {});
    } catch {}
  }, 20000);
  try {
    const settings = mergeSettings(payload.settings || (await getSettings()));
    const apiBase = settings.apiBaseUrl;

    let imageBlob;
    if (payload.imageDataUrl) {
      imageBlob = await dataUrlToBlob(payload.imageDataUrl);
    } else if (payload.imageUrl) {
      imageBlob = await fetchImageAsBlob(payload.imageUrl, payload.pageUrl);
    } else {
      throw new Error("No image provided for processing.");
    }

    // If image type isn't standard PNG/JPEG/WEBP (e.g. octet-stream or AVIF fallback), prefer png if converted
    const ext = guessExtension(imageBlob.type);
    const fileName = `panel_${Date.now()}.${ext}`;

    const form = new FormData();
    form.append("file", imageBlob, fileName);
    form.append("source_lang", settings.sourceLang);
    form.append("model_id", settings.modelId || "");
    form.append("conf_threshold", String(settings.confThreshold));
    form.append("filter_edge_banners", String(Boolean(settings.filterEdgeBanners)));

    let endpoint = `${apiBase}/api/translate`;
    if (payload.detectOnly) {
      endpoint = `${apiBase}/api/detect-only`;
    } else {
      form.append("target_lang", settings.targetLang);
      form.append("translator_engine", settings.translatorEngine || "google");
    }

    let resp;
    try {
      resp = await fetch(endpoint, { method: "POST", body: form });
    } catch (networkErr) {
      throw new Error(
        `Cannot reach DL backend (${apiBase}). Make sure FastAPI server is running.`
      );
    }

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson && errJson.detail) detail = errJson.detail;
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }

    const data = await resp.json();

    if (!payload.detectOnly && data && data.telemetry) {
      const historyId = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      await appendHistory({
        id: historyId,
        timestamp: Date.now(),
        pageTitle: payload.pageTitle || "Comic Page",
        pageUrl: payload.pageUrl || "",
        imageUrl: payload.imageUrl || "",
        imageLabel: extractImageLabel(payload.imageUrl),
        sourceLang: settings.sourceLang,
        detectedSourceLang: data.telemetry.detected_source_lang || null,
        targetLang: settings.targetLang,
        modelUsed: data.telemetry.model_used || settings.modelId,
        translatorEngine: data.telemetry.translator_engine || settings.translatorEngine,
        telemetry: data.telemetry,
        seamStitched: false,
        bubbles: (data.bubbles || []).map((b) => ({
          id: b.id,
          confidence: b.confidence,
          ocr_confidence: b.ocr_confidence ?? null,
          ocr_text: b.ocr_text,
          translated_text: b.translated_text,
          skipped: b.skipped,
        })),
      });
      data._historyId = historyId;
    }

    return data;
  } finally {
    clearInterval(keepAlive);
  }
}

async function resolveImageBlob(dataUrl, imageUrl, pageUrl) {
  if (dataUrl) {
    return await dataUrlToBlob(dataUrl);
  }
  if (imageUrl) {
    return await fetchImageAsBlob(imageUrl, pageUrl);
  }
  throw new Error("No image provided for seam stitching.");
}

async function handleApiTranslateSeam(payload) {
  const keepAlive = setInterval(() => {
    try {
      chrome.runtime.getPlatformInfo(() => {});
    } catch {}
  }, 20000);
  try {
    const settings = mergeSettings(payload.settings || (await getSettings()));
    const apiBase = settings.apiBaseUrl;

    const [topBlob, bottomBlob] = await Promise.all([
      resolveImageBlob(payload.topImageDataUrl, payload.topImageUrl, payload.pageUrl),
      resolveImageBlob(payload.bottomImageDataUrl, payload.bottomImageUrl, payload.pageUrl),
    ]);

    const form = new FormData();
    form.append("top_file", topBlob, `seam_top_${Date.now()}.${guessExtension(topBlob.type)}`);
    form.append("bottom_file", bottomBlob, `seam_bot_${Date.now()}.${guessExtension(bottomBlob.type)}`);
    form.append("source_lang", settings.sourceLang);
    if (payload.hintSourceLang) {
      form.append("hint_source_lang", String(payload.hintSourceLang));
    }
    form.append("target_lang", settings.targetLang);
    form.append("model_id", settings.modelId || "");
    form.append("conf_threshold", String(settings.confThreshold));
    form.append("translator_engine", settings.translatorEngine || "google");
    form.append("detect_only", String(Boolean(payload.detectOnly)));
    if (payload.topExistingBubbles) {
      form.append("top_existing_bubbles", JSON.stringify(payload.topExistingBubbles));
    }
    if (payload.bottomExistingBubbles) {
      form.append("bottom_existing_bubbles", JSON.stringify(payload.bottomExistingBubbles));
    }

    let resp;
    try {
      resp = await fetch(`${apiBase}/api/translate-seam`, { method: "POST", body: form });
    } catch {
      throw new Error(`Cannot reach DL backend (${apiBase}) for seam stitching.`);
    }

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errJson = await resp.json();
        if (errJson && errJson.detail) detail = errJson.detail;
      } catch {
        // ignore parse failure
      }
      throw new Error(detail);
    }

    return await resp.json();
  } finally {
    clearInterval(keepAlive);
  }
}

async function handleHealthCheck(apiBaseUrl, reload = false) {
  const settings = await getSettings();
  const base = (apiBaseUrl || settings.apiBaseUrl).replace(/\/+$/, "");
  const url = reload ? `${base}/api/models/reload` : `${base}/api/health`;
  const method = reload ? "POST" : "GET";

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5000);
  try {
    const resp = await fetch(url, { method, signal: controller.signal });
    if (!resp.ok) {
      throw new Error(`Backend HTTP ${resp.status}`);
    }
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

async function handleRerender(payload) {
  const settings = await getSettings();
  const base = (payload.apiBaseUrl || settings.apiBaseUrl).replace(/\/+$/, "");
  const resp = await fetch(`${base}/api/rerender`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      inpainted_image_b64: payload.inpainted_image_b64,
      bubbles: payload.bubbles,
    }),
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = err.detail;
    } catch {}
    throw new Error(detail);
  }
  return await resp.json();
}

async function handleDownload(payload) {
  const url = payload.dataUrl || payload.url;
  if (!url) throw new Error("No image available to download.");
  const filename = (payload.filename || `comic_translated_${Date.now()}.png`).replace(
    /[<>:"/\\|?*]+/g,
    "_"
  );
  const downloadId = await chrome.downloads.download({
    url,
    filename,
    saveAs: false,
  });
  return { downloadId, filename };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  (async () => {
    try {
      switch (message?.type) {
        case "CBT_GET_HEALTH": {
          const data = await handleHealthCheck(message.apiBaseUrl, false);
          sendResponse({ ok: true, data });
          break;
        }
        case "CBT_RELOAD_MODELS": {
          const data = await handleHealthCheck(message.apiBaseUrl, true);
          sendResponse({ ok: true, data });
          break;
        }
        case "CBT_TRANSLATE_IMAGE": {
          const data = await handleApiTranslate(message.payload || {});
          sendResponse({ ok: true, data });
          break;
        }
        case "CBT_TRANSLATE_SEAM": {
          const data = await handleApiTranslateSeam(message.payload || {});
          sendResponse({ ok: true, data });
          break;
        }
        case "CBT_UPDATE_HISTORY_ENTRY": {
          const p = message.payload || {};
          const updated = await updateHistoryEntry(p.historyId, p);
          sendResponse({ ok: true, data: { updated } });
          break;
        }
        case "CBT_RERENDER_IMAGE": {
          const data = await handleRerender(message.payload || {});
          sendResponse({ ok: true, data });
          break;
        }
        case "CBT_DOWNLOAD_IMAGE": {
          const data = await handleDownload(message.payload || {});
          sendResponse({ ok: true, data });
          break;
        }
        default:
          sendResponse({ ok: false, error: `Unknown message type: ${message?.type}` });
      }
    } catch (err) {
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  })();
  return true; // keep message channel open for async response
});
