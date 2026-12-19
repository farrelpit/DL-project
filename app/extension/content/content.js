/* Floating App Content Script - Comic DL Translator */
(function () {
  "use strict";

  const INSTANCE_ID = `${chrome?.runtime?.id || "ext"}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  if (window.__CBT_CONTENT_LOADED__ && document.getElementById("cbt-floating-host")) {
    return;
  }
  window.__CBT_CONTENT_LOADED__ = INSTANCE_ID;
  // Clean up any stale floating host left behind by a previously reloaded extension instance
  document.querySelectorAll("#cbt-floating-host").forEach((node) => node.remove());

  const {
    STORAGE_KEY_SETTINGS,
    SETTINGS_VERSION,
    FALLBACK_MODELS,
    SOURCE_LANGS,
    TARGET_LANGS,
    TRANSLATOR_ENGINES,
    VIEW_MODES,
    OPTION_TOOLTIPS,
    mergeSettings,
    isHostEnabled,
  } = globalThis.CBT_SHARED;

  const HOST_NAME = location.hostname || "local";
  const PANEL_STATE = new WeakMap(); // Element -> { originalSrc, originalSrcset, originalCanvasDataUrl, translatedB64, debugB64, inpaintedB64, bubbles, telemetry, viewMode, status, error, runId, lastDetectOnly }
  const STITCHED_SEAMS = new WeakMap(); // topEl -> { botEl, signature }
  const ACTIVE_SEAM_PANELS = new WeakSet();
  const PANEL_LIST = new Set();

  let settings = mergeSettings(null);
  let healthData = null;
  let activePanel = null;
  let hoveredPanel = null;
  let settingsPopoverOpen = false;
  let activeDrawerTab = "translate"; // "translate" | "bubbles" | "settings"
  let advancedOpen = false;
  let toolbarCollapsed = false;
  let positionRaf = null;
  let autoScanTimer = null;
  let autoQueueRunning = false;
  let lastMetricsSnapshot = null; // { telemetry, bubbles }
  let metricsHudExpanded = false; // Collapsed by default; click the yellow/green/blue metrics chip to toggle
  let pinnedPos = null; // { left, top } when user drags floating bar manually
  const autoQueue = [];

  try {
    const savedPos = sessionStorage.getItem("cbt_toolbar_pos");
    if (savedPos) {
      const parsed = JSON.parse(savedPos);
      if (parsed && Number.isFinite(parsed.left) && Number.isFinite(parsed.top)) {
        pinnedPos = { left: parsed.left, top: parsed.top };
      }
    }
  } catch {}

  // Load bundled Google Sans & Fira Code fonts cleanly (respecting strict page CSP if present)
  try {
    const loadFace = (family, file, descriptors) => {
      const face = new FontFace(family, `url("${chrome.runtime.getURL(`fonts/${file}`)}")`, descriptors);
      face.load().then((loaded) => document.fonts.add(loaded)).catch(() => {});
    };
    loadFace("ComicDL Sans", "GoogleSans-Variable.woff2", { weight: "400 700", style: "normal" });
    loadFace("ComicDL Mono", "FiraCode-Variable.woff2", { weight: "400 700", style: "normal" });
  } catch {}

  // Create Shadow DOM Host
  const shadowHost = document.createElement("div");
  shadowHost.id = "cbt-floating-host";
  shadowHost.style.cssText =
    "position:fixed;top:0;left:0;width:0;height:0;z-index:2147483647;pointer-events:none;";
  const shadow = shadowHost.attachShadow({ mode: "open" });

  const SHADOW_STYLES = `
    :host {
      all: initial;
      font-family: "ComicDL Sans", "Google Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #eceef2;
      -webkit-font-smoothing: antialiased;
    }
    * { box-sizing: border-box; }

    .cbt-root {
      position: fixed;
      top: 14px;
      left: 14px;
      max-width: calc(100vw - 16px);
      z-index: 2147483647;
      pointer-events: none;
      display: none;
      flex-direction: column;
      align-items: flex-start;
      gap: 8px;
      transition: opacity 0.15s ease;
    }
    .cbt-root.visible {
      display: flex;
    }
    .cbt-root.dragging {
      transition: none !important;
      user-select: none;
    }
    .cbt-bar-row {
      cursor: grab;
      touch-action: none;
      user-select: none;
      -webkit-user-select: none;
    }
    .cbt-bar-row img,
    .cbt-bar-row svg {
      -webkit-user-drag: none;
      user-select: none;
      pointer-events: none;
    }
    .cbt-root.dragging .cbt-bar-row,
    .cbt-root.dragging .cbt-bar-row * {
      cursor: grabbing !important;
    }
    .cbt-root .cbt-metrics-hud,
    .cbt-root .cbt-drawer,
    .cbt-root .cbt-toast {
      position: absolute;
      top: calc(100% + 8px);
      left: 0;
      z-index: 2;
    }
    .cbt-root .cbt-toast {
      z-index: 4;
    }
    .cbt-root.flip-up .cbt-metrics-hud,
    .cbt-root.flip-up .cbt-drawer,
    .cbt-root.flip-up .cbt-toast {
      top: auto;
      bottom: calc(100% + 8px);
    }
    .cbt-root.flip-left .cbt-metrics-hud,
    .cbt-root.flip-left .cbt-drawer,
    .cbt-root.flip-left .cbt-toast {
      left: auto;
      right: 0;
    }

    .cbt-bar-row {
      display: flex;
      align-items: center;
      gap: 8px;
      pointer-events: auto;
    }

    .cbt-brand-btn {
      width: 38px;
      height: 38px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.24);
      background: rgba(24, 25, 29, 0.32);
      backdrop-filter: blur(28px) saturate(180%);
      -webkit-backdrop-filter: blur(28px) saturate(180%);
      box-shadow: 0 8px 28px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.18);
      display: inline-flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      padding: 6px;
      transition: transform 0.16s cubic-bezier(0.2, 0.8, 0.2, 1), background 0.16s ease, border-color 0.16s ease;
    }
    .cbt-brand-btn:hover {
      transform: scale(1.06);
      background: rgba(24, 25, 29, 0.48);
      border-color: rgba(255, 255, 255, 0.36);
    }
    .cbt-brand-btn img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .cbt-pill {
      display: inline-flex;
      align-items: center;
      gap: 3px;
      padding: 4px 6px;
      border-radius: 999px;
      background: rgba(22, 23, 28, 0.72);
      border: 1px solid rgba(255, 255, 255, 0.14);
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.08);
      backdrop-filter: blur(28px) saturate(175%);
      -webkit-backdrop-filter: blur(28px) saturate(175%);
    }
    .cbt-pill.hidden {
      display: none;
    }

    .cbt-icon-btn {
      position: relative;
      height: 30px;
      min-width: 32px;
      padding: 0 8px;
      border: none;
      border-radius: 999px;
      background: transparent;
      color: #b7bcc6;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
      cursor: pointer;
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      transition: background 0.14s ease, color 0.14s ease;
    }
    .cbt-icon-btn:hover {
      background: rgba(255, 255, 255, 0.08);
      color: #ffffff;
    }
    .cbt-icon-btn:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }
    .cbt-icon-btn.primary {
      background: #dce7ff;
      color: #0f141e;
    }
    .cbt-icon-btn.primary:hover {
      background: #ebf1ff;
      color: #0f141e;
    }
    .cbt-icon-btn.auto-on {
      background: rgba(167, 243, 208, 0.15);
      color: #a7f3d0;
    }
    .cbt-icon-btn.active-view {
      background: rgba(220, 231, 255, 0.14);
      color: #dce7ff;
    }

    .cbt-divider {
      width: 1px;
      height: 16px;
      background: rgba(255, 255, 255, 0.09);
      margin: 0 3px;
    }

    .cbt-badge-btn {
      height: 30px;
      padding: 2px 10px;
      border: none;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.05);
      color: #eceef2;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      line-height: 1.08;
      cursor: pointer;
      transition: background 0.14s ease;
    }
    .cbt-badge-btn:hover {
      background: rgba(255, 255, 255, 0.11);
    }
    .cbt-badge-btn.ready {
      color: #a7f3d0;
    }
    .cbt-badge-btn.offline {
      color: #fde68a;
    }
    .cbt-badge-top {
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 10.5px;
      font-weight: 500;
      font-variant-numeric: tabular-nums;
      color: inherit;
    }
    .cbt-badge-sub {
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 9.5px;
      font-weight: 500;
      font-variant-numeric: tabular-nums;
      color: #b7bcc6;
    }

    @keyframes cbt-spin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }
    .cbt-spin {
      animation: cbt-spin 0.9s linear infinite;
    }

    /* Toast */
    .cbt-toast {
      pointer-events: auto;
      max-width: min(336px, calc(100vw - 28px));
      padding: 8px 14px;
      border-radius: 14px;
      background: #24262b;
      border: 1px solid rgba(255, 255, 255, 0.13);
      color: #eceef2;
      font-size: 11.5px;
      font-weight: 500;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      box-shadow: 0 8px 22px rgba(0, 0, 0, 0.45);
      display: none;
    }
    .cbt-toast.error {
      border-color: rgba(252, 165, 165, 0.45);
      color: #fca5a5;
    }
    .cbt-toast.show { display: block; }

    /* Shadow Tooltip */
    .cbt-tooltip {
      position: fixed;
      z-index: 2147483647;
      max-width: 240px;
      padding: 7px 11px;
      border-radius: 12px;
      background: #282a30;
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: #f3f4f6;
      font-size: 11px;
      line-height: 1.35;
      box-shadow: 0 8px 22px rgba(0, 0, 0, 0.52);
      pointer-events: none;
      opacity: 0;
      transition: opacity 0.12s ease;
    }
    .cbt-tooltip.visible {
      opacity: 1;
    }

    /* In-Page Full Settings Floating Drawer (Gemini Matte + Pastel) */
    .cbt-drawer {
      pointer-events: auto;
      width: min(352px, calc(100vw - 20px));
      max-height: min(560px, calc(100dvh - 88px));
      background: rgba(18, 19, 22, 0.88);
      backdrop-filter: blur(32px) saturate(165%);
      -webkit-backdrop-filter: blur(32px) saturate(165%);
      border: 1px solid rgba(255, 255, 255, 0.11);
      border-radius: 26px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.6);
      display: none;
      flex-direction: column;
      overflow: hidden;
      color: #eceef2;
    }
    .cbt-drawer.open {
      display: flex;
    }
    .cbt-drawer-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 12px 15px;
      background: transparent;
      border-bottom: 1px solid rgba(255, 255, 255, 0.065);
    }
    .cbt-drawer-title-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .cbt-drawer-logo {
      width: 28px;
      height: 28px;
      object-fit: contain;
      display: block;
    }
    .cbt-drawer-title {
      font-size: 14px;
      font-weight: 600;
      letter-spacing: -0.01em;
      color: #ffffff;
      line-height: 1.15;
    }
    .cbt-drawer-sub {
      font-size: 10.5px;
      color: #7f8591;
    }
    .cbt-status-chip {
      display: inline-flex;
      align-items: center;
      padding: 5px 11px;
      border-radius: 999px;
      background: rgba(253, 230, 138, 0.11);
      border: 1px solid rgba(253, 230, 138, 0.22);
      color: #fde68a;
      font-family: "ComicDL Sans", "Google Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.01em;
    }
    .cbt-status-chip.ready {
      background: rgba(167, 243, 208, 0.11);
      border-color: rgba(167, 243, 208, 0.24);
      color: #a7f3d0;
    }
    .cbt-status-chip.offline {
      background: rgba(254, 202, 202, 0.11);
      border-color: rgba(254, 202, 202, 0.24);
      color: #fca5a5;
    }

    .cbt-drawer-body {
      padding: 12px 13px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
      scrollbar-width: thin;
      scrollbar-color: rgba(255, 255, 255, 0.12) transparent;
    }

    .cbt-card {
      background: #1b1c20;
      border: 1px solid rgba(255, 255, 255, 0.065);
      border-radius: 22px;
      padding: 12px 13px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .cbt-power-card {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 13px;
      border-radius: 22px;
      background: #1b1c20;
      border: 1px solid rgba(255, 255, 255, 0.065);
      font-size: 12.5px;
      font-weight: 500;
      color: #eceef2;
    }
    .cbt-switch {
      position: relative;
      width: 40px;
      height: 22px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: #24262b;
      cursor: pointer;
      transition: background 0.16s ease, border-color 0.16s ease;
      padding: 0;
    }
    .cbt-switch.on {
      background: #dce7ff;
      border-color: #dce7ff;
    }
    .cbt-switch::after {
      content: "";
      position: absolute;
      top: 2px;
      left: 2px;
      width: 16px;
      height: 16px;
      border-radius: 999px;
      background: #8e94a0;
      transition: transform 0.16s cubic-bezier(0.2, 0.8, 0.2, 1), background 0.16s ease;
    }
    .cbt-switch.on::after {
      transform: translateX(18px);
      background: #0f141e;
    }

    .cbt-section-label {
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #7f8591;
    }

    .cbt-grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .cbt-field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .cbt-field label {
      font-size: 11px;
      color: #b7bcc6;
      font-weight: 500;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      width: fit-content;
    }
    .cbt-info-mark {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 13px;
      height: 13px;
      border-radius: 999px;
      background: #24262b;
      color: #7f8591;
      font-size: 9px;
      font-weight: 600;
    }
    .cbt-select-wrap {
      position: relative;
    }
    .cbt-select-wrap::after {
      content: "";
      position: absolute;
      right: 10px;
      top: 50%;
      width: 5.5px;
      height: 5.5px;
      border-right: 1.5px solid #b7bcc6;
      border-bottom: 1.5px solid #b7bcc6;
      transform: translateY(-65%) rotate(45deg);
      pointer-events: none;
    }
    .cbt-select, .cbt-input {
      width: 100%;
      padding: 8px 11px;
      border-radius: 14px;
      border: 1px solid rgba(255, 255, 255, 0.065);
      background: #24262b;
      color: #eceef2;
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 500;
      outline: none;
    }
    .cbt-select {
      appearance: none;
      padding-right: 26px;
      cursor: pointer;
    }
    .cbt-select:focus, .cbt-input:focus {
      border-color: #dce7ff;
    }

    .cbt-pills-wrap {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 7px;
    }
    .cbt-toggle-pill {
      padding: 8px 12px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.065);
      background: #24262b;
      color: #b7bcc6;
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: all 0.14s ease;
    }
    .cbt-toggle-pill:hover {
      background: #2d3036;
      color: #ffffff;
    }
    .cbt-toggle-pill.active {
      border-color: rgba(220, 231, 255, 0.36);
      background: rgba(220, 231, 255, 0.13);
      color: #dce7ff;
    }

    .cbt-accordion-btn {
      width: 100%;
      padding: 2px 0;
      background: transparent;
      border: none;
      color: #eceef2;
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      display: flex;
      align-items: center;
      justify-content: space-between;
      cursor: pointer;
    }
    .cbt-accordion-body {
      display: none;
      flex-direction: column;
      gap: 9px;
      padding-top: 6px;
    }
    .cbt-accordion-body.open { display: flex; }

    .cbt-slider-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11.5px;
      color: #b7bcc6;
    }
    .cbt-slider-row strong {
      font-family: "ComicDL Mono", ui-monospace, monospace;
      color: #dce7ff;
    }
    .cbt-range {
      width: 100%;
      accent-color: #dce7ff;
      cursor: pointer;
    }

    .cbt-action-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .cbt-btn {
      padding: 8.5px 11px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.065);
      background: #24262b;
      color: #eceef2;
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      text-align: center;
      transition: background 0.14s ease;
    }
    .cbt-btn:hover { background: #2d3036; }
    .cbt-btn.teal {
      background: #dce7ff;
      border-color: #dce7ff;
      color: #0f141e;
      font-weight: 600;
    }
    .cbt-btn.teal:hover { background: #ebf1ff; }

    .cbt-bubble-item {
      padding: 10px 12px;
      border-radius: 16px;
      background: #24262b;
      border: 1px solid rgba(255, 255, 255, 0.065);
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 11.5px;
    }
    .cbt-bubble-meta {
      display: flex;
      justify-content: space-between;
      font-family: "ComicDL Mono", ui-monospace, monospace;
      color: #7f8591;
      font-size: 10px;
    }
    .cbt-bubble-ocr { color: #b7bcc6; }
    .cbt-bubble-tr { color: #eceef2; font-weight: 500; }

    .cbt-drawer-footer {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
      padding: 8px 10px;
      background: #121316;
      border-top: 1px solid rgba(255, 255, 255, 0.065);
    }
    .cbt-tab-btn {
      padding: 7.5px 6px;
      border-radius: 999px;
      border: none;
      background: transparent;
      color: #7f8591;
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
    }
    .cbt-tab-btn:hover { color: #eceef2; background: rgba(255, 255, 255, 0.05); }
    .cbt-tab-btn.active {
      background: #dce7ff;
      color: #0f141e;
      font-weight: 600;
    }

    button, select, input {
      touch-action: manipulation;
    }

    /* Optional Debug Timing & Confidence HUD */
    .cbt-metrics-hud {
      display: none;
      width: min(332px, calc(100vw - 16px));
      padding: 9px 11px;
      border-radius: 16px;
      background: rgba(20, 21, 26, 0.86);
      border: 1px solid rgba(255, 255, 255, 0.14);
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(24px) saturate(160%);
      -webkit-backdrop-filter: blur(24px) saturate(160%);
      pointer-events: auto;
      flex-direction: column;
      gap: 7px;
    }
    .cbt-metrics-hud.show {
      display: flex;
    }
    .cbt-hud-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 10.5px;
      color: #b7bcc6;
    }
    .cbt-hud-title {
      font-weight: 600;
      color: #eceef2;
      letter-spacing: 0.02em;
    }
    .cbt-hud-badge {
      padding: 2px 6px;
      border-radius: 999px;
      background: rgba(251, 191, 36, 0.16);
      color: #fde68a;
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 9.5px;
      font-weight: 600;
    }
    .cbt-hud-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 5px;
    }
    .cbt-hud-cell {
      padding: 4px 6px;
      border-radius: 9px;
      background: rgba(255, 255, 255, 0.045);
      border: 1px solid rgba(255, 255, 255, 0.06);
      display: flex;
      flex-direction: column;
      gap: 1px;
    }
    .cbt-hud-cell.slow {
      border-color: rgba(251, 191, 36, 0.42);
      background: rgba(251, 191, 36, 0.10);
    }
    .cbt-hud-cell.total {
      border-color: rgba(167, 243, 208, 0.35);
      background: rgba(167, 243, 208, 0.09);
    }
    .cbt-hud-k {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #8e94a0;
      display: flex;
      justify-content: space-between;
      gap: 4px;
    }
    .cbt-hud-v {
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 11px;
      font-weight: 600;
      color: #eceef2;
    }
    .cbt-hud-bar {
      display: flex;
      height: 4px;
      width: 100%;
      border-radius: 999px;
      overflow: hidden;
      background: rgba(255, 255, 255, 0.08);
    }
    .cbt-hud-conf {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 5px;
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 10px;
      color: #b7bcc6;
    }
    .cbt-hud-conf strong {
      color: #a7f3d0;
      font-weight: 600;
    }

    /* Compact inline speed & confidence chip inside the floating pill */
    .cbt-bar-metrics {
      display: none;
      align-items: center;
      gap: 5px;
      height: 28px;
      padding: 0 9px;
      border-radius: 999px;
      background: rgba(167, 243, 208, 0.11);
      border: 1px solid rgba(167, 243, 208, 0.24);
      font-family: "ComicDL Mono", ui-monospace, monospace;
      font-size: 10.5px;
      font-weight: 500;
      color: #dce7ff;
      white-space: nowrap;
      cursor: pointer;
    }
    .cbt-bar-metrics.show {
      display: inline-flex;
    }
    .cbt-bar-metrics:hover {
      background: rgba(167, 243, 208, 0.18);
      border-color: rgba(167, 243, 208, 0.40);
    }
    .cbt-bar-metrics.expanded {
      background: rgba(251, 191, 36, 0.16);
      border-color: rgba(251, 191, 36, 0.48);
    }
    .cbt-bar-metrics .bm-time {
      color: #fde68a;
      font-weight: 600;
    }
    .cbt-bar-metrics .bm-det {
      color: #a7f3d0;
    }
    .cbt-bar-metrics .bm-ocr {
      color: #7dd3fc;
    }
    .cbt-bar-metrics .bm-sep {
      color: rgba(255, 255, 255, 0.25);
    }

    /* Debug Checklist in Drawer Settings */
    .cbt-check-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    .cbt-check-row {
      display: flex;
      align-items: flex-start;
      gap: 9px;
      padding: 7px 9px;
      border-radius: 12px;
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid rgba(255, 255, 255, 0.07);
      cursor: pointer;
    }
    .cbt-check-row:hover {
      background: rgba(255, 255, 255, 0.07);
      border-color: rgba(255, 255, 255, 0.14);
    }
    .cbt-check-row input[type="checkbox"] {
      margin-top: 2px;
      width: 14px;
      height: 14px;
      accent-color: #dce7ff;
      cursor: pointer;
      flex-shrink: 0;
    }
    .cbt-check-copy {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .cbt-check-copy span {
      font-size: 11.5px;
      font-weight: 500;
      color: #eceef2;
    }
    .cbt-check-copy small {
      font-size: 10px;
      color: #8e94a0;
      line-height: 1.3;
    }

    @media (max-width: 480px) {
      .cbt-bar-row { gap: 6px; }
      .cbt-brand-btn { width: 34px; height: 34px; padding: 5px; }
      .cbt-pill { padding: 3px 5px; gap: 2px; }
      .cbt-icon-btn { height: 28px; min-width: 28px; padding: 0 6px; }
      .cbt-badge-btn { height: 28px; padding: 2px 8px; }
      .cbt-drawer { border-radius: 22px; }
      .cbt-drawer-header { padding: 10px 13px; }
      .cbt-drawer-body { padding: 10px 11px; gap: 8px; }
      .cbt-card, .cbt-power-card { border-radius: 18px; padding: 9px 11px; }
      .cbt-toggle-pill { padding: 7px 9px; font-size: 11px; }
    }
  `;

  const SVG = {
    translate: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/><path d="m22 22-5-10-5 10"/><path d="M14 18h6"/></svg>`,
    auto: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/><path d="M10 14.5 12 9.5l2 5"/><path d="M10.6 13h2.8"/></svg>`,
    download: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/></svg>`,
    image: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>`,
    spinner: `<svg class="cbt-spin" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg>`,
    power: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v10"/><path d="M18.4 6.6a9 9 0 1 1-12.77.04"/></svg>`,
    shield: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`,
    box: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M9 21V9"/></svg>`,
    metrics: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>`,
  };

  const styleEl = document.createElement("style");
  styleEl.textContent = SHADOW_STYLES;
  shadow.appendChild(styleEl);

  const rootEl = document.createElement("div");
  rootEl.className = "cbt-root";
  rootEl.innerHTML = `
    <div class="cbt-bar-row" id="cbt-bar-row">
      <button class="cbt-brand-btn cbt-has-tip" data-tip="Click to collapse • Drag bar anywhere to move (double-click to reset)" title="Click to collapse or drag bar anywhere">
        <img src="${chrome.runtime.getURL("icons/logo.png")}" alt="Comic DL" draggable="false" />
      </button>
      <div class="cbt-pill" id="cbt-pill">
        <button class="cbt-icon-btn primary cbt-has-tip" id="btn-translate" data-tip="Translate active comic panel">${SVG.translate}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-auto" data-tip="Auto-translate panels while scrolling">${SVG.auto}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-download" data-tip="Download translated image">${SVG.download}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-view" data-tip="Cycle view: Translated / Original / Debug / Inpainted">${SVG.image}</button>
        <div class="cbt-divider"></div>
        <button class="cbt-bar-metrics cbt-has-tip" id="cbt-bar-metrics" data-tip="Click to open/close detailed stage timings"></button>
        <button class="cbt-badge-btn cbt-has-tip" id="btn-settings" data-tip="Open settings &amp; bubble inspector">
          <span class="cbt-badge-top" id="badge-top">--</span>
          <span class="cbt-badge-sub" id="badge-sub">CFG</span>
        </button>
      </div>
    </div>
    <div class="cbt-metrics-hud" id="cbt-metrics-hud"></div>
    <div class="cbt-toast" id="cbt-toast"></div>
    <div class="cbt-tooltip" id="cbt-tooltip"></div>
    <div class="cbt-drawer" id="cbt-drawer">
      <div class="cbt-drawer-header">
        <div class="cbt-drawer-title-wrap">
          <img class="cbt-drawer-logo" src="${chrome.runtime.getURL("icons/logo.png")}" alt="" />
          <div>
            <div class="cbt-drawer-title">Comic DL</div>
            <div class="cbt-drawer-sub">Manga Translator</div>
          </div>
        </div>
        <div class="cbt-status-chip" id="drawer-health-chip">
          <span id="drawer-health-text">CHECKING</span>
        </div>
      </div>
      <div class="cbt-drawer-body" id="drawer-body"></div>
      <div class="cbt-drawer-footer">
        <button class="cbt-tab-btn active" data-tab="translate">Translate</button>
        <button class="cbt-tab-btn" data-tab="bubbles">Bubbles</button>
        <button class="cbt-tab-btn" data-tab="settings">Settings</button>
      </div>
    </div>
  `;
  shadow.appendChild(rootEl);

  function mountShadowHost() {
    if (!isContextValid()) return;
    if (!shadowHost.isConnected && document.documentElement) {
      document.documentElement.appendChild(shadowHost);
    }
  }

  const barRowEl = shadow.getElementById("cbt-bar-row");
  const brandBtn = shadow.querySelector(".cbt-brand-btn");
  const pillEl = shadow.getElementById("cbt-pill");
  const btnTranslate = shadow.getElementById("btn-translate");
  const btnAuto = shadow.getElementById("btn-auto");
  const btnDownload = shadow.getElementById("btn-download");
  const btnView = shadow.getElementById("btn-view");
  const btnSettings = shadow.getElementById("btn-settings");
  const badgeTop = shadow.getElementById("badge-top");
  const badgeSub = shadow.getElementById("badge-sub");
  const barMetricsEl = shadow.getElementById("cbt-bar-metrics");
  const metricsHudEl = shadow.getElementById("cbt-metrics-hud");
  const toastEl = shadow.getElementById("cbt-toast");
  const tooltipEl = shadow.getElementById("cbt-tooltip");
  const drawerEl = shadow.getElementById("cbt-drawer");
  const drawerBody = shadow.getElementById("drawer-body");
  const drawerHealthChip = shadow.getElementById("drawer-health-chip");
  const drawerHealthText = shadow.getElementById("drawer-health-text");
  const tabBtns = Array.from(shadow.querySelectorAll(".cbt-tab-btn"));

  let tipTimer = null;
  function hideShadowTip() {
    if (tipTimer) clearTimeout(tipTimer);
    tooltipEl.classList.remove("visible");
  }

  function bindShadowTooltips(container) {
    if (window.matchMedia && !window.matchMedia("(hover: hover)").matches) return;
    container.querySelectorAll(".cbt-has-tip").forEach((el) => {
      if (el.dataset.cbtTipBound === "1") return;
      el.dataset.cbtTipBound = "1";
      el.addEventListener("mouseenter", () => {
        const tipText = el.dataset.tip || (el.dataset.tipKey ? OPTION_TOOLTIPS[el.dataset.tipKey] : "");
        if (!tipText) return;
        if (tipTimer) clearTimeout(tipTimer);
        tipTimer = setTimeout(() => {
          tooltipEl.textContent = tipText;
          tooltipEl.classList.add("visible");
          const rect = el.getBoundingClientRect();
          const tipRect = tooltipEl.getBoundingClientRect();
          let left = rect.left + rect.width / 2 - tipRect.width / 2;
          left = Math.max(8, Math.min(window.innerWidth - tipRect.width - 8, left));
          let top = rect.top < 56 ? rect.bottom + 6 : rect.top - tipRect.height - 6;
          top = Math.max(8, Math.min(window.innerHeight - tipRect.height - 8, top));
          tooltipEl.style.left = `${Math.round(left)}px`;
          tooltipEl.style.top = `${Math.round(top)}px`;
        }, 160);
      });
      el.addEventListener("mouseleave", hideShadowTip);
      el.addEventListener("mousedown", hideShadowTip);
    });
  }
  bindShadowTooltips(rootEl);

  let toastTimer = null;
  function showToast(msg, isError = false) {
    toastEl.textContent = msg;
    toastEl.className = `cbt-toast show${isError ? " error" : ""}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("show");
    }, 3200);
  }

  let autoHeartbeatId = null;
  let contextDeadNotified = false;

  function isContextValid() {
    try {
      return Boolean(chrome?.runtime?.id);
    } catch {
      return false;
    }
  }

  function handleContextInvalidated() {
    autoQueue.length = 0;
    if (autoHeartbeatId) {
      clearInterval(autoHeartbeatId);
      autoHeartbeatId = null;
    }
    try {
      mutationObserver?.disconnect();
      intersectionObserver?.disconnect();
    } catch {}
    // If a newly reloaded instance already took over, quietly retire this orphaned bar
    const currentHost = document.getElementById("cbt-floating-host");
    if (currentHost && currentHost !== shadowHost) {
      shadowHost.remove();
      return;
    }
    if (!contextDeadNotified) {
      contextDeadNotified = true;
      showToast("Extension reloaded — press F5 to refresh this page.", true);
    }
  }

  function sendBg(type, payload) {
    return new Promise((resolve, reject) => {
      if (!isContextValid()) {
        handleContextInvalidated();
        reject(new Error("Extension reloaded — press F5 to refresh this page."));
        return;
      }
      try {
        chrome.runtime.sendMessage({ type, payload, apiBaseUrl: settings.apiBaseUrl }, (res) => {
          if (chrome.runtime.lastError) {
            const msg = chrome.runtime.lastError.message || "Extension communication error.";
            if (/context invalidated/i.test(msg)) {
              handleContextInvalidated();
              reject(new Error("Extension reloaded — press F5 to refresh this page."));
              return;
            }
            reject(new Error(msg));
            return;
          }
          if (!res || !res.ok) {
            reject(new Error(res?.error || "Extension communication error."));
            return;
          }
          resolve(res.data);
        });
      } catch (err) {
        if (/context invalidated/i.test(String(err))) {
          handleContextInvalidated();
          reject(new Error("Extension reloaded — press F5 to refresh this page."));
          return;
        }
        reject(err);
      }
    });
  }

  async function saveSettings(patch) {
    settings = mergeSettings(Object.assign({}, settings, patch));
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    try {
      await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: settings });
    } catch (err) {
      if (/context invalidated/i.test(String(err))) {
        handleContextInvalidated();
        return;
      }
      throw err;
    }
    renderToolbarState();
    if (settingsPopoverOpen) renderDrawerBody();
  }

  async function refreshHealth(reload = false) {
    try {
      const data = await sendBg(reload ? "CBT_RELOAD_MODELS" : "CBT_GET_HEALTH", {});
      healthData = data;
      drawerHealthChip.className = `cbt-status-chip ${data.ready_for_inference ? "ready" : ""}`;
      drawerHealthText.textContent = data.ready_for_inference
        ? `${data.device.toUpperCase()} Ready`
        : "No Weights";
      if (settingsPopoverOpen) renderDrawerBody();
    } catch {
      healthData = null;
      drawerHealthChip.className = "cbt-status-chip offline";
      drawerHealthText.textContent = "Offline";
      if (settingsPopoverOpen) renderDrawerBody();
    }
  }

  function isCandidatePanel(el) {
    if (!el || el.closest?.("#cbt-floating-host")) return false;
    if (el.tagName === "IMG") {
      const src = el.currentSrc || el.src || "";
      if (!src || src.startsWith("data:image/svg+xml")) return false;
      // Wait for real decoded dimensions so lazy-load placeholders (0px or 1x1 gif) aren't prematurely registered
      if (!el.complete || !el.naturalWidth || !el.naturalHeight) return false;
      const rect = el.getBoundingClientRect();
      return (
        rect.width >= settings.minImageSize &&
        rect.height >= settings.minImageSize &&
        el.naturalWidth >= settings.minImageSize &&
        el.naturalHeight >= settings.minImageSize
      );
    }
    if (el.tagName === "CANVAS") {
      const rect = el.getBoundingClientRect();
      return (
        rect.width >= settings.minImageSize &&
        rect.height >= settings.minImageSize &&
        el.width >= settings.minImageSize &&
        el.height >= settings.minImageSize
      );
    }
    return false;
  }

  function watchImageLoad(el) {
    if (!el || el.tagName !== "IMG" || el.dataset.cbtWatched === "1") return;
    el.dataset.cbtWatched = "1";
    el.addEventListener(
      "load",
      () => {
        if (el.getAttribute("data-cbt-managed") === "true") return;
        registerPanel(el);
        schedulePositionUpdate();
        if (settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
          scheduleAutoScan(120);
        }
      },
      { passive: true }
    );
  }

  function registerPanel(el) {
    if (el && el.tagName === "IMG") watchImageLoad(el);
    if (!isCandidatePanel(el)) return;

    if (PANEL_LIST.has(el)) {
      // Refresh state if an unmanaged lazy-loaded image swapped from a placeholder to its real URL
      if (el.tagName === "IMG" && el.getAttribute("data-cbt-managed") !== "true") {
        const st = PANEL_STATE.get(el);
        const current = el.currentSrc || el.src || "";
        if (
          st &&
          st.status !== "translating" &&
          current &&
          !current.startsWith("data:image/") &&
          current !== st.originalSrc
        ) {
          st.originalSrc = current;
          st.originalSrcAttr = el.getAttribute("src");
          st.originalSrcset = el.getAttribute("srcset");
          st.originalBlobDataUrl = null;
          st.status = "idle";
          st.translatedB64 = null;
          st.debugB64 = null;
          st.inpaintedB64 = null;
          st.bubbles = [];
          st.telemetry = null;
          st.historyId = null;
          st.error = null;
          st.runId = (st.runId || 0) + 1;
          STITCHED_SEAMS.delete(el);
        }
      }
      return;
    }

    PANEL_LIST.add(el);
    if (!PANEL_STATE.has(el)) {
      PANEL_STATE.set(el, {
        status: "idle", // "idle" | "translating" | "done" | "error"
        viewMode: settings.viewMode || "translated",
        originalSrc: el.tagName === "IMG" ? el.currentSrc || el.src : null,
        originalSrcAttr: el.tagName === "IMG" ? el.getAttribute("src") : null,
        originalSrcset: el.tagName === "IMG" ? el.getAttribute("srcset") : null,
        originalCanvasDataUrl: null,
        originalBlobDataUrl: null,
        translatedB64: null,
        debugB64: null,
        inpaintedB64: null,
        bubbles: [],
        telemetry: null,
        historyId: null,
        error: null,
        runId: 0,
        lastDetectOnly: false,
      });
    }
    intersectionObserver.observe(el);
  }

  function scanPanels() {
    const nodes = document.querySelectorAll("img, canvas");
    nodes.forEach((el) => registerPanel(el));
    pickActivePanel();
  }

  function getPanelScoreInViewport(el) {
    const r = el.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const ix = Math.max(0, Math.min(r.right, vw) - Math.max(r.left, 0));
    const iy = Math.max(0, Math.min(r.bottom, vh) - Math.max(r.top, 0));
    const visibleArea = ix * iy;
    if (visibleArea <= 0) return -1;
    // Prefer topmost visible panel
    return visibleArea - Math.max(0, r.top) * 50;
  }

  function updateFlipDirection(left, top) {
    const barRect = barRowEl?.getBoundingClientRect();
    const barH = barRect?.height || 42;
    rootEl.classList.toggle("flip-up", top + barH > window.innerHeight * 0.56);
    rootEl.classList.toggle("flip-left", left + 356 > window.innerWidth - 8);
  }

  function clampPinnedPos(pos) {
    // Measure ONLY the compact bar row so the user can drag it anywhere — including bottom/right edges!
    const rect = barRowEl?.getBoundingClientRect() || rootEl.getBoundingClientRect();
    const w = Math.max(44, Math.min(rect.width || 280, window.innerWidth - 16));
    const h = Math.max(38, Math.min(rect.height || 44, window.innerHeight - 16));
    return {
      left: Math.round(Math.max(6, Math.min(window.innerWidth - w - 6, pos.left))),
      top: Math.round(Math.max(6, Math.min(window.innerHeight - h - 6, pos.top))),
    };
  }

  function applyPinnedPosition() {
    if (!pinnedPos) return false;
    mountShadowHost();
    rootEl.classList.add("visible");
    const clamped = clampPinnedPos(pinnedPos);
    pinnedPos = clamped;
    rootEl.style.left = `${clamped.left}px`;
    rootEl.style.top = `${clamped.top}px`;
    updateFlipDirection(clamped.left, clamped.top);
    renderToolbarState();
    return true;
  }

  function dockToolbarFallback() {
    if (pinnedPos) {
      applyPinnedPosition();
      return;
    }
    mountShadowHost();
    rootEl.style.left = "12px";
    rootEl.style.top = "12px";
    updateFlipDirection(12, 12);
    rootEl.classList.add("visible");
    renderToolbarState();
  }

  function pickActivePanel() {
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    mountShadowHost();
    if (!isHostEnabled(settings, HOST_NAME) || !settings.showFloatingToolbar) {
      rootEl.classList.remove("visible");
      return;
    }

    if (settingsPopoverOpen) {
      if (activePanel && activePanel.isConnected && getPanelScoreInViewport(activePanel) > 0) {
        positionToolbarOver(activePanel);
      } else {
        dockToolbarFallback();
      }
      return;
    }

    // Only keep hoveredPanel while it is actually visible in the viewport;
    // otherwise clear it so scrolling past a previously hovered panel never hides the bar.
    if (hoveredPanel) {
      if (hoveredPanel.isConnected && getPanelScoreInViewport(hoveredPanel) > 0) {
        activePanel = hoveredPanel;
        positionToolbarOver(activePanel);
        return;
      }
      hoveredPanel = null;
    }

    let best = null;
    let bestScore = -1;
    for (const el of Array.from(PANEL_LIST)) {
      if (!el.isConnected) {
        PANEL_LIST.delete(el);
        continue;
      }
      const r = el.getBoundingClientRect();
      if (r.width < 120 || r.height < 120) continue;
      const score = getPanelScoreInViewport(el);
      if (score > bestScore) {
        bestScore = score;
        best = el;
      }
    }

    if (best) {
      activePanel = best;
      positionToolbarOver(activePanel);
    } else if (PANEL_LIST.size > 0 || autoQueueRunning) {
      // Keep the floating bar docked visibly during brief gaps/scroll transitions on comic pages
      if (!activePanel || !activePanel.isConnected) {
        activePanel = Array.from(PANEL_LIST).find((el) => el.isConnected) || null;
      }
      dockToolbarFallback();
    } else {
      activePanel = null;
      rootEl.classList.remove("visible");
    }
  }

  function positionToolbarOver(el) {
    if (pinnedPos) {
      applyPinnedPosition();
      return;
    }
    mountShadowHost();
    const r = el.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) {
      if (PANEL_LIST.size > 0 || settingsPopoverOpen || autoQueueRunning) {
        dockToolbarFallback();
      } else {
        rootEl.classList.remove("visible");
      }
      return;
    }
    const st = PANEL_STATE.get(el);
    const hasHud = Boolean(
      settings.showDebugMetrics &&
        metricsHudExpanded &&
        !toolbarCollapsed &&
        !settingsPopoverOpen &&
        (st?.telemetry || lastMetricsSnapshot?.telemetry)
    );
    const neededW = settingsPopoverOpen
      ? Math.min(352, window.innerWidth - 16)
      : settings.showDebugMetrics
        ? Math.min(390, window.innerWidth - 16)
        : 250;
    const neededH = settingsPopoverOpen ? 360 : hasHud ? 215 : 56;
    const left = Math.max(8, Math.min(window.innerWidth - neededW - 8, r.left + 10));
    const preferredTop = Math.max(8, r.top + 10);
    const top = Math.max(8, Math.min(window.innerHeight - neededH, r.bottom - 48, preferredTop));
    rootEl.style.left = `${Math.round(left)}px`;
    rootEl.style.top = `${Math.round(top)}px`;
    updateFlipDirection(left, top);
    rootEl.classList.add("visible");
    renderToolbarState();
  }

  function schedulePositionUpdate() {
    if (positionRaf) return;
    positionRaf = requestAnimationFrame(() => {
      positionRaf = null;
      pickActivePanel();
    });
  }

  function togglePictureSources(imgEl, hideSources) {
    const parent = imgEl?.parentElement;
    if (!parent || parent.tagName !== "PICTURE") return;
    parent.querySelectorAll(":scope > source").forEach((srcEl) => {
      if (hideSources) {
        if (srcEl.hasAttribute("srcset") && srcEl.dataset.cbtOrigSrcset === undefined) {
          srcEl.dataset.cbtOrigSrcset = srcEl.getAttribute("srcset") || "";
        }
        srcEl.removeAttribute("srcset");
      } else if (srcEl.dataset.cbtOrigSrcset !== undefined) {
        srcEl.setAttribute("srcset", srcEl.dataset.cbtOrigSrcset);
        delete srcEl.dataset.cbtOrigSrcset;
      }
    });
  }

  function applyPanelDisplay(el, mode) {
    const st = PANEL_STATE.get(el);
    if (!st) return;
    st.viewMode = mode;

    let targetSrc = null;
    if (mode === "translated" && st.translatedB64) targetSrc = st.translatedB64;
    else if (mode === "debug" && st.debugB64) targetSrc = st.debugB64;
    else if (mode === "inpainted" && st.inpaintedB64) targetSrc = st.inpaintedB64;
    else if (mode === "original") targetSrc = st.originalSrc || st.originalCanvasDataUrl;

    if (!targetSrc) return;

    if (el.tagName === "IMG") {
      const isOriginal = mode === "original";
      el.setAttribute("data-cbt-managed", isOriginal ? "false" : "true");
      togglePictureSources(el, !isOriginal);
      if (isOriginal) {
        if (st.originalSrcset !== null) {
          el.setAttribute("srcset", st.originalSrcset);
        }
      } else if (el.hasAttribute("srcset")) {
        el.removeAttribute("srcset");
      }
      el.src = targetSrc;
    } else if (el.tagName === "CANVAS") {
      const ctx = el.getContext("2d");
      if (!ctx) return;
      const img = new Image();
      img.onload = () => {
        ctx.clearRect(0, 0, el.width, el.height);
        ctx.drawImage(img, 0, 0, el.width, el.height);
      };
      img.src = targetSrc;
    }
  }

  async function extractPanelPayload(el, st) {
    if (el.tagName === "CANVAS") {
      if (!st.originalCanvasDataUrl) {
        st.originalCanvasDataUrl = el.toDataURL("image/png");
      }
      return { imageDataUrl: st.originalCanvasDataUrl };
    }
    const src = st.originalSrc || el.currentSrc || el.src;
    if (src.startsWith("data:")) {
      return { imageDataUrl: src };
    }
    if (src.startsWith("blob:")) {
      // Cache original blob bitmap once before translated PNG replaces el.src (needed for seam stitching)
      if (!st.originalBlobDataUrl) {
        const c = document.createElement("canvas");
        c.width = el.naturalWidth || el.width;
        c.height = el.naturalHeight || el.height;
        c.getContext("2d").drawImage(el, 0, 0);
        st.originalBlobDataUrl = c.toDataURL("image/png");
      }
      return { imageDataUrl: st.originalBlobDataUrl };
    }
    return { imageUrl: src };
  }

  function loadDataUriImage(dataUri) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to decode image data URI for seam patch."));
      img.src = dataUri;
    });
  }

  async function applySeamPatchesToDataUri(baseDataUri, patches, fieldName, expectedW, expectedH) {
    if (!baseDataUri || !Array.isArray(patches) || !patches.length) return baseDataUri;
    const valid = patches.filter((p) => p && p[fieldName] && Array.isArray(p.bbox) && p.bbox.length === 4);
    if (!valid.length) return baseDataUri;

    const baseImg = await loadDataUriImage(baseDataUri);
    const canvas = document.createElement("canvas");
    canvas.width = baseImg.naturalWidth || baseImg.width;
    canvas.height = baseImg.naturalHeight || baseImg.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return baseDataUri;

    ctx.drawImage(baseImg, 0, 0, canvas.width, canvas.height);
    const sx = expectedW > 0 ? canvas.width / expectedW : 1;
    const sy = expectedH > 0 ? canvas.height / expectedH : 1;

    for (const patch of valid) {
      const patchImg = await loadDataUriImage(patch[fieldName]);
      const [x1, y1, x2, y2] = patch.bbox;
      const dx = Math.round(x1 * sx);
      const dy = Math.round(y1 * sy);
      const dw = Math.max(1, Math.round((x2 - x1) * sx));
      const dh = Math.max(1, Math.round((y2 - y1) * sy));
      ctx.drawImage(patchImg, dx, dy, dw, dh);
    }
    return canvas.toDataURL("image/png");
  }

  function findAdjacentSeamNeighbors(el) {
    if (!el || !el.isConnected) return { prevEl: null, nextEl: null };
    const r = el.getBoundingClientRect();
    if (r.width < 120 || r.height < 120) return { prevEl: null, nextEl: null };

    let prevEl = null;
    let bestPrevDist = Infinity;
    let nextEl = null;
    let bestNextDist = Infinity;

    for (const other of Array.from(PANEL_LIST)) {
      if (other === el || !other.isConnected) continue;
      const or = other.getBoundingClientRect();
      if (or.width < 120 || or.height < 120) continue;

      // Require strong horizontal alignment (typical seamless long-strip webtoon column)
      const hOverlap = Math.min(r.right, or.right) - Math.max(r.left, or.left);
      const minW = Math.max(1, Math.min(r.width, or.width));
      const aligned =
        hOverlap / minW >= 0.9 &&
        Math.abs(r.left - or.left) <= 20 &&
        Math.abs(r.right - or.right) <= 20;
      if (!aligned) continue;

      // Adjacent immediately above `el`
      const gapAbove = r.top - or.bottom;
      if (gapAbove >= -4 && gapAbove <= 10 && Math.abs(gapAbove) < bestPrevDist) {
        bestPrevDist = Math.abs(gapAbove);
        prevEl = other;
      }

      // Adjacent immediately below `el`
      const gapBelow = or.top - r.bottom;
      if (gapBelow >= -4 && gapBelow <= 10 && Math.abs(gapBelow) < bestNextDist) {
        bestNextDist = Math.abs(gapBelow);
        nextEl = other;
      }
    }

    return { prevEl, nextEl };
  }

  function updatePanelBubblesAfterSeam(st, replacedIds, addedBubbles, includeAdded, detectedLang) {
    const dropSet = new Set((replacedIds || []).map((id) => Number(id)));
    const kept = (st.bubbles || []).filter((b) => !dropSet.has(Number(b.id)));
    const nextBubbles = includeAdded
      ? kept.concat((addedBubbles || []).map((b) => ({ ...b, seam_repaired: true })))
      : kept;
    nextBubbles.sort((a, b) => {
      const ay = Array.isArray(a.bbox) ? Number(a.bbox[1] || 0) : 0;
      const by = Array.isArray(b.bbox) ? Number(b.bbox[1] || 0) : 0;
      if (Math.abs(ay - by) > 12) return ay - by;
      const ax = Array.isArray(a.bbox) ? Number(a.bbox[0] || 0) : 0;
      const bx = Array.isArray(b.bbox) ? Number(b.bbox[0] || 0) : 0;
      return ax - bx;
    });
    st.bubbles = nextBubbles.map((b, idx) => ({ ...b, id: idx + 1 }));
    if (st.telemetry) {
      const translatedCount = st.bubbles.filter((b) => !b.skipped).length;
      st.telemetry = {
        ...st.telemetry,
        bubbles_detected: st.bubbles.length,
        bubbles_translated: translatedCount,
        bubbles_skipped: st.bubbles.length - translatedCount,
        ...(detectedLang && kept.length === 0 ? { detected_source_lang: detectedLang } : {}),
      };
    }
  }

  async function syncPanelHistory(st, extra = {}) {
    if (!st || !st.historyId) return;
    try {
      await sendBg("CBT_UPDATE_HISTORY_ENTRY", {
        historyId: st.historyId,
        detectedSourceLang: st.telemetry?.detected_source_lang || null,
        telemetry: st.telemetry || null,
        bubbles: (st.bubbles || []).map((b) => ({
          id: b.id,
          confidence: b.confidence,
          ocr_confidence: b.ocr_confidence ?? null,
          ocr_text: b.ocr_text,
          translated_text: b.translated_text,
          skipped: b.skipped,
        })),
        ...extra,
      });
    } catch {
      // Best-effort history sync; never interrupt visible panel rendering
    }
  }

  function extractReliablePanelLangHint(st, side) {
    const lang = st?.telemetry?.detected_source_lang;
    if (!lang || !["ja", "ko", "zh", "en"].includes(lang)) return null;
    const imgH = Number(st?.telemetry?.image_height || 0);
    const bubbles = st?.bubbles || [];
    // Only trust a panel's auto-detected language if it came from >= 1 non-skipped INTERIOR bubble
    // (not touching the seam edge where sliced glyphs frequently trigger wrong language fallback).
    const interior = bubbles.filter((b) => {
      if (!b || b.skipped || !Array.isArray(b.bbox) || b.bbox.length !== 4) return false;
      if (side === "top") return imgH > 0 ? b.bbox[3] < imgH - 18 : true;
      return b.bbox[1] > 18;
    });
    if (!interior.length) return null;
    const ocrConfs = interior
      .map((b) => (b.ocr_confidence !== null && b.ocr_confidence !== undefined ? Number(b.ocr_confidence) : NaN))
      .filter((n) => Number.isFinite(n));
    const avgOcr = ocrConfs.length ? ocrConfs.reduce((a, b) => a + b, 0) / ocrConfs.length : null;
    if (avgOcr !== null && avgOcr < 0.65) return null;
    return { lang, count: interior.length, avgOcr: avgOcr ?? 0.7 };
  }

  function pickReliableSeamLangHint(stTop, stBot) {
    const topHint = extractReliablePanelLangHint(stTop, "top");
    const botHint = extractReliablePanelLangHint(stBot, "bottom");
    if (topHint && botHint) {
      // If both panels have strong interior bubbles and agree, reuse the hint; if they disagree, run fresh auto-detect.
      return topHint.lang === botHint.lang ? topHint.lang : "";
    }
    if (topHint) return topHint.lang;
    if (botHint) return botHint.lang;
    return "";
  }

  async function maybeStitchSeamPair(topEl, botEl) {
    if (!settings.stitchSeams || !topEl || !botEl || !topEl.isConnected || !botEl.isConnected) return;
    const stTop = PANEL_STATE.get(topEl);
    const stBot = PANEL_STATE.get(botEl);
    if (!stTop || !stBot) return;
    if (stTop.status !== "done" || stBot.status !== "done") return;
    if (Boolean(stTop.lastDetectOnly) !== Boolean(stBot.lastDetectOnly)) return;
    if (ACTIVE_SEAM_PANELS.has(topEl) || ACTIVE_SEAM_PANELS.has(botEl)) return;

    const topRunSnap = stTop.runId || 0;
    const botRunSnap = stBot.runId || 0;
    const detectOnly = Boolean(stTop.lastDetectOnly);
    const sig = [
      topRunSnap,
      botRunSnap,
      detectOnly ? "det" : "tr",
      settings.modelId || "",
      settings.sourceLang,
      settings.targetLang,
      settings.confThreshold,
      settings.translatorEngine || "google",
    ].join("|");

    const prevStitch = STITCHED_SEAMS.get(topEl);
    if (prevStitch && prevStitch.botEl === botEl && prevStitch.signature === sig) {
      return;
    }

    ACTIVE_SEAM_PANELS.add(topEl);
    ACTIVE_SEAM_PANELS.add(botEl);
    try {
      const [topPayload, botPayload] = await Promise.all([
        extractPanelPayload(topEl, stTop),
        extractPanelPayload(botEl, stBot),
      ]);

      const hintSourceLang = pickReliableSeamLangHint(stTop, stBot);

      const res = await sendBg("CBT_TRANSLATE_SEAM", {
        topImageDataUrl: topPayload.imageDataUrl || null,
        topImageUrl: topPayload.imageUrl || null,
        bottomImageDataUrl: botPayload.imageDataUrl || null,
        bottomImageUrl: botPayload.imageUrl || null,
        pageUrl: location.href,
        detectOnly,
        hintSourceLang,
        topExistingBubbles: (stTop.bubbles || []).map((b) => ({ id: b.id, bbox: b.bbox })),
        bottomExistingBubbles: (stBot.bubbles || []).map((b) => ({ id: b.id, bbox: b.bbox })),
        settings,
      });

      // Discard stale seam response if either panel was re-translated in the meantime
      if ((stTop.runId || 0) !== topRunSnap || (stBot.runId || 0) !== botRunSnap) {
        return;
      }

      STITCHED_SEAMS.set(topEl, { botEl, signature: sig });

      if (!res || !res.seam_updated) {
        return;
      }

      const topPatches = res.top_patches || [];
      const botPatches = res.bottom_patches || [];

      if (detectOnly) {
        stTop.debugB64 = await applySeamPatchesToDataUri(
          stTop.debugB64,
          topPatches,
          "debug_b64",
          res.top_image_width,
          res.top_image_height
        );
        stBot.debugB64 = await applySeamPatchesToDataUri(
          stBot.debugB64,
          botPatches,
          "debug_b64",
          res.bottom_image_width,
          res.bottom_image_height
        );
      } else {
        const [topTr, topInp, topDbg, botTr, botInp, botDbg] = await Promise.all([
          applySeamPatchesToDataUri(
            stTop.translatedB64,
            topPatches,
            "translated_b64",
            res.top_image_width,
            res.top_image_height
          ),
          applySeamPatchesToDataUri(
            stTop.inpaintedB64,
            topPatches,
            "inpainted_b64",
            res.top_image_width,
            res.top_image_height
          ),
          applySeamPatchesToDataUri(
            stTop.debugB64,
            topPatches,
            "debug_b64",
            res.top_image_width,
            res.top_image_height
          ),
          applySeamPatchesToDataUri(
            stBot.translatedB64,
            botPatches,
            "translated_b64",
            res.bottom_image_width,
            res.bottom_image_height
          ),
          applySeamPatchesToDataUri(
            stBot.inpaintedB64,
            botPatches,
            "inpainted_b64",
            res.bottom_image_width,
            res.bottom_image_height
          ),
          applySeamPatchesToDataUri(
            stBot.debugB64,
            botPatches,
            "debug_b64",
            res.bottom_image_width,
            res.bottom_image_height
          ),
        ]);
        stTop.translatedB64 = topTr;
        stTop.inpaintedB64 = topInp;
        stTop.debugB64 = topDbg;
        stBot.translatedB64 = botTr;
        stBot.inpaintedB64 = botInp;
        stBot.debugB64 = botDbg;
      }

      const topAdded = Array.isArray(res.top_added_bubbles) ? res.top_added_bubbles : res.seam_bubbles;
      const botAdded = Array.isArray(res.bottom_added_bubbles) ? res.bottom_added_bubbles : [];
      updatePanelBubblesAfterSeam(
        stTop,
        res.replaced_top_bubble_ids,
        topAdded,
        Boolean(topAdded && topAdded.length),
        res.detected_source_lang
      );
      updatePanelBubblesAfterSeam(
        stBot,
        res.replaced_bottom_bubble_ids,
        botAdded,
        botAdded.length > 0,
        res.detected_source_lang
      );
      if (!detectOnly) {
        await Promise.all([
          syncPanelHistory(stTop, { seamStitched: true }),
          syncPanelHistory(stBot, { seamStitched: true }),
        ]);
      }

      if (stTop.viewMode !== "original") {
        applyPanelDisplay(topEl, stTop.viewMode);
      }
      if (stBot.viewMode !== "original") {
        applyPanelDisplay(botEl, stBot.viewMode);
      }

      const count = (res.seam_bubbles || []).length;
      showToast(`Seam stitched: ${count} split bubble${count > 1 ? "s" : ""} repaired`);
      renderToolbarState();
      if (settingsPopoverOpen && activeDrawerTab === "bubbles") {
        renderDrawerBody();
      }
    } catch (err) {
      console.warn("[ComicDL] Seam stitch skipped:", err);
    } finally {
      ACTIVE_SEAM_PANELS.delete(topEl);
      ACTIVE_SEAM_PANELS.delete(botEl);
    }
  }

  async function reconcileAdjacentSeams(el) {
    if (!settings.stitchSeams || !el || !el.isConnected) return;
    const { prevEl, nextEl } = findAdjacentSeamNeighbors(el);
    if (prevEl) {
      await maybeStitchSeamPair(prevEl, el);
    }
    if (nextEl) {
      await maybeStitchSeamPair(el, nextEl);
    }
  }

  async function translatePanel(el, { detectOnly = false, force = false } = {}) {
    if (!el || !el.isConnected) return;
    let st = PANEL_STATE.get(el);
    if (!st) {
      registerPanel(el);
      st = PANEL_STATE.get(el);
    }
    if (!st) return;
    if (st.status === "translating") return;
    if (!force && !detectOnly && st.status === "done" && st.translatedB64) {
      return;
    }

    st.status = "translating";
    st.error = null;
    el.setAttribute("data-cbt-translating", "true");
    renderToolbarState();

    try {
      const sourcePayload = await extractPanelPayload(el, st);
      const res = await sendBg("CBT_TRANSLATE_IMAGE", {
        ...sourcePayload,
        pageUrl: location.href,
        pageTitle: document.title,
        detectOnly,
        settings,
      });

      if (detectOnly) {
        st.debugB64 = res.debug_image_b64;
        st.bubbles = res.bubbles || [];
        const detConfs = st.bubbles.map((b) => Number(b.confidence)).filter((n) => Number.isFinite(n));
        st.telemetry = {
          detect_ms: res.detect_ms,
          total_ms: res.detect_ms,
          bubbles_detected: st.bubbles.length,
          model_used: res.model_used,
          device: res.device,
          avg_detect_conf: detConfs.length ? detConfs.reduce((a, b) => a + b, 0) / detConfs.length : null,
          min_detect_conf: detConfs.length ? Math.min(...detConfs) : null,
          detect_only: true,
        };
        st.status = "done";
        st.lastDetectOnly = true;
        st.runId = (st.runId || 0) + 1;
        lastMetricsSnapshot = { telemetry: st.telemetry, bubbles: st.bubbles };
        applyPanelDisplay(el, "debug");
        showToast(`Detect only: ${st.bubbles.length} bubble (${res.detect_ms.toFixed(0)} ms)`);
        await reconcileAdjacentSeams(el);
      } else {
        st.translatedB64 = res.translated_image_b64;
        st.inpaintedB64 = res.inpainted_image_b64;
        st.debugB64 = res.debug_image_b64;
        st.bubbles = res.bubbles || [];
        st.telemetry = res.telemetry;
        st.historyId = res._historyId || null;
        st.status = "done";
        st.lastDetectOnly = false;
        st.runId = (st.runId || 0) + 1;
        lastMetricsSnapshot = { telemetry: st.telemetry, bubbles: st.bubbles };

        const desiredView = settings.viewMode || "translated";
        applyPanelDisplay(el, desiredView);
        const detTag =
          settings.sourceLang === "auto" && res.telemetry.detected_source_lang
            ? `[${String(res.telemetry.detected_source_lang).toUpperCase()}] `
            : "";
        showToast(
          `${detTag}${res.telemetry.bubbles_translated}/${res.telemetry.bubbles_detected} bubbles done (${(
            res.telemetry.total_ms / 1000
          ).toFixed(2)}s)`
        );
        await reconcileAdjacentSeams(el);
      }
    } catch (err) {
      st.status = "error";
      st.error = err instanceof Error ? err.message : String(err);
      showToast(st.error, true);
    } finally {
      el.removeAttribute("data-cbt-translating");
      renderToolbarState();
      schedulePositionUpdate();
      if (settingsPopoverOpen && activeDrawerTab === "bubbles") {
        renderDrawerBody();
      }
      if (settings.autoTranslate && isHostEnabled(settings, HOST_NAME) && !autoQueueRunning) {
        scheduleAutoScan(250);
      }
    }
  }

  function resetErroredPanelsForAuto() {
    for (const el of PANEL_LIST) {
      const st = PANEL_STATE.get(el);
      if (st && st.status === "error") {
        st.status = "idle";
        st.error = null;
      }
    }
  }

  function enqueueAutoTranslate(el) {
    if (!settings.autoTranslate || !isHostEnabled(settings, HOST_NAME)) return;
    if (!el || !el.isConnected) return;
    const st = PANEL_STATE.get(el);
    if (!st || st.status !== "idle") return;
    if (!autoQueue.includes(el)) {
      autoQueue.push(el);
      processAutoQueue();
    }
  }

  function pickNextQueuedPanel() {
    let bestIdx = -1;
    let bestRank = Infinity;
    const vh = window.innerHeight || 900;
    for (let i = 0; i < autoQueue.length; i++) {
      const el = autoQueue[i];
      if (!el || !el.isConnected) continue;
      const st = PANEL_STATE.get(el);
      if (!st || st.status !== "idle") continue;
      const r = el.getBoundingClientRect();
      // Prioritize panels currently visible in viewport (top-to-bottom), then upcoming panels below
      const inView = r.bottom > 0 && r.top < vh;
      const rank = inView ? r.top : r.top >= vh ? 100000 + r.top : 200000 + Math.abs(r.bottom);
      if (rank < bestRank) {
        bestRank = rank;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) {
      autoQueue.length = 0;
      return null;
    }
    return autoQueue.splice(bestIdx, 1)[0];
  }

  async function processAutoQueue() {
    if (autoQueueRunning) return;
    autoQueueRunning = true;
    try {
      while (autoQueue.length > 0 && settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
        const nextEl = pickNextQueuedPanel();
        if (!nextEl) break;
        if (nextEl.isConnected) {
          await translatePanel(nextEl);
        }
      }
    } finally {
      autoQueueRunning = false;
      if (settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
        scheduleAutoScan(250);
      }
    }
  }

  function scheduleAutoScan(delayMs = 250) {
    if (!settings.autoTranslate || !isHostEnabled(settings, HOST_NAME)) return;
    if (autoScanTimer) return;
    autoScanTimer = setTimeout(() => {
      autoScanTimer = null;
      queueVisiblePanelsForAuto();
    }, delayMs);
  }

  function queueVisiblePanelsForAuto() {
    if (!settings.autoTranslate || !isHostEnabled(settings, HOST_NAME)) return;
    scanPanels();
    const vh = window.innerHeight || 900;
    const candidates = [];
    for (const el of Array.from(PANEL_LIST)) {
      if (!el.isConnected) {
        PANEL_LIST.delete(el);
        continue;
      }
      const st = PANEL_STATE.get(el);
      if (!st || st.status !== "idle") continue;
      const r = el.getBoundingClientRect();
      // Pre-translate current viewport plus upcoming ~2 screens below so scrolling is seamless
      if (r.bottom > -400 && r.top < vh + 1800) {
        candidates.push({ el, top: r.top });
      }
    }
    candidates.sort((a, b) => a.top - b.top);
    for (const item of candidates) {
      enqueueAutoTranslate(item.el);
    }
  }

  function getVisiblePanelsSorted() {
    scanPanels();
    const vh = window.innerHeight || 900;
    return Array.from(PANEL_LIST)
      .filter((el) => {
        if (!el.isConnected) return false;
        const r = el.getBoundingClientRect();
        return r.bottom > 0 && r.top < vh;
      })
      .sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top);
  }

  function fmtStageMs(ms) {
    const val = Number(ms || 0);
    return val >= 1000 ? `${(val / 1000).toFixed(2)}s` : `${Math.round(val)}ms`;
  }

  function buildMetricsMarkup(tel, bubbles, isLastFallback = false) {
    if (!tel) return "";
    const isDetectOnly = Boolean(tel.detect_only || tel.ocr_ms === undefined);
    const stages = isDetectOnly
      ? [{ label: "Detect", ms: Number(tel.detect_ms || 0), color: "#34d399" }]
      : [
          { label: "Detect", ms: Number(tel.detect_ms || 0), color: "#34d399" },
          { label: "OCR", ms: Number(tel.ocr_ms || 0), color: "#38bdf8" },
          { label: "Translate", ms: Number(tel.translate_ms || 0), color: "#a78bfa" },
          { label: "Inpaint", ms: Number(tel.inpaint_ms || 0), color: "#fbbf24" },
          { label: "Render", ms: Number(tel.render_ms || 0), color: "#f472b6" },
        ];
    const stageSum = Math.max(1, stages.reduce((acc, s) => acc + s.ms, 0));
    let slowest = stages[0];
    for (const s of stages) {
      if (s.ms > slowest.ms) slowest = s;
    }
    const slowestPct = Math.round((slowest.ms / stageSum) * 100);

    const detConfs = (bubbles || []).map((b) => Number(b.confidence)).filter((n) => Number.isFinite(n));
    const ocrConfs = (bubbles || [])
      .map((b) => (b.ocr_confidence !== null && b.ocr_confidence !== undefined ? Number(b.ocr_confidence) : NaN))
      .filter((n) => Number.isFinite(n));

    const avgDet =
      tel.avg_detect_conf !== undefined && tel.avg_detect_conf !== null
        ? Number(tel.avg_detect_conf)
        : detConfs.length
          ? detConfs.reduce((a, b) => a + b, 0) / detConfs.length
          : null;
    const minDet =
      tel.min_detect_conf !== undefined && tel.min_detect_conf !== null
        ? Number(tel.min_detect_conf)
        : detConfs.length
          ? Math.min(...detConfs)
          : null;
    const avgOcr =
      tel.avg_ocr_conf !== undefined && tel.avg_ocr_conf !== null
        ? Number(tel.avg_ocr_conf)
        : ocrConfs.length
          ? ocrConfs.reduce((a, b) => a + b, 0) / ocrConfs.length
          : null;
    const minOcr =
      tel.min_ocr_conf !== undefined && tel.min_ocr_conf !== null
        ? Number(tel.min_ocr_conf)
        : ocrConfs.length
          ? Math.min(...ocrConfs)
          : null;

    const langTag = tel.detected_source_lang ? ` • ${String(tel.detected_source_lang).toUpperCase()}` : "";
    const devTag = tel.device ? String(tel.device).toUpperCase() : "";
    const scopeTag = isLastFallback ? " • Last" : "";

    return `
      <div class="cbt-hud-head">
        <span class="cbt-hud-title">Debug Metrics${devTag ? ` (${devTag}${langTag})` : ""}${scopeTag}</span>
        ${!isDetectOnly ? `<span class="cbt-hud-badge">Slowest: ${slowest.label} ${slowestPct}%</span>` : ""}
      </div>
      <div class="cbt-hud-grid">
        ${stages
          .map((s) => {
            const pct = Math.round((s.ms / stageSum) * 100);
            const isSlow = !isDetectOnly && s === slowest && s.ms > 0;
            return `
              <div class="cbt-hud-cell${isSlow ? " slow" : ""}">
                <div class="cbt-hud-k">
                  <span style="color:${s.color};">${s.label}</span>
                  <span>${pct}%</span>
                </div>
                <div class="cbt-hud-v">${fmtStageMs(s.ms)}</div>
              </div>
            `;
          })
          .join("")}
        <div class="cbt-hud-cell total">
          <div class="cbt-hud-k"><span>Total</span><span>${tel.bubbles_detected ?? (bubbles || []).length}b</span></div>
          <div class="cbt-hud-v">${fmtStageMs(tel.total_ms)}</div>
        </div>
      </div>
      <div class="cbt-hud-bar">
        ${stages
          .map(
            (s) =>
              `<div style="width:${Math.max(2, (s.ms / stageSum) * 100)}%;background:${s.color};" title="${s.label}: ${fmtStageMs(s.ms)}"></div>`
          )
          .join("")}
      </div>
      <div class="cbt-hud-conf">
        <span>Det Conf: <strong>${avgDet !== null ? `${(avgDet * 100).toFixed(0)}%` : "N/A"}</strong>${
          minDet !== null ? ` (min ${(minDet * 100).toFixed(0)}%)` : ""
        }</span>
        <span>OCR Conf: <strong>${avgOcr !== null ? `${(avgOcr * 100).toFixed(0)}%` : "N/A"}</strong>${
          minOcr !== null ? ` (min ${(minOcr * 100).toFixed(0)}%)` : ""
        }</span>
      </div>
    `;
  }

  function extractConfSummary(tel, bubbles) {
    const detConfs = (bubbles || []).map((b) => Number(b.confidence)).filter((n) => Number.isFinite(n));
    const ocrConfs = (bubbles || [])
      .map((b) => (b.ocr_confidence !== null && b.ocr_confidence !== undefined ? Number(b.ocr_confidence) : NaN))
      .filter((n) => Number.isFinite(n));
    const avgDet =
      tel?.avg_detect_conf !== undefined && tel?.avg_detect_conf !== null
        ? Number(tel.avg_detect_conf)
        : detConfs.length
          ? detConfs.reduce((a, b) => a + b, 0) / detConfs.length
          : null;
    const avgOcr =
      tel?.avg_ocr_conf !== undefined && tel?.avg_ocr_conf !== null
        ? Number(tel.avg_ocr_conf)
        : ocrConfs.length
          ? ocrConfs.reduce((a, b) => a + b, 0) / ocrConfs.length
          : null;
    return { avgDet, avgOcr };
  }

  function renderMetricsHud(st) {
    const activeHasMetrics = Boolean(st?.telemetry);
    const snap = activeHasMetrics
      ? { telemetry: st.telemetry, bubbles: st.bubbles, isLast: false }
      : lastMetricsSnapshot
        ? { telemetry: lastMetricsSnapshot.telemetry, bubbles: lastMetricsSnapshot.bubbles, isLast: true }
        : null;

    // 1. Compact inline readout right inside the floating pill bar
    if (barMetricsEl) {
      const showInline = Boolean(settings.showDebugMetrics && !toolbarCollapsed && (snap || st?.status === "translating"));
      barMetricsEl.classList.toggle("show", showInline);
      if (showInline) {
        if (st?.status === "translating" && !snap) {
          barMetricsEl.innerHTML = `<span class="bm-time">RUN...</span>`;
        } else if (snap) {
          const { avgDet, avgOcr } = extractConfSummary(snap.telemetry, snap.bubbles);
          const parts = [`<span class="bm-time">${fmtStageMs(snap.telemetry.total_ms)}</span>`];
          if (avgDet !== null) {
            parts.push(`<span class="bm-det">D:${(avgDet * 100).toFixed(0)}%</span>`);
          }
          if (avgOcr !== null) {
            parts.push(`<span class="bm-ocr">O:${(avgOcr * 100).toFixed(0)}%</span>`);
          }
          barMetricsEl.innerHTML = parts.join(`<span class="bm-sep">·</span>`);
        }
      }
    }

    // 2. Expanded per-stage breakdown HUD (toggled open/closed by clicking the inline metrics chip)
    const shouldShowHud = Boolean(
      settings.showDebugMetrics &&
        metricsHudExpanded &&
        !toolbarCollapsed &&
        !settingsPopoverOpen &&
        snap?.telemetry
    );
    if (barMetricsEl) {
      barMetricsEl.classList.toggle("expanded", shouldShowHud);
    }
    if (!metricsHudEl) return;
    metricsHudEl.classList.toggle("show", shouldShowHud);
    if (!shouldShowHud) return;
    metricsHudEl.innerHTML = buildMetricsMarkup(snap.telemetry, snap.bubbles, snap.isLast);
  }

  function renderToolbarState() {
    mountShadowHost();
    const st = activePanel ? PANEL_STATE.get(activePanel) : null;
    const isBusy = st?.status === "translating";

    pillEl.classList.toggle("hidden", toolbarCollapsed);

    btnTranslate.disabled = !activePanel || isBusy;
    btnTranslate.innerHTML = isBusy ? SVG.spinner : SVG.translate;
    btnTranslate.title = isBusy
      ? "Translating..."
      : st?.translatedB64
        ? "Re-translate Panel"
        : "Translate Panel";

    btnAuto.classList.toggle("auto-on", Boolean(settings.autoTranslate));
    btnAuto.title = settings.autoTranslate
      ? "Auto Translate: ON (click to disable)"
      : "Auto Translate: OFF (click to enable)";

    btnDownload.disabled = !activePanel;
    btnDownload.title = st?.translatedB64 ? "Download Translated PNG" : "Download Panel Image";

    const hasAlternateView = Boolean(st?.translatedB64 || st?.debugB64 || st?.inpaintedB64);
    btnView.disabled = !hasAlternateView;
    btnView.classList.toggle("active-view", Boolean(hasAlternateView && st?.viewMode !== "original"));
    btnView.title = hasAlternateView
      ? `View: ${st.viewMode.toUpperCase()} (click to cycle Translated / Original / Debug / Inpainted)`
      : "View Mode (translate first)";

    if (isBusy) {
      badgeTop.textContent = "...";
      badgeSub.textContent = "RUN";
      btnSettings.className = "cbt-badge-btn";
    } else if (st?.telemetry) {
      badgeTop.textContent = String(st.telemetry.bubbles_detected ?? st.bubbles.length ?? 0);
      const sec = (Number(st.telemetry.total_ms || 0) / 1000).toFixed(2);
      badgeSub.textContent = `${sec}s`;
      btnSettings.className = "cbt-badge-btn ready";
    } else {
      badgeTop.textContent = st?.viewMode === "original" ? "ORG" : "--";
      badgeSub.textContent = settings.sourceLang === "auto" ? "AUTO" : settings.sourceLang.toUpperCase();
      btnSettings.className = `cbt-badge-btn ${healthData?.ready_for_inference === false ? "offline" : ""}`;
    }

    renderMetricsHud(st);
  }

  function renderDrawerBody() {
    const hostOn = isHostEnabled(settings, HOST_NAME);
    const models = healthData?.all_models?.length ? healthData.all_models : FALLBACK_MODELS;
    const st = activePanel ? PANEL_STATE.get(activePanel) : null;

    if (activeDrawerTab === "translate") {
      drawerBody.innerHTML = `
        <div class="cbt-power-card">
          <div style="display:flex;align-items:center;gap:8px;">
            ${SVG.power}
            <span>Enable on this site</span>
          </div>
          <button class="cbt-switch ${hostOn ? "on" : ""}" id="sw-host-enable" title="Toggle on ${HOST_NAME}"></button>
        </div>

        <div class="cbt-card">
          <div class="cbt-section-label">Translation</div>
          <div class="cbt-grid-2">
            <div class="cbt-field">
              <label class="cbt-has-tip" data-tip-key="model">Model <span class="cbt-info-mark">?</span></label>
              <div class="cbt-select-wrap">
                <select class="cbt-select" id="sel-model">
                  ${models
                    .map(
                      (m) =>
                        `<option value="${m.id}" ${settings.modelId === m.id ? "selected" : ""} ${
                          m.available === false ? "disabled" : ""
                        }>${m.short_name}${m.available === false ? " (missing)" : ""}</option>`
                    )
                    .join("")}
                </select>
              </div>
            </div>
            <div class="cbt-field">
              <label class="cbt-has-tip" data-tip-key="engine">Engine <span class="cbt-info-mark">?</span></label>
              <div class="cbt-select-wrap">
                <select class="cbt-select" id="sel-engine">
                  ${TRANSLATOR_ENGINES.map(
                    (e) =>
                      `<option value="${e.value}" ${
                        settings.translatorEngine === e.value ? "selected" : ""
                      }>${e.label}</option>`
                  ).join("")}
                </select>
              </div>
            </div>
            <div class="cbt-field">
              <label class="cbt-has-tip" data-tip-key="source">Source <span class="cbt-info-mark">?</span></label>
              <div class="cbt-select-wrap">
                <select class="cbt-select" id="sel-src">
                  ${SOURCE_LANGS.map(
                    (l) =>
                      `<option value="${l.value}" ${settings.sourceLang === l.value ? "selected" : ""}>${
                        l.label
                      }</option>`
                  ).join("")}
                </select>
              </div>
            </div>
            <div class="cbt-field">
              <label class="cbt-has-tip" data-tip-key="target">Target <span class="cbt-info-mark">?</span></label>
              <div class="cbt-select-wrap">
                <select class="cbt-select" id="sel-tgt">
                  ${TARGET_LANGS.map(
                    (l) =>
                      `<option value="${l.value}" ${settings.targetLang === l.value ? "selected" : ""}>${
                        l.label
                      }</option>`
                  ).join("")}
                </select>
              </div>
            </div>
          </div>
        </div>

        <div class="cbt-card">
          <div class="cbt-section-label">Options</div>
          <div class="cbt-pills-wrap">
            <button class="cbt-toggle-pill cbt-has-tip ${settings.autoTranslate ? "active" : ""}" id="pill-auto" data-tip-key="auto">
              ${SVG.auto}
              Auto Translate
            </button>
            <button class="cbt-toggle-pill cbt-has-tip ${settings.filterEdgeBanners ? "active" : ""}" id="pill-edge" data-tip-key="edge">
              ${SVG.shield}
              Edge Filter
            </button>
            <button class="cbt-toggle-pill cbt-has-tip ${
              settings.viewMode === "debug" ? "active" : ""
            }" id="pill-debug" data-tip-key="debug">
              ${SVG.box}
              Debug View
            </button>
            <button class="cbt-toggle-pill cbt-has-tip ${
              settings.showDebugMetrics ? "active" : ""
            }" id="pill-metrics" data-tip-key="metrics">
              ${SVG.metrics}
              Timing &amp; Conf
            </button>
          </div>
        </div>

        <div class="cbt-card">
          <button class="cbt-accordion-btn" id="btn-adv-toggle">
            <span>Advanced</span>
            <span>${advancedOpen ? "▲" : "▼"}</span>
          </button>
          <div class="cbt-accordion-body ${advancedOpen ? "open" : ""}" id="adv-body">
            <div class="cbt-field">
              <div class="cbt-slider-row">
                <span class="cbt-has-tip" data-tip-key="conf">Confidence <span class="cbt-info-mark">?</span></span>
                <strong id="lbl-conf">${settings.confThreshold.toFixed(2)}</strong>
              </div>
              <input class="cbt-range" id="rng-conf" type="range" min="0.15" max="0.85" step="0.05" value="${
                settings.confThreshold
              }" />
            </div>
            <div class="cbt-grid-2">
              <div class="cbt-field">
                <label class="cbt-has-tip" data-tip-key="view">Output View</label>
                <div class="cbt-select-wrap">
                  <select class="cbt-select" id="sel-view">
                    ${VIEW_MODES.map(
                      (v) =>
                        `<option value="${v.value}" ${settings.viewMode === v.value ? "selected" : ""}>${
                          v.label
                        }</option>`
                    ).join("")}
                  </select>
                </div>
              </div>
              <div class="cbt-field">
                <label class="cbt-has-tip" data-tip-key="minsize">Min Size (px)</label>
                <input class="cbt-input" id="inp-minsize" type="number" min="100" max="800" step="20" value="${
                  settings.minImageSize
                }" />
              </div>
            </div>
          </div>
        </div>

        <div class="cbt-action-row">
          <button class="cbt-btn teal" id="act-translate-visible">Translate Page</button>
          <button class="cbt-btn" id="act-detect-active">Detect Only</button>
        </div>
      `;

      drawerBody.querySelector("#sw-host-enable")?.addEventListener("click", () => {
        const nextDisabled = hostOn
          ? Array.from(new Set([...settings.disabledHosts, HOST_NAME]))
          : settings.disabledHosts.filter((h) => h !== HOST_NAME);
        saveSettings({ disabledHosts: nextDisabled });
      });

      drawerBody.querySelector("#sel-model")?.addEventListener("change", (e) => {
        saveSettings({ modelId: e.target.value });
      });
      drawerBody.querySelector("#sel-engine")?.addEventListener("change", (e) => {
        saveSettings({ translatorEngine: e.target.value });
      });
      drawerBody.querySelector("#sel-src")?.addEventListener("change", (e) => {
        saveSettings({ sourceLang: e.target.value });
      });
      drawerBody.querySelector("#sel-tgt")?.addEventListener("change", (e) => {
        saveSettings({ targetLang: e.target.value });
      });

      drawerBody.querySelector("#pill-auto")?.addEventListener("click", async () => {
        const next = !settings.autoTranslate;
        await saveSettings({ autoTranslate: next });
        if (next) {
          resetErroredPanelsForAuto();
          queueVisiblePanelsForAuto();
          showToast("Auto Translate: ON — translating panels continuously");
        } else {
          autoQueue.length = 0;
          showToast("Auto Translate: OFF");
        }
      });
      drawerBody.querySelector("#pill-edge")?.addEventListener("click", () => {
        saveSettings({ filterEdgeBanners: !settings.filterEdgeBanners });
      });
      drawerBody.querySelector("#pill-debug")?.addEventListener("click", () => {
        const nextView = settings.viewMode === "debug" ? "translated" : "debug";
        saveSettings({ viewMode: nextView });
        if (activePanel && PANEL_STATE.get(activePanel)?.debugB64) {
          applyPanelDisplay(activePanel, nextView);
          renderToolbarState();
        }
      });
      drawerBody.querySelector("#pill-metrics")?.addEventListener("click", async () => {
        const next = !settings.showDebugMetrics;
        await saveSettings({ showDebugMetrics: next });
        showToast(next ? "Timing & Confidence: ON" : "Timing & Confidence: OFF");
      });

      drawerBody.querySelector("#btn-adv-toggle")?.addEventListener("click", () => {
        advancedOpen = !advancedOpen;
        renderDrawerBody();
      });

      const rngConf = drawerBody.querySelector("#rng-conf");
      const lblConf = drawerBody.querySelector("#lbl-conf");
      rngConf?.addEventListener("input", (e) => {
        lblConf.textContent = Number(e.target.value).toFixed(2);
      });
      rngConf?.addEventListener("change", (e) => {
        saveSettings({ confThreshold: parseFloat(e.target.value) });
      });

      drawerBody.querySelector("#sel-view")?.addEventListener("change", (e) => {
        saveSettings({ viewMode: e.target.value });
        if (activePanel && PANEL_STATE.get(activePanel)?.translatedB64) {
          applyPanelDisplay(activePanel, e.target.value);
          renderToolbarState();
        }
      });
      drawerBody.querySelector("#inp-minsize")?.addEventListener("change", (e) => {
        saveSettings({ minImageSize: Number(e.target.value) || 220 });
        scanPanels();
      });

      drawerBody.querySelector("#act-translate-visible")?.addEventListener("click", async () => {
        const targets = getVisiblePanelsSorted();
        if (!targets.length) {
          showToast("No visible comic images found.", true);
          return;
        }
        showToast(`Translating ${targets.length} visible panel(s)...`);
        for (const el of targets) {
          await translatePanel(el);
        }
      });

      drawerBody.querySelector("#act-detect-active")?.addEventListener("click", () => {
        if (activePanel) translatePanel(activePanel, { detectOnly: true, force: true });
      });
    } else if (activeDrawerTab === "bubbles") {
      const bubbles = st?.bubbles || [];
      const detectedTag = st?.telemetry?.detected_source_lang
        ? ` • ${String(st.telemetry.detected_source_lang).toUpperCase()}`
        : "";
      const metricsBlock =
        settings.showDebugMetrics && st?.telemetry
          ? `<div class="cbt-card" style="gap:6px;">${buildMetricsMarkup(st.telemetry, bubbles)}</div>`
          : "";
      drawerBody.innerHTML = !bubbles.length
        ? `${metricsBlock}<div style="padding:20px 10px;text-align:center;font-size:11.5px;color:#7f8591;">
            No OCR or translation results yet.<br/>Click Translate on the floating bar first.
           </div>`
        : `
          ${metricsBlock}
          <div class="cbt-section-label">Detected Bubbles (${bubbles.length}${detectedTag})</div>
          ${bubbles
            .map((b) => {
              const ocrConfTag =
                b.ocr_confidence !== null && b.ocr_confidence !== undefined
                  ? ` · OCR ${(b.ocr_confidence * 100).toFixed(0)}%`
                  : "";
              return `
            <div class="cbt-bubble-item">
              <div class="cbt-bubble-meta">
                <span>#${b.id} Det ${(b.confidence * 100).toFixed(0)}%${ocrConfTag}</span>
                <span>${b.skipped ? "SKIPPED" : `${b.font_size_used || "--"}px`}</span>
              </div>
              <div class="cbt-bubble-ocr">${escapeHtml(b.ocr_text || "(empty)")}</div>
              <div class="cbt-bubble-tr">${escapeHtml(b.translated_text || "-")}</div>
            </div>
          `;
            })
            .join("")}
          <button class="cbt-btn" id="btn-restore-orig">Restore Original</button>
        `;

      drawerBody.querySelector("#btn-restore-orig")?.addEventListener("click", () => {
        if (activePanel) {
          applyPanelDisplay(activePanel, "original");
          renderToolbarState();
        }
      });
    } else {
      drawerBody.innerHTML = `
        <div class="cbt-card">
          <div class="cbt-field">
            <label>FastAPI Server URL</label>
            <input class="cbt-input" id="inp-api-url" type="url" value="${escapeHtml(settings.apiBaseUrl)}" />
          </div>
          <div class="cbt-action-row">
            <button class="cbt-btn teal" id="btn-save-url">Connect</button>
            <button class="cbt-btn" id="btn-rescan-models">Rescan</button>
          </div>
        </div>
        <div class="cbt-bubble-item">
          <div class="cbt-bubble-meta">
            <span>Backend Status</span>
            <span>${healthData ? healthData.status.toUpperCase() : "OFFLINE"}</span>
          </div>
          <div style="font-size:11px;color:#b7bcc6;">
            Device: <strong>${healthData?.device?.toUpperCase() || "-"}</strong> |
            Model: <strong>${healthData?.active_default || settings.modelId}</strong>
          </div>
        </div>
        <button class="cbt-btn" id="btn-open-studio">Open Web Studio</button>
      `;

      drawerBody.querySelector("#btn-save-url")?.addEventListener("click", async () => {
        const val = drawerBody.querySelector("#inp-api-url").value.trim();
        await saveSettings({ apiBaseUrl: val });
        await refreshHealth(false);
        showToast("Backend URL updated.");
      });
      drawerBody.querySelector("#btn-rescan-models")?.addEventListener("click", async () => {
        await refreshHealth(true);
        showToast("Model registry refreshed.");
      });
      drawerBody.querySelector("#btn-open-studio")?.addEventListener("click", () => {
        window.open(settings.apiBaseUrl, "_blank", "noopener");
      });
    }
    bindShadowTooltips(drawerBody);
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Prevent Chrome's native HTML5 image drag from hijacking toolbar dragging
  barRowEl?.addEventListener("dragstart", (e) => e.preventDefault());

  // Drag anywhere on the floating bar to move it freely across the entire screen
  barRowEl?.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    hideShadowTip();
    const startX = e.clientX;
    const startY = e.clientY;
    const rect = barRowEl.getBoundingClientRect();
    const origLeft = rect.left;
    const origTop = rect.top;
    let moved = false;

    const onMove = (ev) => {
      const dx = ev.clientX - startX;
      const dy = ev.clientY - startY;
      if (!moved && Math.hypot(dx, dy) >= 6) {
        moved = true;
        rootEl.classList.add("dragging");
      }
      if (!moved) return;
      ev.preventDefault();
      const clamped = clampPinnedPos({ left: origLeft + dx, top: origTop + dy });
      pinnedPos = clamped;
      rootEl.style.left = `${clamped.left}px`;
      rootEl.style.top = `${clamped.top}px`;
      updateFlipDirection(clamped.left, clamped.top);
    };

    const onUp = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      rootEl.classList.remove("dragging");
      if (moved && pinnedPos) {
        // Suppress the single release click so dragging from any button never accidentally triggers it
        const blockClick = (ce) => {
          ce.preventDefault();
          ce.stopPropagation();
        };
        barRowEl.addEventListener("click", blockClick, { capture: true, once: true });
        setTimeout(() => barRowEl.removeEventListener("click", blockClick, { capture: true }), 120);
        try {
          sessionStorage.setItem("cbt_toolbar_pos", JSON.stringify(pinnedPos));
        } catch {}
      }
    };

    window.addEventListener("pointermove", onMove, { passive: false });
    window.addEventListener("pointerup", onUp, { passive: true });
    window.addEventListener("pointercancel", onUp, { passive: true });
  });

  // Double-click the logo button to reset back to auto-following panels
  brandBtn.addEventListener("dblclick", () => {
    if (!pinnedPos) return;
    pinnedPos = null;
    try {
      sessionStorage.removeItem("cbt_toolbar_pos");
    } catch {}
    showToast("Floating bar reset to auto-follow");
    schedulePositionUpdate();
  });

  // Toolbar interactions
  brandBtn.addEventListener("click", () => {
    toolbarCollapsed = !toolbarCollapsed;
    if (toolbarCollapsed) {
      settingsPopoverOpen = false;
      metricsHudExpanded = false;
    }
    drawerEl.classList.toggle("open", settingsPopoverOpen);
    renderToolbarState();
  });

  btnTranslate.addEventListener("click", () => {
    if (!activePanel) return;
    const st = PANEL_STATE.get(activePanel);
    translatePanel(activePanel, { force: st?.status === "done" || st?.status === "error" });
  });

  btnAuto.addEventListener("click", async () => {
    const next = !settings.autoTranslate;
    await saveSettings({ autoTranslate: next });
    if (next) {
      resetErroredPanelsForAuto();
      queueVisiblePanelsForAuto();
      showToast("Auto Translate: ON — translating panels continuously");
    } else {
      autoQueue.length = 0;
      showToast("Auto Translate: OFF");
    }
  });

  btnDownload.addEventListener("click", async () => {
    if (!activePanel) return;
    const st = PANEL_STATE.get(activePanel);
    let url = null;
    let suffix = "original";
    if (st?.viewMode === "debug" && st.debugB64) {
      url = st.debugB64;
      suffix = "debug";
    } else if (st?.viewMode === "inpainted" && st.inpaintedB64) {
      url = st.inpaintedB64;
      suffix = "inpainted";
    } else if (st?.translatedB64) {
      url = st.translatedB64;
      suffix = "translated";
    } else {
      const payload = await extractPanelPayload(activePanel, st || {});
      url = payload.imageDataUrl || payload.imageUrl;
    }
    if (!url) {
      showToast("No image available to download.", true);
      return;
    }
    const pageSlug = (document.title || "comic").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 32);
    const filename = `${pageSlug}_${suffix}_${Date.now()}.png`;
    try {
      await sendBg("CBT_DOWNLOAD_IMAGE", { dataUrl: url, filename });
      const shortName =
        filename.length > 30 ? `${filename.slice(0, 22)}...${filename.slice(-4)}` : filename;
      showToast(`Downloading ${shortName}`);
    } catch {
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
    }
  });

  btnView.addEventListener("click", () => {
    if (!activePanel) return;
    const st = PANEL_STATE.get(activePanel);
    if (!st) return;
    const order = ["translated", "original", "debug", "inpainted"].filter((m) => {
      if (m === "original") return true;
      if (m === "translated") return Boolean(st.translatedB64);
      if (m === "debug") return Boolean(st.debugB64);
      if (m === "inpainted") return Boolean(st.inpaintedB64);
      return false;
    });
    if (order.length <= 1) return;
    const idx = order.indexOf(st.viewMode);
    const nextMode = order[(idx + 1) % order.length];
    applyPanelDisplay(activePanel, nextMode);
    renderToolbarState();
    showToast(`View: ${nextMode.toUpperCase()}`);
  });

  btnSettings.addEventListener("click", () => {
    settingsPopoverOpen = !settingsPopoverOpen;
    if (settingsPopoverOpen) {
      metricsHudExpanded = false;
    }
    drawerEl.classList.toggle("open", settingsPopoverOpen);
    if (settingsPopoverOpen) {
      renderDrawerBody();
      refreshHealth(false);
    }
    schedulePositionUpdate();
  });

  // Click the yellow/green/blue metrics chip (e.g. "6.68s · D:94% · O:62%") to toggle the Debug Metrics box below
  barMetricsEl?.addEventListener("click", () => {
    metricsHudExpanded = !metricsHudExpanded;
    if (metricsHudExpanded && settingsPopoverOpen) {
      settingsPopoverOpen = false;
      drawerEl.classList.remove("open");
    }
    renderToolbarState();
    schedulePositionUpdate();
  });

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeDrawerTab = btn.dataset.tab;
      tabBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderDrawerBody();
    });
  });

  // Hover tracking to switch active panel naturally
  document.addEventListener(
    "mouseover",
    (e) => {
      if (!isContextValid()) {
        handleContextInvalidated();
        return;
      }
      const target = e.target;
      if (!(target instanceof Element)) return;
      if (target.closest("#cbt-floating-host")) return;
      if ((target.tagName === "IMG" || target.tagName === "CANVAS") && isCandidatePanel(target)) {
        registerPanel(target);
        if (hoveredPanel !== target) {
          hoveredPanel = target;
          schedulePositionUpdate();
        }
      }
    },
    { passive: true }
  );

  // Observers for lazy-loaded webtoons & scrolling
  const intersectionObserver = new IntersectionObserver(
    (entries) => {
      let sawIntersecting = false;
      for (const entry of entries) {
        if (entry.isIntersecting && settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
          sawIntersecting = true;
          enqueueAutoTranslate(entry.target);
        }
      }
      if (sawIntersecting) scheduleAutoScan(180);
      schedulePositionUpdate();
    },
    { rootMargin: "400px 0px 1400px 0px" }
  );

  const mutationObserver = new MutationObserver((mutations) => {
    let added = false;
    for (const m of mutations) {
      if (m.type === "attributes" && m.target instanceof Element) {
        const el = m.target;
        if (el.tagName === "IMG") {
          const st = PANEL_STATE.get(el);
          const curSrc = el.getAttribute("src") || "";
          if (el.getAttribute("data-cbt-managed") === "true" && st) {
            if (curSrc.startsWith("data:image/")) continue;
            const isOrig = curSrc === st.originalSrc || (st.originalSrcAttr && curSrc === st.originalSrcAttr);
            if (curSrc && isOrig && st.status === "done" && st.viewMode !== "original") {
              // Site lazy-loader tried to revert src back to originalSrc — keep translated display
              applyPanelDisplay(el, st.viewMode);
              continue;
            }
            if (curSrc && !isOrig) {
              // SPA chapter/page swap on the same <img> element
              el.setAttribute("data-cbt-managed", "false");
              registerPanel(el);
              added = true;
            }
            continue;
          }
          registerPanel(el);
          added = true;
        }
      } else if (m.type === "childList") {
        for (const node of m.addedNodes) {
          if (!(node instanceof Element)) continue;
          if (node.id === "cbt-floating-host") continue;
          if (node.tagName === "IMG" || node.tagName === "CANVAS") {
            registerPanel(node);
            added = true;
          } else if (node.querySelectorAll) {
            node.querySelectorAll("img, canvas").forEach((el) => {
              registerPanel(el);
              added = true;
            });
          }
        }
      }
    }
    if (added) {
      schedulePositionUpdate();
      if (settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
        scheduleAutoScan(200);
      }
    }
  });

  // Listen to storage updates from Extension Popup
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local" || !changes[STORAGE_KEY_SETTINGS]) return;
    const prevAuto = settings.autoTranslate;
    settings = mergeSettings(changes[STORAGE_KEY_SETTINGS].newValue);
    renderToolbarState();
    if (settingsPopoverOpen) renderDrawerBody();
    schedulePositionUpdate();
    if (!prevAuto && settings.autoTranslate) {
      resetErroredPanelsForAuto();
      queueVisiblePanelsForAuto();
    } else if (prevAuto && !settings.autoTranslate) {
      autoQueue.length = 0;
    }
  });

  // Listen to direct commands from Extension Popup
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "CBT_PAGE_ACTION") {
      (async () => {
        if (msg.action === "translate_visible") {
          const targets = getVisiblePanelsSorted();
          for (const el of targets) await translatePanel(el);
          sendResponse({ ok: true, count: targets.length });
        } else if (msg.action === "detect_visible") {
          const targets = getVisiblePanelsSorted();
          for (const el of targets) await translatePanel(el, { detectOnly: true, force: true });
          sendResponse({ ok: true, count: targets.length });
        } else if (msg.action === "restore_all") {
          for (const el of PANEL_LIST) {
            if (PANEL_STATE.get(el)?.originalSrc || PANEL_STATE.get(el)?.originalCanvasDataUrl) {
              applyPanelDisplay(el, "original");
            }
          }
          renderToolbarState();
          sendResponse({ ok: true });
        } else if (msg.action === "get_page_stats") {
          scanPanels();
          sendResponse({ ok: true, panels: PANEL_LIST.size, hostname: HOST_NAME });
        }
      })();
      return true;
    }
  });

  function handleViewportChange() {
    if (!isContextValid()) {
      handleContextInvalidated();
      return;
    }
    schedulePositionUpdate();
    if (settings.autoTranslate && isHostEnabled(settings, HOST_NAME)) {
      scheduleAutoScan(250);
    }
  }

  async function init() {
    const stored = await chrome.storage.local.get(STORAGE_KEY_SETTINGS);
    const rawSettings = stored[STORAGE_KEY_SETTINGS];
    settings = mergeSettings(rawSettings);
    if (!rawSettings || Number(rawSettings.settingsVersion || 1) < SETTINGS_VERSION) {
      await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: settings });
    }
    mountShadowHost();
    scanPanels();
    refreshHealth(false);

    if (document.body) {
      mutationObserver.observe(document.body, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ["src", "srcset", "data-src"],
      });
    }
    window.addEventListener("scroll", handleViewportChange, { passive: true });
    document.addEventListener("scroll", handleViewportChange, { passive: true, capture: true });
    window.addEventListener("resize", handleViewportChange, { passive: true });
    window.addEventListener("load", () => {
      scanPanels();
      if (settings.autoTranslate) queueVisiblePanelsForAuto();
    });

    // Lightweight heartbeat catches lazy-loaded panels that finish decoding without DOM mutations
    autoHeartbeatId = setInterval(() => {
      if (!isContextValid()) {
        handleContextInvalidated();
        return;
      }
      if (
        !document.hidden &&
        settings.autoTranslate &&
        isHostEnabled(settings, HOST_NAME) &&
        !autoQueueRunning
      ) {
        queueVisiblePanelsForAuto();
      }
    }, 1500);

    if (settings.autoTranslate) {
      queueVisiblePanelsForAuto();
    }
  }

  init();
})();
