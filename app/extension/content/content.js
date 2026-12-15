/* Floating App Content Script - Comic DL Translator */
(function () {
  "use strict";

  if (window.__CBT_CONTENT_LOADED__) return;
  window.__CBT_CONTENT_LOADED__ = true;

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
  const PANEL_STATE = new WeakMap(); // Element -> { originalSrc, originalSrcset, originalCanvasDataUrl, translatedB64, debugB64, inpaintedB64, bubbles, telemetry, viewMode, status, error }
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
  const autoQueue = [];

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
  };

  const styleEl = document.createElement("style");
  styleEl.textContent = SHADOW_STYLES;
  shadow.appendChild(styleEl);

  const rootEl = document.createElement("div");
  rootEl.className = "cbt-root";
  rootEl.innerHTML = `
    <div class="cbt-bar-row">
      <button class="cbt-brand-btn cbt-has-tip" data-tip="Toggle floating toolbar" title="Toggle toolbar">
        <img src="${chrome.runtime.getURL("icons/logo.png")}" alt="Comic DL" />
      </button>
      <div class="cbt-pill" id="cbt-pill">
        <button class="cbt-icon-btn primary cbt-has-tip" id="btn-translate" data-tip="Translate active comic panel">${SVG.translate}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-auto" data-tip="Auto-translate panels while scrolling">${SVG.auto}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-download" data-tip="Download translated image">${SVG.download}</button>
        <button class="cbt-icon-btn cbt-has-tip" id="btn-view" data-tip="Cycle view: Translated / Original / Debug / Inpainted">${SVG.image}</button>
        <div class="cbt-divider"></div>
        <button class="cbt-badge-btn cbt-has-tip" id="btn-settings" data-tip="Open settings &amp; bubble inspector">
          <span class="cbt-badge-top" id="badge-top">--</span>
          <span class="cbt-badge-sub" id="badge-sub">CFG</span>
        </button>
      </div>
    </div>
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
    if (!shadowHost.isConnected && document.documentElement) {
      document.documentElement.appendChild(shadowHost);
    }
  }

  const brandBtn = shadow.querySelector(".cbt-brand-btn");
  const pillEl = shadow.getElementById("cbt-pill");
  const btnTranslate = shadow.getElementById("btn-translate");
  const btnAuto = shadow.getElementById("btn-auto");
  const btnDownload = shadow.getElementById("btn-download");
  const btnView = shadow.getElementById("btn-view");
  const btnSettings = shadow.getElementById("btn-settings");
  const badgeTop = shadow.getElementById("badge-top");
  const badgeSub = shadow.getElementById("badge-sub");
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

  function sendBg(type, payload) {
    return new Promise((resolve, reject) => {
      try {
        chrome.runtime.sendMessage({ type, payload, apiBaseUrl: settings.apiBaseUrl }, (res) => {
          if (chrome.runtime.lastError) {
            reject(new Error(chrome.runtime.lastError.message));
            return;
          }
          if (!res || !res.ok) {
            reject(new Error(res?.error || "Extension communication error."));
            return;
          }
          resolve(res.data);
        });
      } catch (err) {
        reject(err);
      }
    });
  }

  async function saveSettings(patch) {
    settings = mergeSettings(Object.assign({}, settings, patch));
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: settings });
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
          st.status = "idle";
          st.translatedB64 = null;
          st.debugB64 = null;
          st.inpaintedB64 = null;
          st.bubbles = [];
          st.telemetry = null;
          st.error = null;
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
        translatedB64: null,
        debugB64: null,
        inpaintedB64: null,
        bubbles: [],
        telemetry: null,
        error: null,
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

  function pickActivePanel() {
    if (!isHostEnabled(settings, HOST_NAME) || !settings.showFloatingToolbar) {
      rootEl.classList.remove("visible");
      return;
    }

    if (settingsPopoverOpen && activePanel && activePanel.isConnected) {
      positionToolbarOver(activePanel);
      return;
    }

    if (hoveredPanel && hoveredPanel.isConnected && isCandidatePanel(hoveredPanel)) {
      activePanel = hoveredPanel;
      positionToolbarOver(activePanel);
      return;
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

    activePanel = best;
    if (activePanel) {
      positionToolbarOver(activePanel);
    } else {
      rootEl.classList.remove("visible");
    }
  }

  function positionToolbarOver(el) {
    mountShadowHost();
    const r = el.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight || r.right < 0 || r.left > window.innerWidth) {
      rootEl.classList.remove("visible");
      return;
    }
    const neededW = settingsPopoverOpen ? Math.min(352, window.innerWidth - 16) : 250;
    const left = Math.max(8, Math.min(window.innerWidth - neededW - 8, r.left + 10));
    const top = Math.max(8, Math.min(window.innerHeight - 52, r.bottom - 48, r.top + 10));
    rootEl.style.left = `${Math.round(left)}px`;
    rootEl.style.top = `${Math.round(top)}px`;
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
      // Convert blob URL inside page context
      const c = document.createElement("canvas");
      c.width = el.naturalWidth || el.width;
      c.height = el.naturalHeight || el.height;
      c.getContext("2d").drawImage(el, 0, 0);
      return { imageDataUrl: c.toDataURL("image/png") };
    }
    return { imageUrl: src };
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
        st.telemetry = {
          detect_ms: res.detect_ms,
          total_ms: res.detect_ms,
          bubbles_detected: st.bubbles.length,
          model_used: res.model_used,
          device: res.device,
        };
        st.status = "done";
        applyPanelDisplay(el, "debug");
        showToast(`Detect only: ${st.bubbles.length} bubble (${res.detect_ms.toFixed(0)} ms)`);
      } else {
        st.translatedB64 = res.translated_image_b64;
        st.inpaintedB64 = res.inpainted_image_b64;
        st.debugB64 = res.debug_image_b64;
        st.bubbles = res.bubbles || [];
        st.telemetry = res.telemetry;
        st.status = "done";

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
      }
    } catch (err) {
      st.status = "error";
      st.error = err instanceof Error ? err.message : String(err);
      showToast(st.error, true);
    } finally {
      el.removeAttribute("data-cbt-translating");
      renderToolbarState();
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

  function renderToolbarState() {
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
      drawerBody.innerHTML = !bubbles.length
        ? `<div style="padding:20px 10px;text-align:center;font-size:11.5px;color:#7f8591;">
            No OCR or translation results yet.<br/>Click Translate on the floating bar first.
           </div>`
        : `
          <div class="cbt-section-label">Detected Bubbles (${bubbles.length}${detectedTag})</div>
          ${bubbles
            .map(
              (b) => `
            <div class="cbt-bubble-item">
              <div class="cbt-bubble-meta">
                <span>#${b.id} (${(b.confidence * 100).toFixed(0)}%)</span>
                <span>${b.skipped ? "SKIPPED" : `${b.font_size_used || "--"}px`}</span>
              </div>
              <div class="cbt-bubble-ocr">${escapeHtml(b.ocr_text || "(empty)")}</div>
              <div class="cbt-bubble-tr">${escapeHtml(b.translated_text || "-")}</div>
            </div>
          `
            )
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

  // Toolbar interactions
  brandBtn.addEventListener("click", () => {
    toolbarCollapsed = !toolbarCollapsed;
    if (toolbarCollapsed) settingsPopoverOpen = false;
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
    drawerEl.classList.toggle("open", settingsPopoverOpen);
    if (settingsPopoverOpen) {
      renderDrawerBody();
      refreshHealth(false);
    }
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
    setInterval(() => {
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
