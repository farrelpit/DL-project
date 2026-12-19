(function () {
  "use strict";

  const {
    STORAGE_KEY_SETTINGS,
    STORAGE_KEY_HISTORY,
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
  } = globalThis.CBT_SHARED;

  let settings = mergeSettings(null);
  let health = null;
  let activeTabId = null;
  let activeHost = "";

  const els = {
    headerBadge: document.getElementById("header-status-badge"),
    headerText: document.getElementById("header-status-text"),
    masterSwitch: document.getElementById("master-switch"),
    powerHost: document.getElementById("power-host"),
    selModel: document.getElementById("sel-model"),
    selEngine: document.getElementById("sel-engine"),
    selSource: document.getElementById("sel-source"),
    selTarget: document.getElementById("sel-target"),
    optAuto: document.getElementById("opt-auto"),
    optEdge: document.getElementById("opt-edge"),
    optDebug: document.getElementById("opt-debug"),
    optToolbar: document.getElementById("opt-toolbar"),
    optMetrics: document.getElementById("opt-metrics"),
    advTrigger: document.getElementById("adv-trigger"),
    advContent: document.getElementById("adv-content"),
    actionsTrigger: document.getElementById("actions-trigger"),
    actionsContent: document.getElementById("actions-content"),
    rngConf: document.getElementById("rng-conf"),
    confVal: document.getElementById("conf-val"),
    selView: document.getElementById("sel-view"),
    inpMinSize: document.getElementById("inp-minsize"),
    pageStats: document.getElementById("page-stats"),
    btnTranslatePage: document.getElementById("btn-translate-page"),
    btnDetectPage: document.getElementById("btn-detect-page"),
    btnRestorePage: document.getElementById("btn-restore-page"),
    historyList: document.getElementById("history-list"),
    btnClearHistory: document.getElementById("btn-clear-history"),
    inpApiUrl: document.getElementById("inp-api-url"),
    btnSaveApi: document.getElementById("btn-save-api"),
    stStatus: document.getElementById("st-status"),
    stDevice: document.getElementById("st-device"),
    stDefault: document.getElementById("st-default"),
    stVersions: document.getElementById("st-versions"),
    modelsInfoList: document.getElementById("models-info-list"),
    btnOpenStudio: document.getElementById("btn-open-studio"),
    btnOpenDemo: document.getElementById("btn-open-demo"),
    btnRescanHeader: document.getElementById("btn-rescan-header"),
    btnResetDefaults: document.getElementById("btn-reset-defaults"),
    toast: document.getElementById("popup-toast"),
    tooltip: document.getElementById("ui-tooltip"),
    navBtns: Array.from(document.querySelectorAll(".nav-btn")),
    tabPanels: Array.from(document.querySelectorAll(".tab-panel")),
  };

  let toastTimer = null;
  function showToast(msg, isError = false) {
    els.toast.textContent = msg;
    els.toast.className = `popup-toast show${isError ? " error" : ""}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.remove("show"), 2600);
  }

  function setupTooltips() {
    let tipTimer = null;
    const hideTip = () => {
      if (tipTimer) clearTimeout(tipTimer);
      els.tooltip.classList.remove("visible");
    };

    document.querySelectorAll(".has-tip").forEach((el) => {
      const tipText = el.dataset.tip || (el.dataset.tipKey ? OPTION_TOOLTIPS[el.dataset.tipKey] : "");
      if (!tipText) return;

      el.addEventListener("mouseenter", () => {
        if (tipTimer) clearTimeout(tipTimer);
        tipTimer = setTimeout(() => {
          els.tooltip.textContent = tipText;
          els.tooltip.classList.add("visible");
          const rect = el.getBoundingClientRect();
          const tipRect = els.tooltip.getBoundingClientRect();
          const preferBottom = el.dataset.tipPos === "bottom" || rect.top < 56;
          let left = rect.left + rect.width / 2 - tipRect.width / 2;
          left = Math.max(8, Math.min(window.innerWidth - tipRect.width - 8, left));
          let top = preferBottom ? rect.bottom + 6 : rect.top - tipRect.height - 6;
          top = Math.max(8, Math.min(window.innerHeight - tipRect.height - 8, top));
          els.tooltip.style.left = `${Math.round(left)}px`;
          els.tooltip.style.top = `${Math.round(top)}px`;
        }, 160);
      });
      el.addEventListener("mouseleave", hideTip);
      el.addEventListener("mousedown", hideTip);
    });
  }

  function sendBg(type, payload) {
    return new Promise((resolve, reject) => {
      chrome.runtime.sendMessage({ type, payload, apiBaseUrl: settings.apiBaseUrl }, (res) => {
        if (chrome.runtime.lastError) {
          reject(new Error(chrome.runtime.lastError.message));
          return;
        }
        if (!res || !res.ok) {
          reject(new Error(res?.error || "Extension communication error"));
          return;
        }
        resolve(res.data);
      });
    });
  }

  function sendActiveTab(action) {
    return new Promise((resolve) => {
      if (!activeTabId) {
        resolve(null);
        return;
      }
      chrome.tabs.sendMessage(activeTabId, { type: "CBT_PAGE_ACTION", action }, (res) => {
        if (chrome.runtime.lastError) {
          resolve(null);
          return;
        }
        resolve(res);
      });
    });
  }

  async function saveSettings(patch) {
    settings = mergeSettings(Object.assign({}, settings, patch));
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: settings });
    renderAll();
  }

  function populateSelect(selectEl, items, currentValue) {
    selectEl.innerHTML = items
      .map(
        (item) =>
          `<option value="${item.value}" ${item.value === currentValue ? "selected" : ""} ${
            item.disabled ? "disabled" : ""
          }>${item.label}</option>`
      )
      .join("");
  }

  function renderModels() {
    const models = health?.all_models?.length ? health.all_models : FALLBACK_MODELS;
    const modelItems = models.map((m) => ({
      value: m.id,
      label: `${m.short_name}${m.available === false ? " (missing)" : ""}`,
      disabled: m.available === false,
    }));
    populateSelect(els.selModel, modelItems, settings.modelId);

    els.modelsInfoList.innerHTML = models
      .map((m) => {
        const metrics = m.metrics || {};
        const map50 = metrics.map50 !== undefined ? `mAP@50 ${metrics.map50.toFixed(3)}` : "";
        const cpu = metrics.cpu_ms_ref !== undefined ? `${Math.round(metrics.cpu_ms_ref)}ms` : "";
        const sz = m.file_size_mb || metrics.size_mb ? `${m.file_size_mb || metrics.size_mb} MB` : "";
        return `
          <div class="model-card">
            <div class="card-row">
              <strong>${m.short_name}</strong>
              <span style="color:${m.available ? "#a7f3d0" : "#fde68a"};font-weight:500;">
                ${m.available ? "READY" : "MISSING"}
              </span>
            </div>
            <div style="font-size:10.5px;color:#7f8591;">
              ${[map50, cpu, sz].filter(Boolean).join(" | ")}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderHealth() {
    if (!health) {
      els.headerBadge.className = "status-pill error";
      els.headerText.textContent = "Offline";
      els.stStatus.textContent = "Unreachable";
      els.stDevice.textContent = "-";
      els.stDefault.textContent = "-";
      els.stVersions.textContent = "-";
      return;
    }

    els.headerBadge.className = `status-pill ${health.ready_for_inference ? "ready" : ""}`;
    els.headerText.textContent = health.ready_for_inference
      ? `${health.device.toUpperCase()} Ready`
      : "No Weights";
    els.stStatus.textContent = health.status;
    els.stDevice.textContent = health.device.toUpperCase();
    els.stDefault.textContent = health.active_default || "-";
    const v = health.versions || {};
    els.stVersions.textContent = `Py ${v.python || "-"} / Torch ${v.torch || "-"}`;
  }

  function renderAll() {
    const enabledOnHost = isHostEnabled(settings, activeHost);
    els.masterSwitch.classList.toggle("on", enabledOnHost);
    els.masterSwitch.setAttribute("aria-checked", String(enabledOnHost));
    els.powerHost.textContent = activeHost ? `Site: ${activeHost}` : "Global setting";

    renderModels();
    populateSelect(els.selEngine, TRANSLATOR_ENGINES, settings.translatorEngine);
    populateSelect(els.selSource, SOURCE_LANGS, settings.sourceLang);
    populateSelect(els.selTarget, TARGET_LANGS, settings.targetLang);
    populateSelect(els.selView, VIEW_MODES, settings.viewMode);

    els.optAuto.classList.toggle("active", Boolean(settings.autoTranslate));
    els.optEdge.classList.toggle("active", Boolean(settings.filterEdgeBanners));
    els.optDebug.classList.toggle("active", settings.viewMode === "debug");
    els.optToolbar.classList.toggle("active", Boolean(settings.showFloatingToolbar));
    els.optMetrics?.classList.toggle("active", Boolean(settings.showDebugMetrics));

    els.rngConf.value = String(settings.confThreshold);
    els.confVal.textContent = settings.confThreshold.toFixed(2);
    els.inpMinSize.value = String(settings.minImageSize);
    els.inpApiUrl.value = settings.apiBaseUrl;

    renderHealth();
  }

  async function renderHistory() {
    const res = await chrome.storage.local.get(STORAGE_KEY_HISTORY);
    const items = Array.isArray(res[STORAGE_KEY_HISTORY]) ? res[STORAGE_KEY_HISTORY] : [];
    if (!items.length) {
      els.historyList.innerHTML = `<div class="empty-state">No translation history yet.<br/>Translate a comic panel to view OCR results and latency here.</div>`;
      return;
    }

    els.historyList.innerHTML = items
      .map((item) => {
        const dt = new Date(item.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        const t = item.telemetry || {};
        const bubblesHtml = (item.bubbles || [])
          .map(
            (b) => `
            <div class="bubble-line">
              <small>#${b.id}: ${escapeHtml(b.ocr_text || "-")}</small><br/>
              <strong>${escapeHtml(b.translated_text || (b.skipped ? "(skipped)" : "-"))}</strong>
            </div>
          `
          )
          .join("");

        const seamChip = item.seamStitched
          ? `<span class="history-tag seam">SEAM</span>`
          : "";
        const imgTag = item.imageLabel
          ? `<span class="history-tag">${escapeHtml(item.imageLabel)}</span>`
          : "";

        const srcLabel =
          item.sourceLang === "auto" && item.detectedSourceLang
            ? `AUTO (${String(item.detectedSourceLang).toUpperCase()})`
            : (item.sourceLang || "").toUpperCase();

        const fmtStage = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`);
        let metricsHtml = "";
        if (settings.showDebugMetrics && t.detect_ms !== undefined) {
          const stages = [
            { k: "Det", ms: Number(t.detect_ms || 0) },
            { k: "OCR", ms: Number(t.ocr_ms || 0) },
            { k: "MT", ms: Number(t.translate_ms || 0) },
            { k: "Inp", ms: Number(t.inpaint_ms || 0) },
            { k: "Ren", ms: Number(t.render_ms || 0) },
          ];
          const maxMs = Math.max(...stages.map((s) => s.ms), 0.1);
          const stageChips = stages
            .map((s) => `<span class="hm-chip${s.ms === maxMs && s.ms > 0 ? " slow" : ""}">${s.k} ${fmtStage(s.ms)}</span>`)
            .join("");
          const detConf =
            t.avg_detect_conf !== undefined && t.avg_detect_conf !== null
              ? `<span class="hm-chip conf">DetConf ${(t.avg_detect_conf * 100).toFixed(0)}%</span>`
              : "";
          const ocrConf =
            t.avg_ocr_conf !== undefined && t.avg_ocr_conf !== null
              ? `<span class="hm-chip conf">OCRConf ${(t.avg_ocr_conf * 100).toFixed(0)}%</span>`
              : "";
          metricsHtml = `<div class="history-metrics">${stageChips}${detConf}${ocrConf}</div>`;
        }

        return `
          <div class="history-card">
            <div class="history-title-row">
              <div class="history-title">${escapeHtml(item.pageTitle || "Comic Page")}</div>
              ${imgTag}${seamChip}
            </div>
            <div class="history-meta">
              <span>${dt}</span>
              <span>${srcLabel} -> ${(item.targetLang || "").toUpperCase()}</span>
              <span>${t.bubbles_translated ?? 0}/${t.bubbles_detected ?? 0} bubbles</span>
              <span>${t.total_ms ? `${Math.round(t.total_ms)} ms` : ""}</span>
            </div>
            ${metricsHtml}
            ${bubblesHtml ? `<div class="bubble-preview">${bubblesHtml}</div>` : ""}
          </div>
        `;
      })
      .join("");
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function checkBackend(reload = false) {
    try {
      health = await sendBg(reload ? "CBT_RELOAD_MODELS" : "CBT_GET_HEALTH", {});
      if (
        health?.active_default &&
        (!settings.modelId || !health.available_models?.some((m) => m.id === settings.modelId))
      ) {
        await saveSettings({ modelId: health.active_default });
      }
      if (reload) showToast("Model registry refreshed.");
    } catch {
      health = null;
      if (reload) showToast("Backend unreachable.", true);
    }
    renderAll();
  }

  // Event bindings
  els.masterSwitch.addEventListener("click", () => {
    const currentlyOn = isHostEnabled(settings, activeHost);
    if (!activeHost) {
      saveSettings({ enabled: !currentlyOn });
      return;
    }
    const nextDisabled = currentlyOn
      ? Array.from(new Set([...settings.disabledHosts, activeHost]))
      : settings.disabledHosts.filter((h) => h !== activeHost);
    saveSettings({ enabled: true, disabledHosts: nextDisabled });
  });

  els.selModel.addEventListener("change", (e) => saveSettings({ modelId: e.target.value }));
  els.selEngine.addEventListener("change", (e) => saveSettings({ translatorEngine: e.target.value }));
  els.selSource.addEventListener("change", (e) => saveSettings({ sourceLang: e.target.value }));
  els.selTarget.addEventListener("change", (e) => saveSettings({ targetLang: e.target.value }));
  els.selView.addEventListener("change", (e) => saveSettings({ viewMode: e.target.value }));

  els.optAuto.addEventListener("click", () => saveSettings({ autoTranslate: !settings.autoTranslate }));
  els.optEdge.addEventListener("click", () =>
    saveSettings({ filterEdgeBanners: !settings.filterEdgeBanners })
  );
  els.optDebug.addEventListener("click", () =>
    saveSettings({ viewMode: settings.viewMode === "debug" ? "translated" : "debug" })
  );
  els.optToolbar.addEventListener("click", () =>
    saveSettings({ showFloatingToolbar: !settings.showFloatingToolbar })
  );
  els.optMetrics?.addEventListener("click", () => {
    const next = !settings.showDebugMetrics;
    saveSettings({ showDebugMetrics: next });
    showToast(next ? "Timing & Confidence: ON" : "Timing & Confidence: OFF");
  });

  els.rngConf.addEventListener("input", (e) => {
    els.confVal.textContent = Number(e.target.value).toFixed(2);
  });
  els.rngConf.addEventListener("change", (e) =>
    saveSettings({ confThreshold: parseFloat(e.target.value) })
  );
  els.inpMinSize.addEventListener("change", (e) =>
    saveSettings({ minImageSize: Number(e.target.value) || 220 })
  );

  els.advTrigger.addEventListener("click", () => {
    els.advTrigger.classList.toggle("open");
    els.advContent.classList.toggle("open");
  });
  els.actionsTrigger.addEventListener("click", () => {
    els.actionsTrigger.classList.toggle("open");
    els.actionsContent.classList.toggle("open");
  });

  els.btnTranslatePage.addEventListener("click", async () => {
    showToast("Translating visible panels...");
    const res = await sendActiveTab("translate_visible");
    if (!res) showToast("Open a comic webpage first.", true);
    else showToast(`Processed ${res.count} panel(s).`);
  });

  els.btnDetectPage.addEventListener("click", async () => {
    showToast("Detecting speech bubbles...");
    const res = await sendActiveTab("detect_visible");
    if (!res) showToast("Open a comic webpage first.", true);
    else showToast(`Detected bubbles on ${res.count} panel(s).`);
  });

  els.btnRestorePage.addEventListener("click", async () => {
    await sendActiveTab("restore_all");
    showToast("Original images restored.");
  });

  els.btnClearHistory.addEventListener("click", async () => {
    await chrome.storage.local.set({ [STORAGE_KEY_HISTORY]: [] });
    renderHistory();
  });

  els.btnSaveApi.addEventListener("click", async () => {
    await saveSettings({ apiBaseUrl: els.inpApiUrl.value.trim() });
    await checkBackend(false);
    showToast(health ? "Connected to DL backend!" : "Failed to reach backend.", !health);
  });

  els.btnRescanHeader.addEventListener("click", () => checkBackend(true));

  els.btnOpenDemo.addEventListener("click", () => {
    chrome.tabs.create({ url: `${settings.apiBaseUrl}/demo-reader` });
  });

  els.btnOpenStudio.addEventListener("click", () => {
    chrome.tabs.create({ url: settings.apiBaseUrl });
  });

  els.btnResetDefaults.addEventListener("click", async () => {
    await saveSettings(DEFAULT_SETTINGS);
    showToast("Settings reset to defaults.");
  });

  els.navBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      els.navBtns.forEach((b) => b.classList.toggle("active", b === btn));
      els.tabPanels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "history") renderHistory();
    });
  });

  async function init() {
    const stored = await chrome.storage.local.get(STORAGE_KEY_SETTINGS);
    const rawSettings = stored[STORAGE_KEY_SETTINGS];
    settings = mergeSettings(rawSettings);
    if (!rawSettings || Number(rawSettings.settingsVersion || 1) < SETTINGS_VERSION) {
      await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: settings });
    }

    try {
      const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tabs[0]) {
        activeTabId = tabs[0].id;
        try {
          activeHost = new URL(tabs[0].url || "").hostname;
        } catch {
          activeHost = "";
        }
      }
    } catch {}

    renderAll();
    setupTooltips();
    checkBackend(false);

    const stats = await sendActiveTab("get_page_stats");
    if (stats && stats.ok) {
      els.pageStats.textContent = `${stats.panels} comic panel(s) found on ${stats.hostname}`;
    } else {
      els.pageStats.textContent = "Open any comic site or click the Demo Reader icon above.";
    }
  }

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes[STORAGE_KEY_HISTORY]) {
      renderHistory();
    }
  });

  init();
})();
