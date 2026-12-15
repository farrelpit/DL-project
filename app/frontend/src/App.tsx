import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import { BubbleInspector } from "./components/BubbleInspector";
import { CompareCanvas } from "./components/CompareCanvas";
import { ControlPanel } from "./components/ControlPanel";
import { TelemetryBar } from "./components/TelemetryBar";
import {
  detectBubblesOnly,
  fetchHealth,
  fetchSampleFile,
  fetchSamples,
  reloadModels,
  rerenderPage,
  translatePage,
} from "./services/api";
import type {
  BubbleResult,
  HealthResponse,
  SampleInfo,
  TelemetryData,
  TranslationConfig,
  ViewMode,
} from "./types";

const DEFAULT_CONFIG: TranslationConfig = {
  sourceLang: "auto",
  targetLang: "id",
  modelId: "",
  confThreshold: 0.3,
  filterEdgeBanners: true,
  translatorEngine: "google",
  showDebugMetrics: false,
};

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleInfo[]>([]);
  const [config, setConfig] = useState<TranslationConfig>(DEFAULT_CONFIG);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageDims, setImageDims] = useState<{ w: number; h: number } | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>("compare");
  const [translatedB64, setTranslatedB64] = useState<string | null>(null);
  const [inpaintedB64, setInpaintedB64] = useState<string | null>(null);
  const [debugB64, setDebugB64] = useState<string | null>(null);
  const [bubbles, setBubbles] = useState<BubbleResult[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetryData | null>(null);
  const [detectOnlyMeta, setDetectOnlyMeta] = useState<{
    detect_ms: number;
    bubbles: number;
    filtered_nested: number;
    filtered_edge: number;
    model_used: string;
    device: string;
    avg_detect_conf?: number | null;
    min_detect_conf?: number | null;
  } | null>(null);

  const [isBusy, setIsBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState("");
  const [isRerendering, setIsRerendering] = useState(false);
  const [isDirty, setIsDirty] = useState(false);
  const [lastRerenderMs, setLastRerenderMs] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg((prev) => (prev === msg ? null : prev)), 2600);
  }, []);

  const loadBackendStatus = useCallback(async (forceReload = false) => {
    try {
      const data = forceReload ? await reloadModels() : await fetchHealth();
      setHealth(data);
      setConfig((prev) => ({
        ...prev,
        modelId:
          prev.modelId && data.available_models.some((m) => m.id === prev.modelId)
            ? prev.modelId
            : data.active_default ?? "",
      }));
      if (forceReload) {
        showToast(
          data.ready_for_inference
            ? `Model terdeteksi: ${data.available_models.map((m) => m.short_name).join(", ")}`
            : "Belum ditemukan file .pt di app/models/",
        );
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gagal menghubungi backend API.");
    }
  }, [showToast]);

  useEffect(() => {
    loadBackendStatus(false);
    fetchSamples()
      .then((list) => setSamples(list.filter((s) => s.available)))
      .catch(() => {});
  }, [loadBackendStatus]);

  const resetResults = useCallback(() => {
    setTranslatedB64(null);
    setInpaintedB64(null);
    setDebugB64(null);
    setBubbles([]);
    setTelemetry(null);
    setDetectOnlyMeta(null);
    setIsDirty(false);
    setLastRerenderMs(null);
  }, []);

  const handleFileSelected = useCallback(
    (file: File) => {
      setErrorMsg(null);
      resetResults();
      setSelectedFile(file);

      setPreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(file);
      });

      const img = new Image();
      const tmpUrl = URL.createObjectURL(file);
      img.onload = () => {
        setImageDims({ w: img.naturalWidth, h: img.naturalHeight });
        URL.revokeObjectURL(tmpUrl);
      };
      img.src = tmpUrl;
    },
    [resetResults],
  );

  // Global Ctrl+V clipboard paste listener
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "TEXTAREA" || target.tagName === "INPUT")) {
        return;
      }
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of Array.from(items)) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            const pasted = new File([blob], `pasted_${Date.now()}.png`, {
              type: blob.type || "image/png",
            });
            handleFileSelected(pasted);
            showToast("Gambar dari clipboard berhasil ditempel (Ctrl+V).");
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleFileSelected, showToast]);

  const handleClearFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setSelectedFile(null);
    setImageDims(null);
    resetResults();
  };

  const handleLoadSample = async (sample: SampleInfo) => {
    setErrorMsg(null);
    try {
      const file = await fetchSampleFile(sample);
      handleFileSelected(file);
      setConfig((prev) => ({
        ...prev,
        sourceLang: prev.sourceLang === "auto" ? "auto" : sample.source_lang,
        targetLang: sample.target_lang,
      }));
      showToast(`Sampel dimuat: ${sample.title}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gagal memuat sampel.");
    }
  };

  const handleTranslate = async () => {
    if (!selectedFile) return;
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel("Translating page...");
    try {
      const res = await translatePage(selectedFile, config);
      setTranslatedB64(res.translated_image_b64);
      setInpaintedB64(res.inpainted_image_b64);
      setDebugB64(res.debug_image_b64);
      setBubbles(res.bubbles);
      setTelemetry(res.telemetry);
      setDetectOnlyMeta(null);
      setIsDirty(false);
      setLastRerenderMs(null);
      setViewMode("compare");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Pipeline translasi gagal.");
    } finally {
      setIsBusy(false);
      setBusyLabel("");
    }
  };

  const handleDetectOnly = async () => {
    if (!selectedFile) return;
    setErrorMsg(null);
    setIsBusy(true);
    setBusyLabel("Detecting bubbles...");
    try {
      const res = await detectBubblesOnly(selectedFile, config);
      setDebugB64(res.debug_image_b64);
      setBubbles(res.bubbles);
      setTranslatedB64(null);
      setInpaintedB64(null);
      setTelemetry(null);
      const detConfs = res.bubbles.map((b) => b.confidence);
      setDetectOnlyMeta({
        detect_ms: res.detect_ms,
        bubbles: res.bubbles.length,
        filtered_nested: res.bubbles_filtered_nested,
        filtered_edge: res.bubbles_filtered_edge,
        model_used: res.model_used,
        device: res.device,
        avg_detect_conf: detConfs.length ? detConfs.reduce((a, b) => a + b, 0) / detConfs.length : null,
        min_detect_conf: detConfs.length ? Math.min(...detConfs) : null,
      });
      setIsDirty(false);
      setViewMode("debug");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Deteksi bubble gagal.");
    } finally {
      setIsBusy(false);
      setBusyLabel("");
    }
  };

  const handleUpdateBubble = (id: number, patch: Partial<BubbleResult>) => {
    setBubbles((prev) => prev.map((b) => (b.id === id ? { ...b, ...patch } : b)));
    setIsDirty(true);
  };

  const handleApplyRerender = async () => {
    if (!inpaintedB64) return;
    setIsRerendering(true);
    setErrorMsg(null);
    try {
      const res = await rerenderPage(
        inpaintedB64,
        bubbles.map((b) => ({
          id: b.id,
          bbox: b.bbox,
          translated_text: b.translated_text,
          skipped: b.skipped,
          is_dark_bubble: b.is_dark_bubble,
          bg_color: b.bg_color,
          text_box: b.text_box ?? null,
        })),
      );
      setTranslatedB64(res.translated_image_b64);
      setLastRerenderMs(res.render_ms);
      setIsDirty(false);
      setBubbles((prev) =>
        prev.map((b) => ({
          ...b,
          font_size_used: res.font_sizes[String(b.id)] ?? b.font_size_used,
        })),
      );
      if (viewMode === "debug" || viewMode === "inpainted") {
        setViewMode("compare");
      }
      showToast(`Re-render selesai dalam ${res.render_ms.toFixed(1)} ms.`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Re-render gagal.");
    } finally {
      setIsRerendering(false);
    }
  };

  const activeModelObj = health?.available_models.find((m) => m.id === config.modelId);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Header Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-lg shadow-indigo-500/25">
              <Sparkles className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-white sm:text-base">
                Comic Bubble Translator — Multi-Domain DL
              </h1>
              <p className="text-[11px] text-slate-400">
                COMP6826001 Deep Learning • Trained YOLOv8 + Dual OCR + Telea Inpainting
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Sample Gallery Quick-Load Pills */}
            {samples.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/80 px-2 py-1">
                <span className="inline-flex items-center gap-1 px-1 text-[11px] font-semibold text-slate-400">
                  <BookOpen className="h-3.5 w-3.5 text-indigo-400" />
                  Samples:
                </span>
                {samples.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    disabled={isBusy}
                    onClick={() => handleLoadSample(s)}
                    title={s.description}
                    className="rounded-lg bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-indigo-600 hover:text-white transition-colors disabled:opacity-40"
                  >
                    {s.domain}
                  </button>
                ))}
              </div>
            )}

            {/* Active Model Badge */}
            <div
              className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium ${
                health?.ready_for_inference
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-300"
              }`}
            >
              {health?.ready_for_inference ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  <span>
                    {activeModelObj?.short_name ?? "Detector Ready"} |{" "}
                    {health.device.toUpperCase()}
                  </span>
                </>
              ) : (
                <>
                  <Cpu className="h-3.5 w-3.5" />
                  <span>Weights Missing</span>
                </>
              )}
              <button
                type="button"
                onClick={() => loadBackendStatus(true)}
                title="Rescan app/models/"
                className="ml-1 rounded p-0.5 hover:bg-white/10 transition-colors"
              >
                <RefreshCw className="h-3 w-3" />
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main 2-Column Studio Workspace */}
      <main className="mx-auto max-w-[1600px] px-4 py-4">
        {/* Missing Weights Setup Banner */}
        {health && !health.ready_for_inference && (
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3 rounded-2xl border border-amber-500/40 bg-amber-500/10 p-4 text-xs text-amber-100">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-400" />
              <div className="space-y-1">
                <p className="font-semibold text-amber-200">
                  File bobot model hasil training belum ditemukan di <code>app/models/</code>
                </p>
                <p className="text-amber-100/85">
                  Unduh <code>outputs/experiments/exp4_architecture/weights/best.pt</code> dari Google
                  Drive dan simpan sebagai <code>app/models/manwga_exp4_yolov8s_best.pt</code> (opsional:{" "}
                  <code>manwga_exp1_yolov8n_best.pt</code> &amp; <code>manwga_exp2_color_yolov8n_best.pt</code>), lalu klik tombol Rescan.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => loadBackendStatus(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400 transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Rescan app/models/
            </button>
          </div>
        )}

        {/* Error Banner */}
        {errorMsg && (
          <div className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => setErrorMsg(null)}
              className="rounded p-1 hover:bg-rose-500/20"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-[340px_minmax(0,1fr)] items-start">
          {/* Left Control Sidebar */}
          <ControlPanel
            health={health}
            config={config}
            onConfigChange={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
            previewUrl={previewUrl}
            fileName={selectedFile?.name ?? null}
            imageDims={imageDims}
            onFileSelected={handleFileSelected}
            onClearFile={handleClearFile}
            onTranslate={handleTranslate}
            onDetectOnly={handleDetectOnly}
            isBusy={isBusy}
            busyLabel={busyLabel}
          />

          {/* Right Main Viewer + Telemetry + Inspector */}
          <div className="space-y-4 min-w-0">
            <CompareCanvas
              originalUrl={previewUrl}
              translatedB64={translatedB64}
              debugB64={debugB64}
              inpaintedB64={inpaintedB64}
              viewMode={viewMode}
              onViewModeChange={setViewMode}
              fileName={selectedFile?.name ?? null}
              isBusy={isBusy}
            />

            {config.showDebugMetrics && (
              <TelemetryBar telemetry={telemetry} detectOnlyMeta={detectOnlyMeta} />
            )}

            <BubbleInspector
              bubbles={bubbles}
              canRerender={Boolean(inpaintedB64)}
              isDirty={isDirty}
              isRerendering={isRerendering}
              lastRerenderMs={lastRerenderMs}
              showDebugMetrics={config.showDebugMetrics}
              onUpdateBubble={handleUpdateBubble}
              onApplyRerender={handleApplyRerender}
            />
          </div>
        </div>
      </main>

      {/* Subtle Floating Toast */}
      {toastMsg && (
        <div className="fixed bottom-5 right-5 z-50 rounded-xl border border-indigo-500/40 bg-slate-900/95 px-4 py-2.5 text-xs font-medium text-slate-100 shadow-2xl backdrop-blur-md">
          {toastMsg}
        </div>
      )}
    </div>
  );
}
