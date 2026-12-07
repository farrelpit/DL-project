import React, { useCallback, useRef, useState } from "react";
import {
  Check,
  Columns2,
  Copy,
  Download,
  Eraser,
  Eye,
  Image as ImageIcon,
  Layers,
  MoveHorizontal,
} from "lucide-react";
import type { ViewMode } from "../types";

interface CompareCanvasProps {
  originalUrl: string | null;
  translatedB64: string | null;
  debugB64: string | null;
  inpaintedB64: string | null;
  viewMode: ViewMode;
  onViewModeChange: (mode: ViewMode) => void;
  fileName: string | null;
  isBusy: boolean;
}

const VIEW_TABS: { id: ViewMode; label: string; Icon: typeof Columns2 }[] = [
  { id: "compare", label: "Compare Slider", Icon: Columns2 },
  { id: "translated", label: "Translated", Icon: Eye },
  { id: "debug", label: "Debug Overlay", Icon: Layers },
  { id: "inpainted", label: "Clean Inpainted", Icon: Eraser },
];

export const CompareCanvas: React.FC<CompareCanvasProps> = ({
  originalUrl,
  translatedB64,
  debugB64,
  inpaintedB64,
  viewMode,
  onViewModeChange,
  fileName,
  isBusy,
}) => {
  const [sliderPos, setSliderPos] = useState<number>(50);
  const [copied, setCopied] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const updateSliderFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSliderPos(Math.max(0, Math.min(100, pct)));
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateSliderFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateSliderFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const activeExportSrc = (() => {
    if (viewMode === "debug" && debugB64) return debugB64;
    if (viewMode === "inpainted" && inpaintedB64) return inpaintedB64;
    return translatedB64 ?? debugB64 ?? inpaintedB64 ?? null;
  })();

  const handleDownload = () => {
    if (!activeExportSrc) return;
    const baseName = (fileName ?? "comic_page").replace(/\.[^.]+$/, "");
    const suffix = viewMode === "debug" ? "debug" : viewMode === "inpainted" ? "inpainted" : "translated";
    const link = document.createElement("a");
    link.href = activeExportSrc;
    link.download = `${baseName}_${suffix}.png`;
    link.click();
  };

  const handleCopyResult = async () => {
    if (!activeExportSrc) return;
    try {
      const res = await fetch(activeExportSrc);
      const blob = await res.blob();
      await navigator.clipboard.write([new ClipboardItem({ [blob.type || "image/png"]: blob })]);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback: download if ClipboardItem isn't supported in browser context
      handleDownload();
    }
  };

  const tabDisabled = (id: ViewMode): boolean => {
    if (id === "compare" || id === "translated") return !translatedB64;
    if (id === "debug") return !debugB64;
    if (id === "inpainted") return !inpaintedB64;
    return false;
  };

  return (
    <div className="flex flex-col overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/60 shadow-xl">
      {/* Toolbar: View Mode Tabs + Export Actions */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 bg-slate-900/90 px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-1">
          {VIEW_TABS.map(({ id, label, Icon }) => {
            const disabled = tabDisabled(id);
            const active = viewMode === id && !disabled;
            return (
              <button
                key={id}
                type="button"
                disabled={disabled}
                onClick={() => onViewModeChange(id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition-all ${
                  active
                    ? "bg-indigo-600 text-white shadow-sm shadow-indigo-600/30"
                    : disabled
                      ? "text-slate-600 cursor-not-allowed"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!activeExportSrc}
            onClick={handleCopyResult}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? "Tersalin!" : "Copy Result"}
          </button>
          <button
            type="button"
            disabled={!activeExportSrc}
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:bg-slate-800 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            Download PNG
          </button>
        </div>
      </div>

      {/* Main Canvas Stage */}
      <div className="checkerboard-bg relative flex min-h-[460px] max-h-[76vh] items-center justify-center overflow-auto p-4">
        {!originalUrl ? (
          <div className="flex flex-col items-center justify-center text-center max-w-md py-12">
            <div className="mb-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-4 text-slate-500">
              <ImageIcon className="h-10 w-10" />
            </div>
            <h3 className="text-base font-semibold text-slate-200">
              Belum ada halaman komik yang dimuat
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
              Unggah gambar dari panel kiri, tekan <strong className="text-slate-200">Ctrl+V</strong> untuk
              menempel screenshot langsung, atau pilih salah satu dari{" "}
              <strong className="text-indigo-300">3 Sampel Galeri</strong> di header atas.
            </p>
          </div>
        ) : viewMode === "compare" && translatedB64 ? (
          <div
            ref={containerRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            className="relative inline-block max-w-full select-none touch-none overflow-hidden rounded-xl border border-slate-700/80 shadow-2xl cursor-ew-resize"
          >
            {/* Base Layer: Translated (After) */}
            <img
              src={translatedB64}
              alt="Translated comic page"
              draggable={false}
              className="block max-h-[68vh] w-auto max-w-full object-contain"
            />

            {/* Clipped Overlay Layer: Original (Before) */}
            <div
              className="absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
            >
              <img
                src={originalUrl}
                alt="Original comic page"
                draggable={false}
                className="block h-full w-full object-contain"
              />
            </div>

            {/* Vertical Divider & Handle */}
            <div
              className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white/90 shadow-[0_0_12px_rgba(0,0,0,0.8)]"
              style={{ left: `${sliderPos}%` }}
            >
              <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full border-2 border-white bg-indigo-600 text-white shadow-lg">
                <MoveHorizontal className="h-4 w-4" />
              </div>
            </div>

            {/* Corner Labels */}
            <span className="pointer-events-none absolute left-3 top-3 rounded-md bg-slate-950/80 px-2 py-1 text-[11px] font-semibold uppercase tracking-wide text-slate-200 backdrop-blur-sm border border-slate-700/70">
              Before (Original)
            </span>
            <span className="pointer-events-none absolute right-3 top-3 rounded-md bg-indigo-600/90 px-2 py-1 text-[11px] font-semibold uppercase tracking-wide text-white backdrop-blur-sm border border-indigo-400/50">
              After (Translated)
            </span>
          </div>
        ) : (
          <div className="relative inline-block max-w-full overflow-hidden rounded-xl border border-slate-700/80 shadow-2xl">
            <img
              src={
                viewMode === "translated" && translatedB64
                  ? translatedB64
                  : viewMode === "debug" && debugB64
                    ? debugB64
                    : viewMode === "inpainted" && inpaintedB64
                      ? inpaintedB64
                      : originalUrl
              }
              alt="Comic preview"
              className="block max-h-[68vh] w-auto max-w-full object-contain"
            />
            {!translatedB64 && !debugB64 && (
              <span className="absolute left-3 top-3 rounded-md bg-slate-950/80 px-2.5 py-1 text-[11px] font-medium text-slate-200 border border-slate-700/70">
                Original Preview — klik Translate Page atau Detect Bubbles Only
              </span>
            )}
          </div>
        )}

        {isBusy && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-950/55 backdrop-blur-[2px]">
            <div className="flex flex-col items-center gap-2 rounded-2xl border border-indigo-500/40 bg-slate-900/95 px-6 py-4 shadow-2xl">
              <div className="h-6 w-6 animate-spin rounded-full border-2 border-indigo-500 border-t-transparent" />
              <p className="text-xs font-medium text-slate-200">
                Menjalankan pipeline Deep Learning...
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
