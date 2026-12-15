import React from "react";
import {
  Bug,
  Cpu,
  Globe,
  Languages,
  Loader2,
  ScanSearch,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import type {
  HealthResponse,
  SourceLang,
  TargetLang,
  TranslationConfig,
  TranslatorEngine,
} from "../types";
import { UploadZone } from "./UploadZone";

interface ControlPanelProps {
  health: HealthResponse | null;
  config: TranslationConfig;
  onConfigChange: (patch: Partial<TranslationConfig>) => void;
  previewUrl: string | null;
  fileName: string | null;
  imageDims: { w: number; h: number } | null;
  onFileSelected: (file: File) => void;
  onClearFile: () => void;
  onTranslate: () => void;
  onDetectOnly: () => void;
  isBusy: boolean;
  busyLabel: string;
}

const SOURCE_OPTIONS: { value: SourceLang; label: string; orderHint: string }[] = [
  { value: "auto", label: "Auto Detect (JP / KR / ZH / EN)", orderHint: "Otomatis (RTL/LTR)" },
  { value: "ja", label: "Jepang — Manga", orderHint: "RTL (kanan → kiri)" },
  { value: "ko", label: "Korea — Manhwa", orderHint: "LTR (atas → bawah)" },
  { value: "zh", label: "Mandarin — Manhua", orderHint: "LTR (kiri → kanan)" },
  { value: "en", label: "Inggris — Comic", orderHint: "LTR (kiri → kanan)" },
];

const TARGET_OPTIONS: { value: TargetLang; label: string }[] = [
  { value: "id", label: "Indonesia" },
  { value: "en", label: "Inggris" },
];

export const ControlPanel: React.FC<ControlPanelProps> = ({
  health,
  config,
  onConfigChange,
  previewUrl,
  fileName,
  imageDims,
  onFileSelected,
  onClearFile,
  onTranslate,
  onDetectOnly,
  isBusy,
  busyLabel,
}) => {
  const models = health?.all_models ?? [];
  const canInfer = Boolean(previewUrl) && Boolean(health?.ready_for_inference) && !isBusy;
  const activeOrderHint =
    SOURCE_OPTIONS.find((o) => o.value === config.sourceLang)?.orderHint ?? "";

  return (
    <aside className="flex flex-col gap-5 rounded-2xl border border-slate-800/90 bg-slate-900/70 p-4 shadow-xl backdrop-blur-sm">
      <UploadZone
        previewUrl={previewUrl}
        fileName={fileName}
        imageDims={imageDims}
        onFileSelected={onFileSelected}
        onClear={onClearFile}
        disabled={isBusy}
      />

      <div className="h-px bg-slate-800/80" />

      {/* Language Settings */}
      <section className="space-y-3">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Languages className="h-3.5 w-3.5 text-indigo-400" />
          Pengaturan Bahasa
        </div>

        <div className="grid grid-cols-1 gap-2.5">
          <label className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-300">Bahasa Sumber</span>
              <span className="font-mono text-[10px] text-slate-400">{activeOrderHint}</span>
            </div>
            <select
              value={config.sourceLang}
              onChange={(e) => onConfigChange({ sourceLang: e.target.value as SourceLang })}
              disabled={isBusy}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              {SOURCE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="text-xs text-slate-300">Bahasa Target</span>
            <select
              value={config.targetLang}
              onChange={(e) => onConfigChange({ targetLang: e.target.value as TargetLang })}
              disabled={isBusy}
              className="w-full rounded-lg border border-slate-700/80 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              {TARGET_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </section>

      <div className="h-px bg-slate-800/80" />

      {/* Detector & Model Settings */}
      <section className="space-y-3.5">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <SlidersHorizontal className="h-3.5 w-3.5 text-emerald-400" />
          Model & Detector Settings
        </div>

        {/* Model Selector */}
        <div className="space-y-2">
          <span className="text-xs text-slate-300">Core DL Detector (ManwgaSpeechBubble)</span>
          <div className="space-y-2">
            {models.length === 0 ? (
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs text-slate-400">
                Memuat daftar model...
              </div>
            ) : (
              models.map((m) => {
                const selected = config.modelId === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    disabled={!m.available || isBusy}
                    onClick={() => onConfigChange({ modelId: m.id })}
                    title={m.description}
                    className={`w-full rounded-xl border p-2.5 text-left transition-all ${
                      selected
                        ? "border-indigo-500 bg-indigo-500/12 shadow-sm shadow-indigo-500/10"
                        : m.available
                          ? "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                          : "border-slate-800/60 bg-slate-950/30 opacity-50 cursor-not-allowed"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-100">{m.name}</span>
                      <span
                        className={`rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                          m.available
                            ? selected
                              ? "bg-indigo-500/25 text-indigo-300"
                              : "bg-emerald-500/15 text-emerald-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {m.available ? (m.file_size_mb ? `${m.file_size_mb} MB` : "Siap") : "Belum ada"}
                      </span>
                    </div>
                    {m.metrics?.map50 !== undefined && (
                      <div className="mt-1 flex flex-wrap gap-x-2.5 gap-y-0.5 font-mono text-[10px] text-slate-400">
                        <span>mAP@50: {m.metrics.map50.toFixed(4)}</span>
                        {m.metrics.dark_stress_map50 !== undefined ? (
                          <span>Dark: {m.metrics.dark_stress_map50.toFixed(4)}</span>
                        ) : (
                          m.metrics.map50_95 !== undefined && (
                            <span>50-95: {m.metrics.map50_95.toFixed(4)}</span>
                          )
                        )}
                        {m.metrics.cpu_ms_ref !== undefined && (
                          <span>~{Math.round(m.metrics.cpu_ms_ref)}ms</span>
                        )}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Confidence Threshold */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300">Confidence Threshold</span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs font-semibold text-indigo-300">
              {config.confThreshold.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.15}
            max={0.85}
            step={0.05}
            value={config.confThreshold}
            onChange={(e) => onConfigChange({ confThreshold: parseFloat(e.target.value) })}
            disabled={isBusy}
            className="w-full accent-indigo-500 cursor-pointer"
          />
          <div className="flex justify-between font-mono text-[10px] text-slate-500">
            <span>0.15 (Recall+)</span>
            <span>0.30 (Default)</span>
            <span>0.85 (Strict)</span>
          </div>
        </div>

        {/* Edge Banner Filter Toggle */}
        <label className="flex items-start justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-2.5 cursor-pointer hover:border-slate-700 transition-colors">
          <div className="space-y-0.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Filter Watermark / Edge Banner
            </div>
            <p className="text-[11px] leading-snug text-slate-400">
              Buang banner scanlator & catatan kaki pipih di 4% tepi atas/bawah halaman.
            </p>
          </div>
          <input
            type="checkbox"
            checked={config.filterEdgeBanners}
            onChange={(e) => onConfigChange({ filterEdgeBanners: e.target.checked })}
            disabled={isBusy}
            className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 accent-emerald-500"
          />
        </label>

        {/* Translation Engine */}
        <div className="space-y-1.5">
          <span className="text-xs text-slate-300">Engine Terjemahan</span>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                { id: "google", label: "Online Batch", sub: "Cepat (~250ms)", Icon: Globe },
                { id: "marian_local", label: "MarianMT", sub: "Offline DL", Icon: Cpu },
              ] as { id: TranslatorEngine; label: string; sub: string; Icon: typeof Globe }[]
            ).map(({ id, label, sub, Icon }) => {
              const active = config.translatorEngine === id;
              return (
                <button
                  key={id}
                  type="button"
                  disabled={isBusy}
                  onClick={() => onConfigChange({ translatorEngine: id })}
                  className={`flex flex-col items-start rounded-xl border p-2 text-left transition-all ${
                    active
                      ? "border-indigo-500 bg-indigo-500/15 text-indigo-100"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center gap-1.5 text-xs font-semibold">
                    <Icon className="h-3.5 w-3.5 text-indigo-400" />
                    {label}
                  </div>
                  <span className="mt-0.5 text-[10px] text-slate-400">{sub}</span>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      <div className="h-px bg-slate-800/80" />

      {/* Debug Section */}
      <section className="space-y-2.5">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Bug className="h-3.5 w-3.5 text-amber-400" />
          Debug
        </div>

        <label className="flex items-start justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-2.5 cursor-pointer hover:border-slate-700 transition-colors">
          <div className="space-y-0.5">
            <div className="text-xs font-medium text-slate-200">
              Show Timing &amp; Confidence
            </div>
            <p className="text-[11px] leading-snug text-slate-400">
              Tampilkan waktu per tahap (Detect, OCR, Translate, Inpaint, Render) &amp; skor confidence.
            </p>
          </div>
          <input
            type="checkbox"
            checked={config.showDebugMetrics}
            onChange={(e) => onConfigChange({ showDebugMetrics: e.target.checked })}
            className="mt-0.5 h-4 w-4 rounded border-slate-600 bg-slate-900 accent-amber-400"
          />
        </label>
      </section>

      {/* Action Buttons */}
      <div className="space-y-2 pt-1">
        <button
          type="button"
          onClick={onTranslate}
          disabled={!canInfer}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 transition-all hover:bg-indigo-500 active:scale-[0.99] disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500 disabled:shadow-none"
        >
          {isBusy ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              {busyLabel}
            </>
          ) : (
            <>
              <Sparkles className="h-4 w-4" />
              Translate Page
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onDetectOnly}
          disabled={!canInfer}
          className="flex w-full items-center justify-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900 px-4 py-2.5 text-xs font-semibold text-slate-200 transition-colors hover:border-slate-600 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <ScanSearch className="h-3.5 w-3.5 text-emerald-400" />
          Detect Bubbles Only
        </button>
      </div>
    </aside>
  );
};
