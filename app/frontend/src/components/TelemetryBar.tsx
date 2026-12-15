import React from "react";
import { Activity, Cpu, Layers, Timer } from "lucide-react";
import type { TelemetryData } from "../types";

interface TelemetryBarProps {
  telemetry: TelemetryData | null;
  detectOnlyMeta?: {
    detect_ms: number;
    bubbles: number;
    filtered_nested: number;
    filtered_edge: number;
    model_used: string;
    device: string;
    avg_detect_conf?: number | null;
    min_detect_conf?: number | null;
  } | null;
}

const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)} ms`);
const fmtPct = (v?: number | null) => (v !== undefined && v !== null ? `${(v * 100).toFixed(0)}%` : "N/A");

export const TelemetryBar: React.FC<TelemetryBarProps> = ({ telemetry, detectOnlyMeta }) => {
  if (!telemetry && !detectOnlyMeta) {
    return (
      <div className="flex items-center justify-between rounded-xl border border-slate-800/80 bg-slate-900/50 px-4 py-2.5 text-xs text-slate-400">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-slate-500" />
          <span>Telemetri real-time per tahap akan muncul setelah inferensi dijalankan.</span>
        </div>
        <span className="font-mono text-[11px] text-slate-500">Phase 6 Ready</span>
      </div>
    );
  }

  if (!telemetry && detectOnlyMeta) {
    return (
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 rounded-xl border border-slate-800 bg-slate-900/75 p-3">
        <div className="rounded-lg bg-slate-950/70 px-3 py-2 border border-slate-800/80">
          <p className="text-[10px] uppercase tracking-wider text-slate-400">Detect Only</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-emerald-400">
            {fmtMs(detectOnlyMeta.detect_ms)}
          </p>
        </div>
        <div className="rounded-lg bg-slate-950/70 px-3 py-2 border border-slate-800/80">
          <p className="text-[10px] uppercase tracking-wider text-slate-400">Bubbles Detected</p>
          <p className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {detectOnlyMeta.bubbles}
          </p>
        </div>
        <div className="rounded-lg bg-slate-950/70 px-3 py-2 border border-slate-800/80">
          <p className="text-[10px] uppercase tracking-wider text-slate-400">Detect Conf</p>
          <p className="mt-0.5 font-mono text-xs font-semibold text-emerald-300">
            avg {fmtPct(detectOnlyMeta.avg_detect_conf)}
            {detectOnlyMeta.min_detect_conf != null && (
              <span className="text-slate-400"> (min {fmtPct(detectOnlyMeta.min_detect_conf)})</span>
            )}
          </p>
        </div>
        <div className="rounded-lg bg-slate-950/70 px-3 py-2 border border-slate-800/80">
          <p className="text-[10px] uppercase tracking-wider text-slate-400">Model / Device</p>
          <p className="mt-0.5 font-mono text-xs font-medium text-indigo-300">
            {detectOnlyMeta.model_used} ({detectOnlyMeta.device.toUpperCase()})
          </p>
        </div>
      </div>
    );
  }

  const t = telemetry!;
  const stages = [
    { label: "Detect", ms: t.detect_ms, color: "text-emerald-400", bar: "bg-emerald-500" },
    { label: "OCR", ms: t.ocr_ms, color: "text-sky-400", bar: "bg-sky-500" },
    { label: "Translate", ms: t.translate_ms, color: "text-violet-400", bar: "bg-violet-500" },
    { label: "Inpaint", ms: t.inpaint_ms, color: "text-amber-400", bar: "bg-amber-500" },
    { label: "Render", ms: t.render_ms, color: "text-pink-400", bar: "bg-pink-500" },
  ];
  const stageSum = Math.max(1, stages.reduce((acc, s) => acc + s.ms, 0));
  const slowestStage = stages.reduce((best, s) => (s.ms > best.ms ? s : best), stages[0]);

  return (
    <div className="space-y-2.5 rounded-2xl border border-slate-800/90 bg-slate-900/75 p-3.5">
      {/* Stage Cards */}
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
        {stages.map((s) => {
          const sharePct = Math.round((s.ms / stageSum) * 100);
          const isSlowest = s.label === slowestStage.label && s.ms > 0;
          return (
            <div
              key={s.label}
              className={`rounded-xl border px-2.5 py-2 ${
                isSlowest
                  ? "border-amber-500/45 bg-amber-500/10"
                  : "border-slate-800/80 bg-slate-950/70"
              }`}
            >
              <div className="flex items-center justify-between gap-1 text-[10px] font-medium uppercase tracking-wider text-slate-400">
                <span>{s.label}</span>
                <span className={isSlowest ? "font-mono text-amber-300" : "font-mono text-slate-500"}>
                  {sharePct}%
                </span>
              </div>
              <p className={`mt-0.5 font-mono text-sm font-semibold ${s.color}`}>{fmtMs(s.ms)}</p>
            </div>
          );
        })}
        <div className="rounded-xl border border-indigo-500/40 bg-indigo-500/10 px-2.5 py-2">
          <div className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
            <Timer className="h-3 w-3" />
            Total
          </div>
          <p className="mt-0.5 font-mono text-sm font-bold text-white">{fmtMs(t.total_ms)}</p>
        </div>
      </div>

      {/* Stacked Proportional Bar */}
      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        {stages.map((s) => (
          <div
            key={s.label}
            className={`${s.bar} transition-all`}
            style={{ width: `${Math.max(1.5, (s.ms / stageSum) * 100)}%` }}
            title={`${s.label}: ${fmtMs(s.ms)}`}
          />
        ))}
      </div>

      {/* Compact Metadata Footer */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1 text-slate-200">
            <Layers className="h-3.5 w-3.5 text-emerald-400" />
            <strong>{t.bubbles_translated}</strong>/{t.bubbles_detected} bubbles diterjemahkan
            {t.bubbles_skipped > 0 && (
              <span className="text-amber-400"> ({t.bubbles_skipped} skipped)</span>
            )}
          </span>
          {(t.bubbles_filtered_nested > 0 || t.bubbles_filtered_edge > 0) && (
            <span className="font-mono text-amber-300/90">
              FP filtered: {t.bubbles_filtered_nested} nested, {t.bubbles_filtered_edge} edge
            </span>
          )}
          {t.detected_source_lang && (
            <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-indigo-300">
              Lang: {t.detected_source_lang}
            </span>
          )}
          {t.cache_hits > 0 && (
            <span className="font-mono text-violet-300">Cache hits: {t.cache_hits}</span>
          )}
          <span className="rounded bg-emerald-500/12 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
            Det Conf: {fmtPct(t.avg_detect_conf)}
            {t.min_detect_conf != null && ` (min ${fmtPct(t.min_detect_conf)})`}
          </span>
          <span className="rounded bg-sky-500/12 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
            OCR Conf: {fmtPct(t.avg_ocr_conf)}
            {t.min_ocr_conf != null && ` (min ${fmtPct(t.min_ocr_conf)})`}
          </span>
        </div>
        <div className="flex items-center gap-3 font-mono text-[11px]">
          <span className="inline-flex items-center gap-1">
            <Cpu className="h-3.5 w-3.5 text-indigo-400" />
            {t.model_used} • {t.device.toUpperCase()}
          </span>
          <span>RAM {t.memory_mb.toFixed(0)} MB</span>
          <span>
            {t.image_width}×{t.image_height}
          </span>
        </div>
      </div>
    </div>
  );
};
