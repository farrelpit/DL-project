import React, { useState } from "react";
import { ChevronDown, ChevronRight, Loader2, MessageSquareText, Moon, RefreshCw, Sun } from "lucide-react";
import type { BubbleResult } from "../types";

interface BubbleInspectorProps {
  bubbles: BubbleResult[];
  canRerender: boolean;
  isDirty: boolean;
  isRerendering: boolean;
  lastRerenderMs: number | null;
  showDebugMetrics?: boolean;
  onUpdateBubble: (id: number, patch: Partial<BubbleResult>) => void;
  onApplyRerender: () => void;
}

export const BubbleInspector: React.FC<BubbleInspectorProps> = ({
  bubbles,
  canRerender,
  isDirty,
  isRerendering,
  lastRerenderMs,
  showDebugMetrics = false,
  onUpdateBubble,
  onApplyRerender,
}) => {
  const [expanded, setExpanded] = useState(true);

  return (
    <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-slate-900/70">
      {/* Collapsible Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-3">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-2 text-left"
        >
          {expanded ? (
            <ChevronDown className="h-4 w-4 text-slate-400" />
          ) : (
            <ChevronRight className="h-4 w-4 text-slate-400" />
          )}
          <MessageSquareText className="h-4 w-4 text-indigo-400" />
          <span className="text-sm font-semibold text-slate-100">Bubble Inspector</span>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
            {bubbles.length}
          </span>
          {lastRerenderMs !== null && (
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
              Re-rendered in {lastRerenderMs.toFixed(1)} ms
            </span>
          )}
        </button>

        {canRerender && bubbles.length > 0 && (
          <button
            type="button"
            disabled={isRerendering}
            onClick={onApplyRerender}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-all ${
              isDirty
                ? "bg-indigo-600 text-white shadow-md shadow-indigo-600/30 hover:bg-indigo-500"
                : "border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
            } disabled:opacity-50`}
          >
            {isRerendering ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Apply &amp; Re-Render
          </button>
        )}
      </div>

      {/* Collapsible Body */}
      {expanded && (
        <div className="max-h-[380px] overflow-y-auto p-3">
          {bubbles.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              Belum ada bubble yang terdeteksi. Jalankan <strong>Translate Page</strong> atau{" "}
              <strong>Detect Bubbles Only</strong> untuk memeriksa setiap bubble.
            </p>
          ) : (
            <div className="space-y-2.5">
              {bubbles.map((b) => (
                <div
                  key={b.id}
                  className={`rounded-xl border p-3 transition-colors ${
                    b.skipped
                      ? "border-amber-500/30 bg-amber-950/15"
                      : "border-slate-800 bg-slate-950/65"
                  }`}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="inline-flex h-6 min-w-[28px] items-center justify-center rounded-md bg-indigo-500/20 px-1.5 font-mono text-xs font-bold text-indigo-300">
                        #{b.id}
                      </span>
                      {showDebugMetrics && (
                        <>
                          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300">
                            Det {(b.confidence * 100).toFixed(0)}%
                          </span>
                          {b.ocr_confidence !== undefined && b.ocr_confidence !== null && (
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-sky-300">
                              OCR {(b.ocr_confidence * 100).toFixed(0)}%
                            </span>
                          )}
                        </>
                      )}
                      <span
                        className="inline-flex items-center gap-1 rounded bg-slate-800/80 px-1.5 py-0.5 text-[10px] text-slate-300"
                        title={`RGB(${b.bg_color.join(", ")})`}
                      >
                        {b.is_dark_bubble ? (
                          <>
                            <Moon className="h-3 w-3 text-indigo-300" /> Dark
                          </>
                        ) : (
                          <>
                            <Sun className="h-3 w-3 text-amber-300" /> Light
                          </>
                        )}
                      </span>
                      {b.font_size_used && (
                        <span className="font-mono text-[10px] text-slate-400">
                          {b.font_size_used}px
                        </span>
                      )}
                      {b.skipped && (
                        <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                          Skipped ({b.skip_reason ?? "manual"})
                        </span>
                      )}
                    </div>

                    {canRerender && (
                      <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={!b.skipped}
                          onChange={(e) =>
                            onUpdateBubble(b.id, {
                              skipped: !e.target.checked,
                              skip_reason: e.target.checked ? null : "manual",
                            })
                          }
                          className="h-3.5 w-3.5 rounded accent-indigo-500"
                        />
                        Render
                      </label>
                    )}
                  </div>

                  <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
                    <div>
                      <span className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                        OCR Asli
                      </span>
                      <div className="mt-1 min-h-[38px] rounded-lg border border-slate-800/80 bg-slate-900/70 px-2.5 py-1.5 text-xs text-slate-300 break-words">
                        {b.ocr_text ? b.ocr_text : <span className="italic text-slate-500">— kosong —</span>}
                      </div>
                    </div>

                    <div>
                      <span className="block text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                        Terjemahan (Quick Edit)
                      </span>
                      <textarea
                        rows={2}
                        value={b.translated_text}
                        disabled={!canRerender}
                        onChange={(e) =>
                          onUpdateBubble(b.id, {
                            translated_text: e.target.value,
                            skipped: e.target.value.trim() ? false : b.skipped,
                          })
                        }
                        placeholder={canRerender ? "Edit teks lalu klik Apply & Re-Render..." : "Jalankan Translate Page"}
                        className="mt-1 w-full resize-none rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:opacity-50"
                      />
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
