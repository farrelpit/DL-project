import React, { useRef, useState } from "react";
import { ClipboardPaste, ImagePlus, Trash2, UploadCloud } from "lucide-react";

interface UploadZoneProps {
  previewUrl: string | null;
  fileName: string | null;
  imageDims: { w: number; h: number } | null;
  onFileSelected: (file: File) => void;
  onClear: () => void;
  disabled?: boolean;
}

export const UploadZone: React.FC<UploadZoneProps> = ({
  previewUrl,
  fileName,
  imageDims,
  onFileSelected,
  onClear,
  disabled = false,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0 || disabled) return;
    const file = files[0];
    if (file.type.startsWith("image/")) {
      onFileSelected(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Input Halaman Komik
        </span>
        <span className="inline-flex items-center gap-1 rounded bg-slate-800/80 px-1.5 py-0.5 text-[11px] text-slate-300 border border-slate-700/70">
          <ClipboardPaste className="h-3 w-3 text-indigo-400" />
          Ctrl+V aktif
        </span>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
        disabled={disabled}
      />

      {!previewUrl ? (
        <div
          role="button"
          tabIndex={0}
          onClick={() => !disabled && inputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !disabled) {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            if (!disabled) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`group flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-7 text-center transition-all cursor-pointer ${
            isDragging
              ? "border-indigo-400 bg-indigo-500/10"
              : "border-slate-700/80 bg-slate-900/60 hover:border-indigo-500/70 hover:bg-slate-900"
          } ${disabled ? "opacity-50 pointer-events-none" : ""}`}
        >
          <div className="mb-3 rounded-full bg-indigo-500/15 p-3 text-indigo-400 group-hover:scale-105 transition-transform">
            <UploadCloud className="h-6 w-6" />
          </div>
          <p className="text-sm font-medium text-slate-200">
            Drop gambar komik atau klik pilih file
          </p>
          <p className="mt-1 text-xs text-slate-400">
            PNG, JPG, WEBP • atau langsung tekan <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-200 border border-slate-700">Ctrl+V</kbd>
          </p>
        </div>
      ) : (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!disabled) setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`relative rounded-xl border p-2.5 transition-colors ${
            isDragging
              ? "border-indigo-400 bg-indigo-500/10"
              : "border-slate-800 bg-slate-900/80"
          }`}
        >
          <div className="flex items-center gap-3">
            <img
              src={previewUrl}
              alt="Preview input"
              className="h-14 w-14 flex-shrink-0 rounded-lg object-cover border border-slate-700/80 bg-slate-950"
            />
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium text-slate-200" title={fileName ?? ""}>
                {fileName ?? "clipboard_image.png"}
              </p>
              {imageDims && (
                <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                  {imageDims.w} × {imageDims.h} px
                </p>
              )}
              <div className="mt-1.5 flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => inputRef.current?.click()}
                  disabled={disabled}
                  className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-200 hover:bg-slate-700 transition-colors"
                >
                  <ImagePlus className="h-3 w-3" />
                  Ganti
                </button>
                <button
                  type="button"
                  onClick={onClear}
                  disabled={disabled}
                  className="inline-flex items-center gap-1 rounded-md bg-slate-800/70 px-2 py-0.5 text-[11px] font-medium text-rose-300 hover:bg-rose-950/60 transition-colors"
                >
                  <Trash2 className="h-3 w-3" />
                  Hapus
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
