"""Phase 6 Real-World Evaluation Aggregator & Chart Generator.

Reads real experimental outputs from:
  1. benchmark_phase6.py (phase6_e2e_benchmark.csv & phase6_summary.csv)
  2. Manual OOD audit CSV (ood_audit_results.csv)
  3. Real User Testing survey CSV (user_testing_responses.csv)

Produces ready-to-use Markdown summary tables and high-DPI Matplotlib figures
for Technical Report Chapter 8 (Real-World Evaluation). All numbers come strictly
from real input CSV files (Section 21 Experimental Integrity).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LIKERT_ITEMS: List[Tuple[str, str, str]] = [
    ("q01_usability_ease", "Usability", "Q01: Kemudahan antarmuka & mulai pakai"),
    ("q02_usability_controls", "Usability", "Q02: Kemudahan kontrol bahasa/model/overlay"),
    ("q03_workflow_efficiency", "Workflow", "Q03: Efisiensi alur dibanding translate manual"),
    ("q04_workflow_features", "Workflow", "Q04: Manfaat fitur Floating Bar/Auto-Translate/Seam"),
    ("q05_prediction_interp", "Prediction Interpretation", "Q05: Kejelasan Debug Overlay & confidence"),
    ("q06_visual_detection", "Visual Quality", "Q06: Ketepatan deteksi speech bubble"),
    ("q07_visual_inpaint_render", "Visual Quality", "Q07: Kebersihan inpainting & kerapian render"),
    ("q08_translation_clarity", "Usefulness", "Q08: Kejelasan & makna hasil terjemahan"),
    ("q09_practical_usefulness", "Usefulness", "Q09: Manfaat praktis baca komik raw"),
    ("q10_speed_acceptability", "Responsiveness", "Q10: Kesesuaian kecepatan proses (latency)"),
    ("q11_tolerance_limitations", "Practical Suitability", "Q11: Memadai meski ada limitasi minor"),
    ("q12_overall_satisfaction", "User Satisfaction", "Q12: Kepuasan keseluruhan & minat pakai ulang"),
]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if any((v or "").strip() for v in row.values())]


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "nan", "null", "-"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _fmt_mean_sd(vals: List[float], digits: int = 2) -> Tuple[float, float, float, float, float]:
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    med = statistics.median(vals)
    return (
        round(mean, digits),
        round(sd, digits),
        round(med, digits),
        round(min(vals), digits),
        round(max(vals), digits),
    )


def _try_import_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def analyze_benchmark(benchmark_dir: Path, out_dir: Path, md_lines: List[str]) -> None:
    detail_path = benchmark_dir / "phase6_e2e_benchmark.csv"
    if not detail_path.exists():
        md_lines.append(f"> [Skipped] File `{detail_path}` tidak ditemukan.\n")
        return

    rows = _read_csv(detail_path)
    if not rows:
        md_lines.append(f"> [Skipped] File `{detail_path}` kosong.\n")
        return

    by_model: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_model[r["model_id"]].append(r)

    md_lines.append("## 1. End-to-End Computational & OOD Benchmark\n")
    md_lines.append(
        "| Model ID | Device | Pages | Avg Bubbles (Tr/Sk) | Detect (ms) | OCR (ms) | MT (ms) | Inpaint (ms) | Render (ms) | Mean Total (ms) | Median Total (ms) | Peak RAM (MB) | Mean Det Conf | Mean OCR Conf |"
    )
    md_lines.append(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )

    stage_stats: List[Dict[str, Any]] = []
    for model_id, m_rows in by_model.items():
        device = m_rows[0].get("device", "unknown")
        n_pages = len(m_rows)
        avg_bub = statistics.mean(_safe_float(r.get("bubbles_detected")) or 0.0 for r in m_rows)
        tot_tr = sum(int(float(r.get("bubbles_translated") or 0)) for r in m_rows)
        tot_sk = sum(int(float(r.get("bubbles_skipped") or 0)) for r in m_rows)
        det_ms = statistics.mean(_safe_float(r.get("detect_ms")) or 0.0 for r in m_rows)
        ocr_ms = statistics.mean(_safe_float(r.get("ocr_ms")) or 0.0 for r in m_rows)
        mt_ms = statistics.mean(_safe_float(r.get("translate_ms")) or 0.0 for r in m_rows)
        inp_ms = statistics.mean(_safe_float(r.get("inpaint_ms")) or 0.0 for r in m_rows)
        ren_ms = statistics.mean(_safe_float(r.get("render_ms")) or 0.0 for r in m_rows)
        totals = [_safe_float(r.get("total_ms")) or 0.0 for r in m_rows]
        mean_tot = statistics.mean(totals)
        med_tot = statistics.median(totals)
        peak_ram = max(_safe_float(r.get("memory_mb")) or 0.0 for r in m_rows)
        det_confs = [v for r in m_rows if (v := _safe_float(r.get("avg_detect_conf"))) is not None]
        ocr_confs = [v for r in m_rows if (v := _safe_float(r.get("avg_ocr_conf"))) is not None]
        m_det_conf = f"{statistics.mean(det_confs):.4f}" if det_confs else "-"
        m_ocr_conf = f"{statistics.mean(ocr_confs):.4f}" if ocr_confs else "-"

        md_lines.append(
            f"| `{model_id}` | {device} | {n_pages} | {avg_bub:.2f} ({tot_tr}/{tot_sk}) | "
            f"{det_ms:.1f} | {ocr_ms:.1f} | {mt_ms:.1f} | {inp_ms:.1f} | {ren_ms:.1f} | "
            f"**{mean_tot:.1f}** | {med_tot:.1f} | {peak_ram:.1f} | {m_det_conf} | {m_ocr_conf} |"
        )
        stage_stats.append(
            {
                "model_id": model_id,
                "detect_ms": det_ms,
                "ocr_ms": ocr_ms,
                "translate_ms": mt_ms,
                "inpaint_ms": inp_ms,
                "render_ms": ren_ms,
                "total_ms": mean_tot,
            }
        )

    # Stage percentage share table (bottleneck analysis)
    md_lines.append("\n### Proporsi Waktu Komputasi per Tahap (Bottleneck Analysis)\n")
    md_lines.append("| Model ID | Detection (%) | OCR (%) | Translation (%) | Inpainting (%) | Rendering (%) |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for st in stage_stats:
        denom = max(st["detect_ms"] + st["ocr_ms"] + st["translate_ms"] + st["inpaint_ms"] + st["render_ms"], 1e-6)
        md_lines.append(
            f"| `{st['model_id']}` | "
            f"{st['detect_ms'] / denom * 100:.1f}% | "
            f"{st['ocr_ms'] / denom * 100:.1f}% | "
            f"{st['translate_ms'] / denom * 100:.1f}% | "
            f"{st['inpaint_ms'] / denom * 100:.1f}% | "
            f"{st['render_ms'] / denom * 100:.1f}% |"
        )

    # Auto-detect language accuracy if present
    lang_rows = [r for r in rows if r.get("source_lang") == "auto" and "lang_match" in r]
    if lang_rows:
        matches = sum(1 for r in lang_rows if str(r.get("lang_match", "")).lower() == "true")
        md_lines.append(
            f"\n**Auto-Detect Language Accuracy:** {matches}/{len(lang_rows)} halaman ({matches / len(lang_rows) * 100:.1f}%).\n"
        )

    # Per-page detail for primary/first model
    first_model = next(iter(by_model.keys()))
    md_lines.append(f"\n### Detail Per Halaman OOD (`{first_model}`)\n")
    md_lines.append(
        "| Halaman | Resolusi | Bahasa | Bubbles (Det/Tr/Sk) | Det Conf | OCR Conf | Det (ms) | OCR (ms) | MT (ms) | Inp+Ren (ms) | Total (ms) |"
    )
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in by_model[first_model]:
        inp_ren = (_safe_float(r.get("inpaint_ms")) or 0.0) + (_safe_float(r.get("render_ms")) or 0.0)
        md_lines.append(
            f"| `{r['image']}` | {r.get('width', '-')}×{r.get('height', '-')} | "
            f"{r.get('detected_source_lang', r.get('source_lang', '-'))}→{r.get('target_lang', '-')} | "
            f"{r.get('bubbles_detected', 0)}/{r.get('bubbles_translated', 0)}/{r.get('bubbles_skipped', 0)} | "
            f"{r.get('avg_detect_conf') or '-'} | {r.get('avg_ocr_conf') or '-'} | "
            f"{r.get('detect_ms', 0)} | {r.get('ocr_ms', 0)} | {r.get('translate_ms', 0)} | "
            f"{inp_ren:.1f} | **{r.get('total_ms', 0)}** |"
        )
    md_lines.append("")

    # Generate Matplotlib charts
    plt = _try_import_matplotlib()
    if plt is not None and stage_stats:
        # Chart 1: Stacked latency breakdown per model
        fig, ax = plt.subplots(figsize=(9.5, max(3.2, 1.15 * len(stage_stats) + 1.4)))
        labels = [s["model_id"] for s in stage_stats]
        stages = [
            ("Detection (YOLO)", "detect_ms", "#2563eb"),
            ("OCR (MangaOCR/EasyOCR)", "ocr_ms", "#f59e0b"),
            ("Translation (MT)", "translate_ms", "#10b981"),
            ("Inpainting (OpenCV)", "inpaint_ms", "#8b5cf6"),
            ("Rendering (PIL)", "render_ms", "#ec4899"),
        ]
        lefts = [0.0] * len(stage_stats)
        y_pos = list(range(len(stage_stats)))
        for label, key, color in stages:
            vals = [s[key] for s in stage_stats]
            ax.barh(y_pos, vals, left=lefts, label=label, color=color, height=0.52)
            lefts = [l + v for l, v in zip(lefts, vals)]

        for idx, total_val in enumerate(lefts):
            ax.text(total_val + max(lefts) * 0.015, idx, f"{total_val:.0f} ms", va="center", fontsize=9, fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Rata-rata Latency per Halaman (ms)")
        ax.set_title("Phase 6 End-to-End Pipeline Latency Breakdown per Model", pad=12)
        ax.set_xlim(0, max(lefts) * 1.20 if max(lefts) > 0 else 100)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.48, -0.22),
            ncol=3,
            frameon=False,
            fontsize=8.3,
        )
        fig.subplots_adjust(bottom=0.28)
        fig.tight_layout()
        fig.savefig(out_dir / "phase6_latency_breakdown.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        # Chart 2: Per-page total latency comparison
        pages = [r["image"] for r in by_model[first_model]]
        model_ids = list(by_model.keys())
        if len(pages) >= 1 and len(model_ids) >= 1:
            fig, ax = plt.subplots(figsize=(max(8.5, len(pages) * 1.1), 4.6))
            width = 0.78 / len(model_ids)
            x_base = list(range(len(pages)))
            palette = ["#2563eb", "#10b981", "#f59e0b", "#ef4444"]
            for m_idx, m_id in enumerate(model_ids):
                lookup = {r["image"]: (_safe_float(r.get("total_ms")) or 0.0) for r in by_model[m_id]}
                heights = [lookup.get(p, 0.0) for p in pages]
                offsets = [x + (m_idx - (len(model_ids) - 1) / 2) * width for x in x_base]
                ax.bar(offsets, heights, width=width * 0.92, label=m_id, color=palette[m_idx % len(palette)])
            ax.set_xticks(x_base)
            ax.set_xticklabels([Path(p).stem for p in pages], rotation=28, ha="right", fontsize=8)
            ax.set_ylabel("Total End-to-End Latency (ms)")
            ax.set_title("Total End-to-End Processing Time per OOD Comic Page")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / "phase6_per_page_latency.png", dpi=200)
            plt.close(fig)


def analyze_ood_audit(audit_path: Path, md_lines: List[str]) -> None:
    if not audit_path.exists():
        md_lines.append(f"> [Skipped] File OOD audit `{audit_path}` tidak ditemukan.\n")
        return
    rows = _read_csv(audit_path)
    if not rows:
        md_lines.append(f"> [Skipped] File OOD audit `{audit_path}` belum memiliki baris data.\n")
        return

    md_lines.append("## 2. Audit Robustness OOD (Manual Visual Verification)\n")
    tot_gt = sum(int(_safe_float(r.get("actual_bubbles_gt")) or 0) for r in rows)
    tot_tp = sum(int(_safe_float(r.get("true_positives_tp")) or 0) for r in rows)
    tot_fn = sum(int(_safe_float(r.get("missed_bubbles_fn")) or 0) for r in rows)
    tot_fp = sum(int(_safe_float(r.get("false_positives_fp")) or 0) for r in rows)
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    md_lines.append(
        f"- **Total Halaman Diaudit:** {len(rows)} | **Total GT Bubbles:** {tot_gt} | **TP:** {tot_tp} | **FN:** {tot_fn} | **FP:** {tot_fp}"
    )
    md_lines.append(
        f"- **Micro OOD Detection Precision:** `{prec:.4f}` | **Recall:** `{rec:.4f}` | **F1-Score:** `{f1:.4f}`"
    )
    for col, label in [
        ("ocr_quality_1_5", "Mean OCR Quality (1–5)"),
        ("inpaint_quality_1_5", "Mean Inpainting Quality (1–5)"),
        ("render_quality_1_5", "Mean Rendering Quality (1–5)"),
        ("translation_quality_1_5", "Mean Translation Quality (1–5)"),
    ]:
        vals = [v for r in rows if (v := _safe_float(r.get(col))) is not None]
        if vals:
            mean, sd, med, mn, mx = _fmt_mean_sd(vals)
            md_lines.append(f"- **{label}:** `{mean:.2f} ± {sd:.2f}` (Median: {med:.1f}, Min–Max: {mn:.0f}–{mx:.0f})")

    md_lines.append(
        "\n| File | Domain | Tantangan | GT | TP | FN | FP | OCR | Inpaint | Render | Trans | Catatan Failure Mode |"
    )
    md_lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in rows:
        md_lines.append(
            f"| `{r.get('filename', '-')}` | {r.get('domain', '-')} | {r.get('visual_challenge', '-')} | "
            f"{r.get('actual_bubbles_gt', '-')} | {r.get('true_positives_tp', '-')} | "
            f"{r.get('missed_bubbles_fn', '-')} | {r.get('false_positives_fp', '-')} | "
            f"{r.get('ocr_quality_1_5', '-')} | {r.get('inpaint_quality_1_5', '-')} | "
            f"{r.get('render_quality_1_5', '-')} | {r.get('translation_quality_1_5', '-')} | "
            f"{r.get('failure_mode_notes', '-')} |"
        )
    md_lines.append("")


def analyze_user_testing(ut_path: Path, out_dir: Path, md_lines: List[str]) -> None:
    if not ut_path.exists():
        md_lines.append(f"> [Skipped] File User Testing `{ut_path}` tidak ditemukan.\n")
        return
    rows = _read_csv(ut_path)
    if not rows:
        md_lines.append(f"> [Skipped] File User Testing `{ut_path}` belum memiliki baris respons.\n")
        return

    md_lines.append(f"## 3. Hasil User Testing (N = {len(rows)} Responden Nyata)\n")

    # Demographics summary
    for col, title in [
        ("role", "Peran Responden"),
        ("reading_frequency", "Frekuensi Baca Komik"),
        ("interface_tested", "Antarmuka Diuji"),
        ("device_mode", "Mode Perangkat"),
    ]:
        counts = Counter((r.get(col) or "Tidak diisi").strip() for r in rows)
        summary = ", ".join(f"{k}: {v}" for k, v in counts.most_common())
        md_lines.append(f"- **{title}:** {summary}")

    md_lines.append("\n### Skor Kuantitatif per Item Kuesioner (Likert 1–5)\n")
    md_lines.append("| Item | Dimensi Section 17 | Mean | SD | Median | Min–Max | % Setuju (≥4) |")
    md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    dim_scores: Dict[str, List[float]] = defaultdict(list)
    chart_labels: List[str] = []
    chart_means: List[float] = []
    chart_sds: List[float] = []

    for col, dim, label in LIKERT_ITEMS:
        vals = [v for r in rows if (v := _safe_float(r.get(col))) is not None]
        if not vals:
            continue
        mean, sd, med, mn, mx = _fmt_mean_sd(vals)
        agree_pct = sum(1 for v in vals if v >= 4.0) / len(vals) * 100.0
        dim_scores[dim].extend(vals)
        chart_labels.append(label)
        chart_means.append(mean)
        chart_sds.append(sd)
        md_lines.append(
            f"| {label} | {dim} | **{mean:.2f}** | {sd:.2f} | {med:.1f} | {mn:.0f}–{mx:.0f} | {agree_pct:.1f}% |"
        )

    md_lines.append("\n### Ringkasan Skor per Dimensi Section 17\n")
    md_lines.append("| Dimensi Evaluasi | Rata-rata (1–5) | SD |")
    md_lines.append("| :--- | :---: | :---: |")
    all_vals: List[float] = []
    for dim, vals in dim_scores.items():
        all_vals.extend(vals)
        mean, sd, *_ = _fmt_mean_sd(vals)
        md_lines.append(f"| {dim} | **{mean:.2f}** | {sd:.2f} |")
    if all_vals:
        g_mean, g_sd, *_ = _fmt_mean_sd(all_vals)
        md_lines.append(f"| **Overall Average (Seluruh Item)** | **{g_mean:.2f}** | **{g_sd:.2f}** |")

    md_lines.append("\n### Ringkasan Umpan Balik Kualitatif Responden\n")
    for col, heading in [
        ("qual_best_aspect", "Aspek Paling Membantu"),
        ("qual_errors_observed", "Kesalahan / Kegagalan Nyata yang Ditemui"),
        ("qual_practical_limitations", "Keterbatasan Praktis Terbesar"),
        ("qual_suggestions", "Saran Perbaikan Utama"),
    ]:
        md_lines.append(f"**{heading}:**")
        for r in rows:
            txt = (r.get(col) or "").strip()
            if txt:
                md_lines.append(f"- `{r.get('respondent_id', 'R?')}`: {txt}")
        md_lines.append("")

    plt = _try_import_matplotlib()
    if plt is not None and chart_labels:
        fig, ax = plt.subplots(figsize=(9.6, max(4.8, 0.48 * len(chart_labels) + 1.2)))
        y_pos = list(range(len(chart_labels)))
        colors = ["#2563eb" if m >= 4.0 else ("#f59e0b" if m >= 3.0 else "#ef4444") for m in chart_means]
        ax.barh(y_pos, chart_means, xerr=chart_sds, capsize=3, color=colors, alpha=0.9, height=0.6)
        ax.axvline(4.0, color="#16a34a", linestyle="--", linewidth=1.1, label="Target Kepuasan (4.0)")
        for idx, (m, s) in enumerate(zip(chart_means, chart_sds)):
            x_txt = min(5.05, m + s + 0.08)
            ax.text(x_txt, idx, f"{m:.2f} ± {s:.2f}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(chart_labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0.5, 5.55)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlabel("Skor Skala Likert (1 = Sangat Tidak Setuju, 5 = Sangat Setuju)")
        ax.set_title(f"Phase 6 User Testing Summary (N = {len(rows)} Real Respondents)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_dir / "phase6_user_testing_scores.png", dpi=200)
        plt.close(fig)


def analyze_autolang(autolang_dir: Path, md_lines: List[str]) -> None:
    detail_path = autolang_dir / "phase6_e2e_benchmark.csv"
    if not detail_path.exists():
        md_lines.append(f"> [Skipped] File auto-detect `{detail_path}` tidak ditemukan.\n")
        return
    rows = _read_csv(detail_path)
    if not rows:
        return
    matches = sum(1 for r in rows if str(r.get("lang_match", "")).lower() == "true")
    mean_ocr = statistics.mean(_safe_float(r.get("ocr_ms")) or 0.0 for r in rows)
    mean_det = statistics.mean(_safe_float(r.get("detect_ms")) or 0.0 for r in rows)
    mean_tot = statistics.mean(_safe_float(r.get("total_ms")) or 0.0 for r in rows)
    med_tot = statistics.median(_safe_float(r.get("total_ms")) or 0.0 for r in rows)

    md_lines.append("## 1B. Evaluasi Backend Auto-Detect Language (Zero Hint)\n")
    md_lines.append(
        f"- **Model:** `{rows[0].get('model_id', '-')}` | **Akurasi Deteksi Bahasa:** **{matches}/{len(rows)} halaman ({matches / len(rows) * 100:.1f}%)**"
    )
    md_lines.append(
        f"- **Rata-rata Detect:** `{mean_det:.1f} ms` | **Rata-rata OCR (termasuk script probing):** `{mean_ocr:.1f} ms` | **Mean Total:** `{mean_tot:.1f} ms` (Median: `{med_tot:.1f} ms`)\n"
    )
    md_lines.append("| Halaman | Expected | Detected | Cocok? | Bubbles | OCR (ms) | Total (ms) |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        ok = "PASS" if str(r.get("lang_match", "")).lower() == "true" else "MISS"
        md_lines.append(
            f"| `{r['image']}` | `{r.get('expected_lang', '-')}` | `{r.get('detected_source_lang', '-')}` | "
            f"**{ok}** | {r.get('bubbles_detected', 0)} | {r.get('ocr_ms', 0)} | {r.get('total_ms', 0)} |"
        )
    md_lines.append("")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Phase 6 Benchmark, OOD Audit, and User Testing Results")
    parser.add_argument("--benchmark-dir", type=Path, default=None, help="Folder containing phase6_e2e_benchmark.csv")
    parser.add_argument("--autolang-dir", type=Path, default=None, help="Optional folder for --source-lang detect run")
    parser.add_argument("--ood-audit", type=Path, default=None, help="Path to filled ood_audit_results.csv")
    parser.add_argument("--user-testing", type=Path, default=None, help="Path to filled user_testing_responses.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase6_evaluation/summary_outputs"),
        help="Destination folder for Markdown summary & Matplotlib charts.",
    )
    args = parser.parse_args()

    if args.benchmark_dir is None and args.autolang_dir is None and args.ood_audit is None and args.user_testing is None:
        parser.error("Berikan minimal satu input: --benchmark-dir, --autolang-dir, --ood-audit, atau --user-testing.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    md_lines: List[str] = [
        "# Phase 6 Real-World Evaluation Summary (Auto-Generated from Real Data)\n",
    ]

    if args.benchmark_dir is not None:
        analyze_benchmark(args.benchmark_dir, args.output_dir, md_lines)
    if args.autolang_dir is not None:
        analyze_autolang(args.autolang_dir, md_lines)
    if args.ood_audit is not None:
        analyze_ood_audit(args.ood_audit, md_lines)
    if args.user_testing is not None:
        analyze_user_testing(args.user_testing, args.output_dir, md_lines)

    out_md = args.output_dir / "phase6_report_tables.md"
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")
    print(f"[DONE] Markdown tables saved to: {out_md}")
    for png in sorted(args.output_dir.glob("*.png")):
        print(f"[DONE] Chart saved to         : {png}")


if __name__ == "__main__":
    main()
