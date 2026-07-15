"""PDF benchmark report (ReportLab), rendering the approved design system.

Charts are drawn directly with ReportLab primitives rather than embedding
matplotlib: the design spec fixes exact colors, hairlines, rounded data
ends, and type — drawing natively applies tokens verbatim instead of
fighting another library's defaults. (Deviation from the spec's
"matplotlib" suggestion — recorded in project_understanding.md §21.)

Chart forms mirror the dashboard spec (§5): sorted horizontal bars for
rankings, dot-and-link plots for strata, 100% stacked bars for error
composition, a mono summary table, and an appendix of worst samples in
properly-shaped Indic fonts.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from indicasr_bench.config import NormalizationConfig
from indicasr_bench.report import styles as st
from indicasr_bench.report.build import build_report
from indicasr_bench.report.schema import BenchmarkReport
from indicasr_bench.runner.checkpoint import load_records

PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 2 * st.MARGIN

LANG_NAMES = {"hi": "Hindi", "gu": "Gujarati", "en": "English", "mr": "Marathi", "kn": "Kannada"}


class _Page:
    """Cursor-based page writer: top-down drawing with automatic page breaks."""

    def __init__(self, canvas: Canvas, fonts: dict[str, str]) -> None:
        self.c = canvas
        self.f = fonts
        self.y = PAGE_H - st.MARGIN
        self._page_no = 1
        self._paint_background()

    def _paint_background(self) -> None:
        self.c.setFillColor(st.BG_PAGE)
        self.c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    def _footer(self) -> None:
        self.c.setFont(self.f[st.MONO], 8)
        self.c.setFillColor(st.INK_3)
        self.c.drawString(st.MARGIN, st.MARGIN - 18, "IndicASR-Bench")
        self.c.drawRightString(PAGE_W - st.MARGIN, st.MARGIN - 18, str(self._page_no))

    def new_page(self) -> None:
        self._footer()
        self.c.showPage()
        self._page_no += 1
        self._paint_background()
        self.y = PAGE_H - st.MARGIN

    def need(self, height: float) -> None:
        if self.y - height < st.MARGIN:
            self.new_page()

    def gap(self, pts: float) -> None:
        self.y -= pts

    def text(self, s: str, font: str, size: float, color, x: float = st.MARGIN,
             leading: float | None = None) -> None:
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        self.c.drawString(x, self.y - size, s)
        self.y -= leading if leading is not None else size * 1.4

    def heading(self, s: str, keep_with: float = 80) -> None:
        # Reserve room for the heading plus the start of its section so a
        # heading never sits orphaned at the bottom of a page.
        self.need(60 + keep_with)
        self.gap(st.SPACE[5])
        self.text(s, self.f[st.SANS_BOLD], 15, st.INK_1, leading=24)

    def caption(self, s: str, max_chars: int = 96) -> None:
        words, line = s.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > max_chars:
                self.text(line, self.f[st.SANS], 9, st.INK_3, leading=13)
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            self.text(line, self.f[st.SANS], 9, st.INK_3, leading=13)


def _rounded_bar(page: _Page, x: float, y: float, w: float, h: float, color) -> None:
    """Bar with the spec's rounded data-end (baseline end square)."""
    c = page.c
    c.setFillColor(color)
    r = min(st.RADIUS, w / 2, h / 2)
    c.roundRect(x, y, w, h, r, stroke=0, fill=1)
    if w > r:  # square off the baseline end
        c.rect(x, y, min(r, w), h, stroke=0, fill=1)


def _cover(page: _Page, report: BenchmarkReport) -> None:
    page.gap(st.SPACE[4])
    page.text("INDICASR-BENCH · BENCHMARK REPORT", page.f[st.MONO], 9, st.INK_3, leading=20)
    page.text("ASR accuracy across Indic languages", page.f[st.SANS_BOLD], 26, st.INK_1,
              leading=36)
    langs = sorted({r.language for r in report.summary})
    models = sorted({r.model for r in report.summary})
    meta = (
        f"run {report.run_id} · {len(models)} models · "
        f"{', '.join(LANG_NAMES.get(lang, lang) for lang in langs)}"
    )
    page.text(meta, page.f[st.MONO], 10, st.INK_2, leading=18)
    page.text(
        f"generated {report.generated_at[:10]} · seed {report.seed} · "
        f"indicasr-bench v{report.indicasr_bench_version} · schema v{report.report_schema_version}",
        page.f[st.MONO], 8, st.INK_3, leading=14,
    )
    page.gap(st.SPACE[2])
    page.c.setStrokeColor(st.LINE_GRID)
    page.c.setLineWidth(1)
    page.c.line(st.MARGIN, page.y, PAGE_W - st.MARGIN, page.y)


def _tiles(page: _Page, report: BenchmarkReport) -> None:
    """Best model per language — the headline, before any chart."""
    langs = sorted({r.language for r in report.summary})
    if not langs:
        return
    page.heading("Best WER by language")
    tile_gap = st.SPACE[3]
    per_row = min(4, len(langs))
    tile_w = (CONTENT_W - tile_gap * (per_row - 1)) / per_row
    tile_h = 78
    rows = [langs[i : i + per_row] for i in range(0, len(langs), per_row)]
    for row in rows:
        page.need(tile_h + tile_gap)
        y_top = page.y
        for i, lang in enumerate(row):
            best = min((r for r in report.summary if r.language == lang), key=lambda r: r.wer)
            x = st.MARGIN + i * (tile_w + tile_gap)
            c = page.c
            c.setFillColor(st.BG_SURFACE)
            c.setStrokeColor(st.LINE_GRID)
            c.roundRect(x, y_top - tile_h, tile_w, tile_h, 8, stroke=1, fill=1)
            c.setFont(page.f[st.MONO], 7.5)
            c.setFillColor(st.INK_3)
            c.drawString(x + 12, y_top - 18, LANG_NAMES.get(lang, lang).upper())
            c.setFont(page.f[st.MONO_BOLD], 24)
            c.setFillColor(st.INK_1)
            c.drawString(x + 12, y_top - 46, f"{best.wer * 100:.1f}%")
            c.setFillColor(st.model_color(best.model))
            c.roundRect(x + 12, y_top - 66, 8, 8, 2, stroke=0, fill=1)
            c.setFont(page.f[st.SANS], 9)
            c.setFillColor(st.INK_2)
            c.drawString(x + 25, y_top - 65, best.model)
        page.y = y_top - tile_h
        page.gap(tile_gap)


def _rankings(page: _Page, report: BenchmarkReport) -> None:
    page.heading("Rankings — WER by language (lower is better)")
    rows = report.summary
    if not rows:
        return
    max_wer = max(r.wer for r in rows) * 100 or 1.0
    label_w, value_w = 110, 44
    bar_area = CONTENT_W - label_w - value_w
    for lang in sorted({r.language for r in rows}):
        lang_rows = sorted((r for r in rows if r.language == lang), key=lambda r: r.wer)
        page.need(24 + len(lang_rows) * 20 + 10)
        page.text(
            f"{LANG_NAMES.get(lang, lang)}  ·  fleurs  ·  n={lang_rows[0].samples}",
            page.f[st.SANS_BOLD], 10, st.INK_1, leading=18,
        )
        for r in lang_rows:
            y = page.y - 14
            page.c.setFont(page.f[st.SANS], 9)
            page.c.setFillColor(st.INK_2)
            page.c.drawRightString(st.MARGIN + label_w - 10, y + 3, r.model)
            page.c.setStrokeColor(st.LINE_BASE)
            page.c.setLineWidth(1.5)
            page.c.line(st.MARGIN + label_w, y - 3, st.MARGIN + label_w, y + 13)
            w = max(2.0, bar_area * (r.wer * 100) / max_wer)
            _rounded_bar(page, st.MARGIN + label_w, y, w, 11, st.model_color(r.model))
            page.c.setFont(page.f[st.MONO], 9)
            page.c.setFillColor(st.INK_1)
            page.c.drawString(st.MARGIN + label_w + w + 6, y + 2, f"{r.wer * 100:.1f}")
            page.y = y - 6
        page.gap(st.SPACE[2])
    page.caption(
        "Bars share one 0-to-max scale across languages. WER above 100% is real: small models "
        "hallucinate and transliterate, inserting more words than the reference contains."
    )


def _summary_table(page: _Page, report: BenchmarkReport) -> None:
    page.heading("Summary — all measurements")
    cols = [("Model", 108, "l"), ("Lang", 40, "l"), ("N", 30, "r"), ("WER %", 52, "r"),
            ("CER %", 52, "r"), ("p50 s", 48, "r"), ("p95 s", 48, "r"), ("RTF", 44, "r")]
    page.need(20 + len(report.summary) * 16)
    x = st.MARGIN
    page.c.setFont(page.f[st.MONO], 8)
    page.c.setFillColor(st.INK_3)
    for name, w, align in cols:
        (page.c.drawString if align == "l" else page.c.drawRightString)(
            x if align == "l" else x + w, page.y - 8, name.upper())
        x += w
    page.y -= 14
    page.c.setStrokeColor(st.LINE_GRID)
    page.c.line(st.MARGIN, page.y, st.MARGIN + sum(w for _, w, _ in cols), page.y)
    page.y -= 4
    for r in sorted(report.summary, key=lambda r: (r.language, r.wer)):
        vals = [r.model, r.language, str(r.samples), f"{r.wer*100:.1f}", f"{r.cer*100:.1f}",
                f"{r.latency_p50_s:.2f}", f"{r.latency_p95_s:.2f}", f"{r.rtf:.3f}"]
        x = st.MARGIN
        page.need(16)
        for (name, w, align), v in zip(cols, vals, strict=True):
            if name == "Model":
                page.c.setFillColor(st.model_color(v))
                page.c.roundRect(x, page.y - 9, 6, 6, 1.5, stroke=0, fill=1)
                page.c.setFont(page.f[st.SANS], 9)
                page.c.setFillColor(st.INK_2)
                page.c.drawString(x + 11, page.y - 9, v)
            else:
                page.c.setFont(page.f[st.MONO], 9)
                page.c.setFillColor(st.INK_1)
                (page.c.drawString if align == "l" else page.c.drawRightString)(
                    x if align == "l" else x + w, page.y - 9, v)
            x += w
        page.y -= 15


def _strata(page: _Page, report: BenchmarkReport) -> None:
    noise = [s for s in report.strata if s.dimension == "noise"]
    if not noise:
        return
    page.heading("Noise robustness — WER by SNR stratum")
    max_wer = max(s.wer for s in noise) * 100 or 1.0
    label_w = 130
    plot_w = CONTENT_W - label_w - 30
    buckets = ["clean", "moderate", "noisy"]
    keys = sorted({(s.language, s.model) for s in noise})
    page.need(len(keys) * 18 + 40)
    for lang, model in keys:
        y = page.y - 12
        page.c.setFont(page.f[st.SANS], 9)
        page.c.setFillColor(st.INK_2)
        page.c.drawRightString(st.MARGIN + label_w - 10, y - 3, f"{model} · {lang}")
        pts = []
        for b in buckets:
            row = next((s for s in noise if (s.language, s.model, s.bucket) == (lang, model, b)), None)
            if row:
                pts.append((b, st.MARGIN + label_w + plot_w * (row.wer * 100) / max_wer, row.samples))
        if len(pts) >= 2:
            page.c.setStrokeColor(st.LINE_BASE)
            page.c.setLineWidth(1.2)
            page.c.line(pts[0][1], y, pts[-1][1], y)
        color = st.model_color(model)
        for b, px, _n in pts:
            if b == "clean":
                page.c.setFillColor(color)
                page.c.circle(px, y, 4, stroke=0, fill=1)
            else:
                page.c.setFillColor(st.BG_PAGE)
                page.c.setStrokeColor(color)
                page.c.setLineWidth(1.5)
                page.c.circle(px, y, 4, stroke=1, fill=1)
        page.y = y - 8
    page.gap(st.SPACE[2])
    page.caption(
        "Filled dot = clean speech, ring = moderate SNR, per our energy-based estimate. "
        "The line between dots is the robustness reading: short = stable under noise. "
        "Buckets with very few clips swing widely — sample counts are in report.json."
    )


def _errors(page: _Page, report: BenchmarkReport) -> None:
    if not report.errors:
        return
    page.heading("Error composition — classified by the local LLM")
    # Fixed category order by global frequency (spec: never reshuffles).
    totals: dict[str, int] = {}
    for eb in report.errors:
        for cat, n in eb.categories.items():
            totals[cat] = totals.get(cat, 0) + n
    ordered = [c for c in sorted(totals, key=lambda c: -totals[c]) if c in st.CATEGORY_COLORS][:5]
    label_w = 130
    bar_w = CONTENT_W - label_w
    for eb in sorted(report.errors, key=lambda e: (e.language, e.model)):
        if not eb.total_spans:
            continue
        page.need(22)
        y = page.y - 14
        page.c.setFont(page.f[st.SANS], 9)
        page.c.setFillColor(st.INK_2)
        page.c.drawRightString(st.MARGIN + label_w - 10, y + 2, f"{eb.model} · {eb.language}")
        x = st.MARGIN + label_w
        other = eb.total_spans - sum(eb.categories.get(c, 0) for c in ordered)
        segments = [(c, eb.categories.get(c, 0)) for c in ordered] + [("_other", other)]
        for cat, n in segments:
            if n <= 0:
                continue
            w = bar_w * n / eb.total_spans - 1.5  # 1.5pt surface gap between fills
            if w <= 0:
                continue
            page.c.setFillColor(st.CATEGORY_COLORS[cat])
            page.c.roundRect(x, y, w, 10, 2, stroke=0, fill=1)
            x += w + 1.5
        page.y = y - 6
    page.gap(st.SPACE[2])
    # Legend
    page.need(30)
    x = st.MARGIN
    page.c.setFont(page.f[st.SANS], 8)
    for cat in [*ordered, "_other"]:
        label = "other (rolled up)" if cat == "_other" else cat.replace("_", " ")
        page.c.setFillColor(st.CATEGORY_COLORS[cat])
        page.c.roundRect(x, page.y - 9, 7, 7, 1.5, stroke=0, fill=1)
        page.c.setFillColor(st.INK_2)
        page.c.drawString(x + 11, page.y - 8, label)
        x += 20 + page.c.stringWidth(label, page.f[st.SANS], 8)
    page.y -= 20
    page.caption(
        "100% composition per model x language; category colors come from the palette's "
        "reserve slots so they never impersonate a model. Classified by qwen2.5:3b via "
        "Ollama against jiwer alignment spans."
    )


def _appendix(page: _Page, run_dir: Path, fonts: dict[str, str]) -> None:
    records = load_records(run_dir)
    if not records:
        return
    page.new_page()
    page.text("APPENDIX · HARDEST SAMPLES", page.f[st.MONO], 9, st.INK_3, leading=18)
    by_lang: dict[str, list[dict]] = {}
    for r in records:
        by_lang.setdefault(r["language"], []).append(r)
    for lang in sorted(by_lang):
        worst = sorted(by_lang[lang], key=lambda r: -r["wer"])[:2]
        page.need(40 + len(worst) * 64)
        page.text(LANG_NAMES.get(lang, lang), page.f[st.SANS_BOLD], 11, st.INK_1, leading=20)
        for r in worst:
            page.need(64)
            page.text(
                f"{r['model']} · WER {r['wer']*100:.0f}% · {r['sample_id']}",
                page.f[st.MONO], 7.5, st.INK_3, leading=12,
            )
            indic = st.indic_font(lang, fonts)
            for tag, key in (("REF", "reference"), ("HYP", "hypothesis")):
                text = (r[key] or "—").replace("\n", " ")
                if len(text) > 110:
                    text = text[:110] + "…"
                page.c.setFont(page.f[st.MONO], 7)
                page.c.setFillColor(st.INK_3)
                page.c.drawString(st.MARGIN, page.y - 9, tag)
                page.c.setFont(indic, 9.5)
                page.c.setFillColor(st.INK_2 if tag == "REF" else st.INK_1)
                page.c.drawString(st.MARGIN + 28, page.y - 10, text)
                page.y -= 15
            page.gap(st.SPACE[2])
        page.gap(st.SPACE[2])


def build_pdf(
    run_dir: Path,
    cache_dir: Path,
    norm_cfg: NormalizationConfig | None = None,
) -> Path:
    """Render report.pdf for a run directory; returns the output path."""
    report = build_report(run_dir, norm_cfg)
    fonts = st.register_fonts(cache_dir)
    out = run_dir / "report.pdf"
    canvas = Canvas(str(out), pagesize=A4)
    canvas.setTitle(f"IndicASR-Bench — {report.run_id}")
    page = _Page(canvas, fonts)

    _cover(page, report)
    _tiles(page, report)
    _rankings(page, report)
    _summary_table(page, report)
    _strata(page, report)
    _errors(page, report)
    _appendix(page, run_dir, fonts)

    page._footer()
    canvas.save()
    return out
