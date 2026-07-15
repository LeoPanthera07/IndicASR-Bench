"""Design tokens + font management for the PDF report.

Single source of truth is docs/design_system.md — every constant here is a
token from that (approved) spec, light theme (a PDF is a print artifact).
The dashboard consumes the same values as CSS variables; if the spec
changes, both surfaces change together.

Fonts: Inter (UI), JetBrains Mono (data), Noto Sans Devanagari/Gujarati/
Kannada (Indic transcripts) — all SIL-OFL. Static TTFs are fetched once
from the Google Fonts CSS API into the local cache dir and registered with
ReportLab's HarfBuzz shaping enabled (`shapable=True`) so Indic conjuncts
and matras render correctly. Offline / fetch-failure fallback is Helvetica
with a loud warning — layout survives, Indic text won't shape.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

from reportlab.lib.colors import HexColor

from indicasr_bench.log import get_logger

log = get_logger(__name__)

# --- Color tokens (design_system.md sections 3-4, light theme) ---------------------
BG_PAGE = HexColor("#f9f9f7")
BG_SURFACE = HexColor("#fcfcfb")
INK_1 = HexColor("#0b0b0b")
INK_2 = HexColor("#52514e")
INK_3 = HexColor("#898781")
LINE_GRID = HexColor("#e1e0d9")
LINE_BASE = HexColor("#c3c2b7")
GOOD = HexColor("#006300")

MODEL_COLORS: dict[str, HexColor] = {
    "whisper-tiny": HexColor("#86b6ef"),
    "whisper-base": HexColor("#5598e7"),
    "whisper-small": HexColor("#2a78d6"),
    "whisper-medium": HexColor("#1c5cab"),
    "whisper-large-v3": HexColor("#104281"),
    "mms-1b-all": HexColor("#1baf7a"),
    "indicwhisper": HexColor("#eb6834"),
}
# Unmapped models take reserve categorical slots, in config order.
RESERVE_SLOTS = [HexColor(h) for h in ("#eda100", "#4a3aa7", "#e87ba4", "#e34948", "#008300")]

CATEGORY_COLORS: dict[str, HexColor] = {
    # Category palette = reserve slots (never model hues), fixed order.
    "phonetic_confusion": HexColor("#eda100"),
    "insertion_hallucination": HexColor("#4a3aa7"),
    "omission": HexColor("#e87ba4"),
    "transliteration_script": HexColor("#e34948"),
    "word_boundary": HexColor("#008300"),
    "_other": HexColor("#b4b2aa"),
}

# --- Layout tokens ----------------------------------------------------------
MARGIN = 48  # pt — spec §6
SPACE = {1: 4, 2: 8, 3: 12, 4: 16, 5: 24, 6: 32, 7: 48}
RADIUS = 4  # data-mark corner radius


def model_color(model: str, fallback_index: int = 0) -> HexColor:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    return RESERVE_SLOTS[fallback_index % len(RESERVE_SLOTS)]


# --- Fonts ------------------------------------------------------------------

SANS, SANS_BOLD = "IABInter", "IABInter-Bold"
MONO, MONO_BOLD = "IABMono", "IABMono-Bold"
INDIC = {"deva": "IABNotoDeva", "gujr": "IABNotoGujr", "knda": "IABNotoKnda"}

_GF = "https://fonts.googleapis.com/css2?family={family}&text=x"
_FAMILIES = {
    SANS: "Inter:wght@400",
    SANS_BOLD: "Inter:wght@600",
    MONO: "JetBrains+Mono:wght@500",
    MONO_BOLD: "JetBrains+Mono:wght@700",
    INDIC["deva"]: "Noto+Sans+Devanagari:wght@400",
    INDIC["gujr"]: "Noto+Sans+Gujarati:wght@400",
    INDIC["knda"]: "Noto+Sans+Kannada:wght@400",
}

_FALLBACKS = {
    SANS: "Helvetica",
    SANS_BOLD: "Helvetica-Bold",
    MONO: "Courier",
    MONO_BOLD: "Courier-Bold",
    **{v: "Helvetica" for v in INDIC.values()},
}


def _fetch_ttf(family_query: str, dest: Path) -> Path | None:
    """Resolve a static TTF via the Google Fonts CSS API (plain UA -> truetype)."""
    css_url = _GF.format(family=family_query).replace("&text=x", "")
    try:
        req = urllib.request.Request(css_url, headers={"User-Agent": "curl/8"})
        css = urllib.request.urlopen(req, timeout=20).read().decode()
        m = re.search(r"url\((https://fonts\.gstatic\.com/[^)]+\.ttf)\)", css)
        if not m:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(m.group(1), dest)
        return dest
    except Exception as e:
        log.debug("font fetch failed for %s: %s", family_query, e)
        return None


def register_fonts(cache_dir: Path) -> dict[str, str]:
    """Register all report fonts; returns logical-name -> registered-name map.

    Uses cached TTFs when present; downloads once otherwise; falls back to
    built-in PDF fonts (with a warning — Indic text won't shape) offline.
    """
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fonts_dir = cache_dir / "fonts"
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for logical, family in _FAMILIES.items():
        path = fonts_dir / f"{logical}.ttf"
        if not path.exists():
            _fetch_ttf(family, path)
        if path.exists():
            try:
                pdfmetrics.registerFont(TTFont(logical, str(path), shapable=True))
                resolved[logical] = logical
                continue
            except Exception as e:
                log.warning("font %s failed to register: %s", logical, e)
        resolved[logical] = _FALLBACKS[logical]
        missing.append(logical)
    if missing:
        log.warning(
            "using built-in fallback fonts for %s — PDF layout is fine but "
            "Indic text will not shape correctly (offline? retry with network)",
            ", ".join(missing),
        )
    return resolved


def indic_font(language: str, fonts: dict[str, str]) -> str:
    """Script-appropriate registered font for a language code."""
    script = {"hi": "deva", "mr": "deva", "gu": "gujr", "kn": "knda"}.get(language)
    if script is None:
        return fonts[SANS]
    return fonts[INDIC[script]]
