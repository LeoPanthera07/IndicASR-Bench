"""Text normalization for WER/CER on Indic scripts.

Normalization choices materially change WER — the decisions here are
deliberate and documented (see docs/project_understanding.md for the full
rationale). Summary:

* **Unicode NFC**: the same Devanagari syllable can be encoded as a
  precomposed codepoint or as base + combining sign (e.g. क़ = U+0958 vs
  क + nukta U+0915 U+093C). NFC canonicalizes both to one form so a model
  is never penalized for emitting a canonically-equivalent byte sequence.

* **Zero-width character stripping**: ZWJ/ZWNJ (U+200D/U+200C) alter glyph
  shaping but not pronunciation. References and hypotheses use them
  inconsistently (Common Voice sentences often contain ZWNJ; ASR output
  almost never does), so keeping them inflates WER with visually-identical
  "errors". Also strips ZWSP (U+200B), BOM (U+FEFF), and soft hyphen.

* **Punctuation removal by Unicode category P***: covers Latin punctuation
  and the Devanagari danda । (U+0964) / double danda ॥ (U+0965), which are
  category Po, plus Gujarati/Kannada shared punctuation. ASR models are not
  punctuation-consistent, and ASR benchmarks conventionally score lexical
  content only.

* **Lowercasing**: only affects cased scripts (Latin/English); Brahmic
  scripts have no case, so this is a no-op for Indic text.

* **Digits are left as-is**: mapping "2" <-> "दो" (spoken-form
  normalization) requires a language-specific inverse-text-normalization
  system; doing it half-way is worse than not doing it. Documented tradeoff.
"""

from __future__ import annotations

import re
import unicodedata

from indicasr_bench.config import NormalizationConfig

# Zero-width / invisible formatting characters that affect rendering, not speech.
_ZERO_WIDTH = dict.fromkeys(
    (
        0x200B,  # ZERO WIDTH SPACE
        0x200C,  # ZERO WIDTH NON-JOINER
        0x200D,  # ZERO WIDTH JOINER
        0x00AD,  # SOFT HYPHEN
        0xFEFF,  # ZERO WIDTH NO-BREAK SPACE / BOM
    )
)

_WHITESPACE_RE = re.compile(r"\s+")


def _strip_punctuation(text: str) -> str:
    # Replace with a space (not empty string) so "word।word" doesn't fuse
    # into one token; the whitespace collapse pass cleans up the extras.
    return "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)


def normalize_text(text: str, cfg: NormalizationConfig | None = None) -> str:
    """Normalize a reference or hypothesis string prior to WER/CER scoring.

    Deterministic, language-agnostic (correct for Devanagari, Gujarati,
    Kannada, and Latin scripts). Both reference and hypothesis MUST go
    through this same function — asymmetric normalization biases the metric.
    """
    cfg = cfg or NormalizationConfig()
    text = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.remove_zero_width:
        text = text.translate(_ZERO_WIDTH)
    if cfg.remove_punctuation:
        text = _strip_punctuation(text)
    if cfg.lowercase:
        text = text.lower()
    if cfg.collapse_whitespace:
        text = _WHITESPACE_RE.sub(" ", text).strip()
    return text
