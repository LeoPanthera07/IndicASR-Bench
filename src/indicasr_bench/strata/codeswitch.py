"""Code-switching detection on reference text.

Primary signal: script mixing. For an Indic-language sample, a meaningful
share of Latin-script word tokens (excluding numbers/acronyms/units) means
the utterance mixes English into Indic text — the dominant real-world
pattern (Hinglish etc. as rendered in corpus transcripts). For an English
sample, any Indic-script token is a switch.

Limitation (documented): Hinglish written entirely IN Latin script ("main
ghar ja raha hoon") is invisible to script analysis and would need a
language-ID model per token. Corpus transcripts for our datasets write
Indic languages in native script, so script mixing captures the cases that
actually occur; the detector's contract is precision over recall.
"""

from __future__ import annotations

import re
import unicodedata

from indicasr_bench.config import CodeSwitchConfig

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)  # letters only: skips numbers/punct

# Unicode script ranges we care about (BMP blocks).
_SCRIPT_RANGES = {
    "latin": ((0x0041, 0x024F),),
    "devanagari": ((0x0900, 0x097F),),
    "gujarati": ((0x0A80, 0x0AFF),),
    "kannada": ((0x0C80, 0x0CFF),),
}

_LANGUAGE_SCRIPT = {"hi": "devanagari", "mr": "devanagari", "gu": "gujarati", "kn": "kannada", "en": "latin"}


def _token_script(token: str) -> str | None:
    """Dominant script of a token, or None if unrecognized."""
    counts: dict[str, int] = {}
    for ch in token:
        cp = ord(ch)
        for script, ranges in _SCRIPT_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[script] = counts.get(script, 0) + 1
                break
    if not counts:
        return None
    return max(counts, key=lambda s: counts[s])


def _is_acronym_or_unit(token: str) -> bool:
    """ALL-CAPS acronyms (NASA, GDP) and short unit-ish tokens aren't switches."""
    return token.isupper() or len(token) <= 1


def detect_code_switch(
    text: str,
    language: str,
    cfg: CodeSwitchConfig | None = None,
) -> bool:
    """True when `text` mixes a foreign script into `language`'s native script."""
    cfg = cfg or CodeSwitchConfig()
    native = _LANGUAGE_SCRIPT.get(language)
    if native is None:
        return False
    text = unicodedata.normalize("NFC", text)
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return False

    foreign = 0
    scored = 0
    for tok in tokens:
        script = _token_script(tok)
        if script is None:
            continue
        scored += 1
        if script != native:
            if script == "latin" and _is_acronym_or_unit(tok):
                continue
            foreign += 1
    if scored == 0 or foreign == scored:
        # All-foreign "mixing" is a mislabeled sample, not code-switching.
        return False
    return foreign >= cfg.min_foreign_tokens and (foreign / scored) >= cfg.min_foreign_ratio
