"""Extract concrete error spans from (reference, hypothesis) via jiwer alignment.

The LLM never sees raw transcripts alone — it sees the *aligned differences*
(substituted / deleted / inserted word runs with local context). This keeps
prompts small, anchors the classification to actual edit operations instead
of letting the model re-diff text (3B models are bad at that), and makes
every classification traceable back to specific words.
"""

from __future__ import annotations

from dataclasses import dataclass

import jiwer

from indicasr_bench.config import NormalizationConfig
from indicasr_bench.metrics.normalize import normalize_text

# Context words shown on each side of a span (enough to disambiguate, small
# enough to keep a batch of spans inside a 3B model's comfortable window).
_CONTEXT = 3


@dataclass(frozen=True)
class ErrorSpan:
    """One contiguous alignment difference."""

    op: str  # substitute | delete | insert
    ref_words: str  # "" for insertions
    hyp_words: str  # "" for deletions
    ref_context: str  # ref words around the span


def extract_error_spans(
    reference: str,
    hypothesis: str,
    norm_cfg: NormalizationConfig | None = None,
) -> list[ErrorSpan]:
    """Return contiguous substitution/deletion/insertion runs, in order."""
    ref = normalize_text(reference, norm_cfg)
    hyp = normalize_text(hypothesis, norm_cfg)
    if not ref:
        return []
    if not hyp:
        return [ErrorSpan(op="delete", ref_words=ref, hyp_words="", ref_context=ref)]

    out = jiwer.process_words(ref, hyp)
    ref_tokens = ref.split()
    hyp_tokens = hyp.split()
    spans: list[ErrorSpan] = []
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            continue
        ref_run = ref_tokens[chunk.ref_start_idx : chunk.ref_end_idx]
        hyp_run = hyp_tokens[chunk.hyp_start_idx : chunk.hyp_end_idx]
        lo = max(0, chunk.ref_start_idx - _CONTEXT)
        hi = min(len(ref_tokens), chunk.ref_end_idx + _CONTEXT)
        spans.append(
            ErrorSpan(
                op={"substitute": "substitute", "delete": "delete", "insert": "insert"}[
                    chunk.type
                ],
                ref_words=" ".join(ref_run),
                hyp_words=" ".join(hyp_run),
                ref_context=" ".join(ref_tokens[lo:hi]),
            )
        )
    return spans
