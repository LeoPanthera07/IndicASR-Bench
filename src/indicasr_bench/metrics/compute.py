"""WER/CER computation (jiwer) and latency/RTF aggregation.

WER vs CER on abugida scripts: a Devanagari/Gujarati/Kannada "character" in
the WER sense is a Unicode codepoint, so CER penalizes a wrong vowel sign
(matra) as one error while WER penalizes the whole word. For
morphologically-rich Indic languages CER is often the more stable metric;
we always report both and let the analysis layer decide.
"""

from __future__ import annotations

from dataclasses import dataclass

import jiwer

from indicasr_bench.config import NormalizationConfig
from indicasr_bench.metrics.normalize import normalize_text


@dataclass(frozen=True)
class SampleMetrics:
    """Per-sample scores, computed on normalized text."""

    wer: float
    cer: float
    ref_words: int
    ref_chars: int


@dataclass(frozen=True)
class LatencyStats:
    p50_s: float
    p95_s: float
    mean_s: float
    # Real-time factor: processing time / audio duration. <1 is faster than realtime.
    rtf_mean: float


def sample_metrics(
    reference: str,
    hypothesis: str,
    norm_cfg: NormalizationConfig | None = None,
) -> SampleMetrics | None:
    """Score one (reference, hypothesis) pair.

    Returns None when the reference is empty after normalization (WER is
    undefined with a zero-length reference); callers should skip and log
    such samples rather than silently scoring them.
    """
    ref = normalize_text(reference, norm_cfg)
    hyp = normalize_text(hypothesis, norm_cfg)
    if not ref:
        return None
    wer = jiwer.wer(ref, hyp) if hyp else 1.0
    cer = jiwer.cer(ref, hyp) if hyp else 1.0
    return SampleMetrics(
        wer=float(wer),
        cer=float(cer),
        ref_words=len(ref.split()),
        ref_chars=len(ref.replace(" ", "")),
    )


def corpus_wer(
    references: list[str],
    hypotheses: list[str],
    norm_cfg: NormalizationConfig | None = None,
) -> float:
    """Corpus-level WER: total edit operations / total reference words.

    This is NOT the mean of per-sample WERs — short utterances would be
    overweighted. jiwer pools edit distances across the corpus, which is
    the standard reported number.
    """
    refs, hyps = _normalized_pairs(references, hypotheses, norm_cfg)
    if not refs:
        return 0.0
    return float(jiwer.wer(refs, hyps))


def corpus_cer(
    references: list[str],
    hypotheses: list[str],
    norm_cfg: NormalizationConfig | None = None,
) -> float:
    """Corpus-level CER, pooled the same way as :func:`corpus_wer`."""
    refs, hyps = _normalized_pairs(references, hypotheses, norm_cfg)
    if not refs:
        return 0.0
    return float(jiwer.cer(refs, hyps))


def _normalized_pairs(
    references: list[str],
    hypotheses: list[str],
    norm_cfg: NormalizationConfig | None,
) -> tuple[list[str], list[str]]:
    if len(references) != len(hypotheses):
        raise ValueError(
            f"reference/hypothesis count mismatch: {len(references)} vs {len(hypotheses)}"
        )
    refs: list[str] = []
    hyps: list[str] = []
    for r, h in zip(references, hypotheses, strict=True):
        nr = normalize_text(r, norm_cfg)
        if not nr:
            continue  # undefined WER; mirrored in sample_metrics
        refs.append(nr)
        # jiwer accepts empty hypothesis strings inside a batch.
        hyps.append(normalize_text(h, norm_cfg))
    return refs, hyps


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy 'linear' method), q in [0, 100]."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def aggregate_latency(latencies_s: list[float], audio_durations_s: list[float]) -> LatencyStats:
    """Aggregate per-segment wall-clock latencies into p50/p95/mean and RTF."""
    if len(latencies_s) != len(audio_durations_s):
        raise ValueError("latency/duration count mismatch")
    if not latencies_s:
        return LatencyStats(0.0, 0.0, 0.0, 0.0)
    ordered = sorted(latencies_s)
    total_audio = sum(audio_durations_s)
    rtf = sum(latencies_s) / total_audio if total_audio > 0 else 0.0
    return LatencyStats(
        p50_s=_percentile(ordered, 50),
        p95_s=_percentile(ordered, 95),
        mean_s=sum(latencies_s) / len(latencies_s),
        rtf_mean=rtf,
    )
