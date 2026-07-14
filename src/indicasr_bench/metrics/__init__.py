"""Metrics: text normalization, WER/CER, latency/RTF aggregation."""

from indicasr_bench.metrics.compute import (
    LatencyStats,
    SampleMetrics,
    aggregate_latency,
    corpus_cer,
    corpus_wer,
    sample_metrics,
)
from indicasr_bench.metrics.normalize import normalize_text

__all__ = [
    "LatencyStats",
    "SampleMetrics",
    "aggregate_latency",
    "corpus_cer",
    "corpus_wer",
    "normalize_text",
    "sample_metrics",
]
