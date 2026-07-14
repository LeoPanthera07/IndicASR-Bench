"""Aggregate checkpointed results into per (model, dataset, language) rows.

Corpus WER/CER are recomputed by pooling edit distances over normalized
text (see metrics.compute.corpus_wer) — NOT by averaging the per-sample
numbers stored in the JSONL, which would overweight short utterances.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indicasr_bench.config import NormalizationConfig
from indicasr_bench.metrics import aggregate_latency, corpus_cer, corpus_wer
from indicasr_bench.runner.checkpoint import load_records


@dataclass(frozen=True)
class SummaryRow:
    model: str
    dataset: str
    language: str
    samples: int
    wer: float
    cer: float
    latency_p50_s: float
    latency_p95_s: float
    rtf: float
    audio_hours: float


def summarize(run_dir: Path, norm_cfg: NormalizationConfig | None = None) -> list[SummaryRow]:
    """Build summary rows from a run's results.jsonl (sorted best-WER first)."""
    records = load_records(run_dir)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault((rec["model"], rec["dataset"], rec["language"]), []).append(rec)

    rows: list[SummaryRow] = []
    for (model, dataset, language), recs in groups.items():
        refs = [r["reference"] for r in recs]
        hyps = [r["hypothesis"] for r in recs]
        latencies = [float(r["latency_s"]) for r in recs]
        durations = [float(r["audio_duration_s"]) for r in recs]
        lat = aggregate_latency(latencies, durations)
        rows.append(
            SummaryRow(
                model=model,
                dataset=dataset,
                language=language,
                samples=len(recs),
                wer=corpus_wer(refs, hyps, norm_cfg),
                cer=corpus_cer(refs, hyps, norm_cfg),
                latency_p50_s=lat.p50_s,
                latency_p95_s=lat.p95_s,
                rtf=lat.rtf_mean,
                audio_hours=sum(durations) / 3600.0,
            )
        )
    rows.sort(key=lambda r: (r.dataset, r.language, r.wer, r.model))
    return rows
