"""Build a BenchmarkReport from a run directory (results.jsonl + errors.jsonl).

Aggregation rules mirror runner.summary: corpus WER/CER pool edit distances
over normalized text; strata slices apply the same pooling within a bucket.
Rankings average corpus WER across languages per (model, dataset) — macro
average, so low-resource languages count as much as English.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indicasr_bench import __version__
from indicasr_bench.config import NormalizationConfig
from indicasr_bench.metrics import corpus_cer, corpus_wer
from indicasr_bench.report.schema import (
    BenchmarkReport,
    ErrorBreakdown,
    RankingEntry,
    StratumRow,
    SummaryRowModel,
)
from indicasr_bench.runner.checkpoint import load_records
from indicasr_bench.runner.summary import summarize

# Strata dimensions -> metadata key + bucket renderer.
_DIMENSIONS: dict[str, Any] = {
    "noise": lambda md: md.get("noise"),
    "code_switched": lambda md: {True: "yes", False: "no"}.get(md.get("code_switched")),
    "style": lambda md: md.get("style"),
    "accent": lambda md: md.get("accent"),
}


def _load_run_meta(run_dir: Path) -> dict[str, Any]:
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        return {}
    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _strata_rows(
    records: list[dict[str, Any]], norm_cfg: NormalizationConfig | None
) -> list[StratumRow]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        md = rec.get("metadata") or {}
        for dim, bucket_of in _DIMENSIONS.items():
            bucket = bucket_of(md)
            if bucket is None:
                continue
            key = (dim, str(bucket), rec["model"], rec["dataset"], rec["language"])
            groups[key].append(rec)

    rows = []
    for (dim, bucket, model, dataset, language), recs in sorted(groups.items()):
        refs = [r["reference"] for r in recs]
        hyps = [r["hypothesis"] for r in recs]
        rows.append(
            StratumRow(
                dimension=dim,
                bucket=bucket,
                model=model,
                dataset=dataset,
                language=language,
                samples=len(recs),
                wer=corpus_wer(refs, hyps, norm_cfg),
                cer=corpus_cer(refs, hyps, norm_cfg),
            )
        )
    return rows


def _error_breakdowns(run_dir: Path) -> list[ErrorBreakdown]:
    path = run_dir / "errors.jsonl"
    if not path.exists():
        return []
    # Re-categorization (new prompt_version) appends fresh lines for the same
    # records; the LAST line per record key wins so superseded classifications
    # never double-count.
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                latest[(rec["model"], rec["dataset"], rec["language"], rec["sample_id"])] = rec
            except (json.JSONDecodeError, KeyError):
                continue
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in latest.values():
        key = (rec["model"], rec["language"])
        for err in rec.get("errors", []):
            counts[key][err["category"]] += 1
    return [
        ErrorBreakdown(
            model=model,
            language=language,
            total_spans=sum(cats.values()),
            categories=dict(sorted(cats.items(), key=lambda kv: -kv[1])),
        )
        for (model, language), cats in sorted(counts.items())
    ]


def _rankings(summary_rows) -> list[RankingEntry]:
    by_model_ds: dict[tuple[str, str], list] = defaultdict(list)
    for row in summary_rows:
        by_model_ds[(row.model, row.dataset)].append(row)
    entries = []
    for (model, dataset), rows in by_model_ds.items():
        entries.append(
            RankingEntry(
                rank=0,
                model=model,
                dataset=dataset,
                mean_wer=sum(r.wer for r in rows) / len(rows),
                mean_cer=sum(r.cer for r in rows) / len(rows),
                languages=sorted(r.language for r in rows),
            )
        )
    entries.sort(key=lambda e: (e.dataset, e.mean_wer))
    ranked = []
    rank_within: dict[str, int] = defaultdict(int)
    for e in entries:
        rank_within[e.dataset] += 1
        ranked.append(e.model_copy(update={"rank": rank_within[e.dataset]}))
    return ranked


def build_report(
    run_dir: Path, norm_cfg: NormalizationConfig | None = None
) -> BenchmarkReport:
    """Aggregate one run directory into a BenchmarkReport."""
    records = load_records(run_dir)
    if not records:
        raise FileNotFoundError(f"no results in {run_dir}")
    meta = _load_run_meta(run_dir)
    summary_rows = summarize(run_dir, norm_cfg)

    return BenchmarkReport(
        run_id=run_dir.name,
        generated_at=datetime.now(UTC).isoformat(),
        indicasr_bench_version=__version__,
        seed=(meta.get("config") or {}).get("run", {}).get("seed") or meta.get("seed"),
        platform=meta.get("platform"),
        rankings=_rankings(summary_rows),
        summary=[SummaryRowModel(**vars(r)) for r in summary_rows],
        strata=_strata_rows(records, norm_cfg),
        errors=_error_breakdowns(run_dir),
        run_config=meta.get("config") or {},
    )


def write_report_json(run_dir: Path, norm_cfg: NormalizationConfig | None = None) -> Path:
    """Build and persist report.json inside the run directory."""
    report = build_report(run_dir, norm_cfg)
    out = run_dir / "report.json"
    out.write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    return out
