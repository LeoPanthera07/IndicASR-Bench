"""Versioned, machine-readable benchmark report schema (pydantic).

This is the contract between the benchmark core and every consumer: the
FastAPI backend serves these objects, the React dashboard renders them, and
the PDF generator lays them out. Consumers key on `report_schema_version` —
additive changes bump the minor concept only in docs; breaking changes bump
this integer and old reports remain parseable by version dispatch.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

REPORT_SCHEMA_VERSION = 1


class SummaryRowModel(BaseModel):
    """One (model x dataset x language) aggregate."""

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


class StratumRow(BaseModel):
    """A summary row restricted to one stratum bucket."""

    dimension: str  # noise | code_switched | style | accent
    bucket: str  # e.g. clean / moderate / noisy, or "yes"/"no"
    model: str
    dataset: str
    language: str
    samples: int
    wer: float
    cer: float


class ErrorBreakdown(BaseModel):
    """Error-category distribution for one (model x language)."""

    model: str
    language: str
    total_spans: int
    # category -> count; categories come from errors.taxonomy.ERROR_CATEGORIES.
    categories: dict[str, int]


class RankingEntry(BaseModel):
    """Language-averaged model ranking (per dataset)."""

    rank: int
    model: str
    dataset: str
    mean_wer: float
    mean_cer: float
    languages: list[str]


class BenchmarkReport(BaseModel):
    """The complete report for one run."""

    report_schema_version: int = REPORT_SCHEMA_VERSION
    run_id: str
    generated_at: str
    indicasr_bench_version: str
    seed: int | None = None
    platform: str | None = None

    rankings: list[RankingEntry] = Field(default_factory=list)
    summary: list[SummaryRowModel] = Field(default_factory=list)
    strata: list[StratumRow] = Field(default_factory=list)
    errors: list[ErrorBreakdown] = Field(default_factory=list)
    # Anything run-specific a consumer may want without re-reading run_meta.
    run_config: dict[str, Any] = Field(default_factory=dict)
