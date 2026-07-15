"""FastAPI application factory.

Read-only API over the results directory. Reports are built on demand and
cached to disk (report.json) — the API never runs inference or mutates
benchmark data, so it is safe to deploy on a free Spaces tier against
precomputed results (Phase 3 deployment mode).

    uv run indicasr serve            # -> http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from indicasr_bench import __version__
from indicasr_bench.config import BenchConfig
from indicasr_bench.report import BenchmarkReport
from indicasr_bench.report.build import build_report
from indicasr_bench.runner.checkpoint import load_records


class HealthResponse(BaseModel):
    status: str
    version: str


class RunInfo(BaseModel):
    run_id: str
    records: int
    models: list[str]
    languages: list[str]
    datasets: list[str]
    has_errors: bool  # error categorization present
    has_report: bool


class SampleRecord(BaseModel):
    model: str
    dataset: str
    language: str
    sample_id: str
    reference: str
    hypothesis: str
    wer: float
    cer: float
    latency_s: float
    audio_duration_s: float
    metadata: dict = {}


class SamplePage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[SampleRecord]


def _run_dir_or_404(results_dir: Path, run_id: str) -> Path:
    # Reject path traversal before touching the filesystem.
    if "/" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="invalid run id")
    run_dir = results_dir / run_id
    if not (run_dir / "results.jsonl").exists():
        raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
    return run_dir


def create_app(cfg: BenchConfig) -> FastAPI:
    results_dir = cfg.run.results_dir
    norm_cfg = cfg.metrics.normalization

    app = FastAPI(
        title="IndicASR-Bench API",
        version=__version__,
        description="Read-only benchmark results for Indic-language ASR models.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.get("/runs", response_model=list[RunInfo], tags=["runs"])
    def list_runs() -> list[RunInfo]:
        runs: list[RunInfo] = []
        if not results_dir.exists():
            return runs
        for d in sorted(results_dir.iterdir(), reverse=True):
            if not (d / "results.jsonl").exists():
                continue
            records = load_records(d)
            runs.append(
                RunInfo(
                    run_id=d.name,
                    records=len(records),
                    models=sorted({r["model"] for r in records}),
                    languages=sorted({r["language"] for r in records}),
                    datasets=sorted({r["dataset"] for r in records}),
                    has_errors=(d / "errors.jsonl").exists(),
                    has_report=(d / "report.json").exists(),
                )
            )
        return runs

    @app.get("/runs/{run_id}/report", response_model=BenchmarkReport, tags=["reports"])
    def get_report(run_id: str, rebuild: bool = False) -> BenchmarkReport:
        """Full report (rankings, summary, strata, error breakdowns).

        Served from the cached report.json when present; `?rebuild=true`
        forces re-aggregation (e.g. after categorization finished).
        """
        run_dir = _run_dir_or_404(results_dir, run_id)
        cached = run_dir / "report.json"
        if cached.exists() and not rebuild:
            return BenchmarkReport.model_validate_json(cached.read_text(encoding="utf-8"))
        report = build_report(run_dir, norm_cfg)
        cached.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    @app.get("/runs/{run_id}/report.json", tags=["reports"])
    def download_report(run_id: str) -> FileResponse:
        """Download the report as a JSON file (builds it if missing)."""
        run_dir = _run_dir_or_404(results_dir, run_id)
        cached = run_dir / "report.json"
        if not cached.exists():
            report = build_report(run_dir, norm_cfg)
            cached.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return FileResponse(
            cached, media_type="application/json", filename=f"indicasr-{run_id}.json"
        )

    @app.get("/runs/{run_id}/samples", response_model=SamplePage, tags=["runs"])
    def get_samples(
        run_id: str,
        model: str | None = None,
        language: str | None = None,
        dataset: str | None = None,
        min_wer: float | None = Query(default=None, ge=0),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> SamplePage:
        """Per-sample records with optional filters (worst-first by WER)."""
        run_dir = _run_dir_or_404(results_dir, run_id)
        records = load_records(run_dir)
        if model:
            records = [r for r in records if r["model"] == model]
        if language:
            records = [r for r in records if r["language"] == language]
        if dataset:
            records = [r for r in records if r["dataset"] == dataset]
        if min_wer is not None:
            records = [r for r in records if r["wer"] >= min_wer]
        records.sort(key=lambda r: -r["wer"])
        page = records[offset : offset + limit]
        return SamplePage(
            total=len(records),
            offset=offset,
            limit=limit,
            items=[SampleRecord.model_validate({k: r.get(k) for k in SampleRecord.model_fields}) for r in page],
        )

    @app.get("/runs/{run_id}/errors", tags=["errors"])
    def get_errors(run_id: str) -> list[dict]:
        """Raw per-record error classifications (from errors.jsonl)."""
        run_dir = _run_dir_or_404(results_dir, run_id)
        path = run_dir / "errors.jsonl"
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail="no error categorization for this run; run `indicasr categorize` first",
            )
        out = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    return app
