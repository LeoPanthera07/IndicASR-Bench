"""Benchmark runner: sequential model loading, prefetched audio, JSONL resume.

Execution shape (16GB memory contract):

    for model in enabled models:          # ONE model in memory at a time
        for dataset x language:
            stream samples (prefetch thread) -> transcribe serially -> checkpoint
        unload model; gc; clear MPS + MLX caches

Every scored sample is flushed to results.jsonl immediately, so a crash at
model 3 of 5 resumes exactly where it stopped (`--run-id <previous id>`).
"""

from __future__ import annotations

import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from indicasr_bench import __version__
from indicasr_bench.config import BenchConfig, DatasetConfig, ModelConfig
from indicasr_bench.data import create_loader
from indicasr_bench.log import console, get_logger
from indicasr_bench.metrics import sample_metrics
from indicasr_bench.models import create_model, free_accelerator_memory
from indicasr_bench.runner.checkpoint import JsonlCheckpoint, ResultRecord
from indicasr_bench.runner.prefetch import prefetch

log = get_logger(__name__)


@dataclass(frozen=True)
class WorkItem:
    """One (dataset, language) evaluation slice for the current model."""

    dataset: DatasetConfig
    language: str


def _work_items(cfg: BenchConfig, model: ModelConfig) -> list[WorkItem]:
    items = []
    for ds in cfg.enabled_datasets():
        for lang in cfg.languages:
            if ds.supports_language(lang) and model.supports_language(lang):
                items.append(WorkItem(ds, lang))
    return items


def _write_run_meta(run_dir: Path, cfg: BenchConfig, run_id: str) -> None:
    """Snapshot everything needed to reproduce this run."""
    meta = {
        "run_id": run_id,
        "indicasr_bench_version": __version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "seed": cfg.run.seed,
        "config": cfg.model_dump(mode="json"),
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_benchmark(cfg: BenchConfig) -> Path:
    """Execute the configured benchmark; returns the run directory."""
    random.seed(cfg.run.seed)
    np.random.seed(cfg.run.seed)

    run_id = cfg.run.resolved_run_id()
    run_dir = cfg.run.results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_run_meta(run_dir, cfg, run_id)

    models = cfg.enabled_models()
    skipped_large = [
        m.name for m in cfg.models if m.enabled and m.requires_large_memory
    ] if not cfg.run.allow_large_models else []
    if skipped_large:
        log.warning(
            "skipping %s: needs run.allow_large_models=true "
            "(whisper large-v3 is tight on 16GB unified memory — expect swapping; "
            "close other apps before enabling)",
            ", ".join(skipped_large),
        )
    if not models:
        raise RuntimeError("no enabled models after filtering; check config.yaml")

    log.info(
        "run [bold]%s[/bold]: %d model(s) x %d dataset(s) x languages %s",
        run_id,
        len(models),
        len(cfg.enabled_datasets()),
        ",".join(cfg.languages),
    )

    failed: list[str] = []
    with JsonlCheckpoint(run_dir) as ckpt:
        for i, model_cfg in enumerate(models, 1):
            log.info("[bold cyan]model %d/%d: %s[/bold cyan]", i, len(models), model_cfg.name)
            try:
                _run_model(cfg, model_cfg, ckpt)
            except Exception:
                failed.append(model_cfg.name)
                log.exception(
                    "model '%s' failed; results so far are checkpointed — continuing "
                    "with the next model",
                    model_cfg.name,
                )
            finally:
                free_accelerator_memory()
    if failed:
        # Loud, at the very end — a mid-run traceback scrolls away, and a
        # summary table that silently misses a model reads as complete.
        log.error(
            "[bold red]INCOMPLETE RUN[/bold red]: model(s) %s failed — the summary "
            "below EXCLUDES them. Rerun `indicasr bench --run-id %s` to retry "
            "(finished work is skipped).",
            ", ".join(failed),
            run_id,
        )
    else:
        log.info("run complete: %s", run_dir / "results.jsonl")
    return run_dir


def _warmup(model, cfg: BenchConfig, language: str) -> None:
    """One untimed inference on silence so weight loading / Metal shader
    compilation lands outside the measured latencies (first-clip latency
    would otherwise be model-load time, corrupting p95 and RTF)."""
    silence = np.zeros(cfg.audio.sample_rate, dtype=np.float32)
    try:
        model.transcribe(silence, cfg.audio.sample_rate, language)
    except Exception:
        log.debug("warmup inference failed (non-fatal)", exc_info=True)


def _run_model(cfg: BenchConfig, model_cfg: ModelConfig, ckpt: JsonlCheckpoint) -> None:
    model = create_model(model_cfg, cfg.hardware, cfg.run.cache_dir)
    norm_cfg = cfg.metrics.normalization
    try:
        for item in _work_items(cfg, model_cfg):
            ds, lang = item.dataset, item.language
            limit = ds.samples_per_language
            if ckpt.count_done(model_cfg.name, ds.name, lang) >= limit:
                log.info("[%s] %s/%s already complete; skipping", model_cfg.name, ds.name, lang)
                continue

            loader = create_loader(ds, cfg.audio, cfg.run.cache_dir, cfg.run.seed, cfg.strata)
            model.prepare(lang)
            _warmup(model, cfg, lang)

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task(f"{model_cfg.name} · {ds.name} · {lang}", total=limit)
                done_before = ckpt.count_done(model_cfg.name, ds.name, lang)
                progress.update(task, advance=done_before)

                # Prefetch thread decodes/resamples ahead of the GPU.
                for sample in prefetch(
                    loader.iter_samples(lang, limit), depth=cfg.hardware.prefetch_workers * 2
                ):
                    key = (model_cfg.name, ds.name, lang, sample.sample_id)
                    if ckpt.is_done(key):
                        continue
                    try:
                        t0 = time.perf_counter()
                        hypothesis = model.transcribe(sample.audio, sample.sample_rate, lang)
                        latency_s = time.perf_counter() - t0
                    except Exception:
                        log.exception(
                            "[%s] transcription failed on %s; sample will be retried on resume",
                            model_cfg.name,
                            sample.sample_id,
                        )
                        continue

                    scores = sample_metrics(sample.reference, hypothesis, norm_cfg)
                    if scores is None:
                        log.warning("empty reference after normalization: %s", sample.sample_id)
                        continue

                    ckpt.append(
                        ResultRecord(
                            model=model_cfg.name,
                            dataset=ds.name,
                            language=lang,
                            sample_id=sample.sample_id,
                            reference=sample.reference,
                            hypothesis=hypothesis,
                            wer=scores.wer,
                            cer=scores.cer,
                            ref_words=scores.ref_words,
                            ref_chars=scores.ref_chars,
                            latency_s=round(latency_s, 4),
                            audio_duration_s=round(sample.duration_s, 3),
                            metadata=sample.metadata,
                        )
                    )
                    progress.update(task, advance=1)
    finally:
        model.unload()
        del model
