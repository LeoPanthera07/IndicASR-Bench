"""Typer CLI — `indicasr` entrypoint.

Commands:
    bench        run the configured benchmark (supports --profile, resume via --run-id)
    summary      print the WER/CER/latency table for a finished or partial run
    models       list configured models and registry status
    datasets     list configured datasets
    clean-cache  delete cached datasets/model weights (frees SSD; results are kept)
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from indicasr_bench.config import BenchConfig, load_config
from indicasr_bench.log import console, get_logger

log = get_logger(__name__)

app = typer.Typer(
    name="indicasr",
    help="ASR benchmarking for Indic languages — local-first on Apple Silicon.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

ConfigOpt = Annotated[
    Path, typer.Option("--config", "-c", help="Path to config.yaml", exists=True)
]


def _redirect_hf_cache(cfg: BenchConfig) -> None:
    """Keep all HF downloads (weights + datasets) under the configured cache dir.

    Everything lands in one place so `clean-cache` can actually free the SSD.
    An explicit user-set HF_HOME wins. Must run before transformers/datasets
    are imported (they read HF_HOME at import time).
    """
    if "HF_HOME" not in os.environ:
        hf_home = (cfg.run.cache_dir / "hf").resolve()
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_home)


def _load(config_path: Path, profile: str | None) -> BenchConfig:
    cfg = load_config(config_path)
    if profile:
        cfg = cfg.apply_profile(profile)
    return cfg


@app.command()
def bench(
    config: ConfigOpt = Path("config.yaml"),
    profile: Annotated[
        str | None, typer.Option(help="Named profile from config.yaml (e.g. 'smoke')")
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option(help="Run id. Reuse a previous id to RESUME that run."),
    ] = None,
) -> None:
    """Run the benchmark and print the summary table."""
    cfg = _load(config, profile)
    if run_id:
        cfg.run.run_id = run_id
    _redirect_hf_cache(cfg)

    from indicasr_bench.runner import run_benchmark  # heavy imports deferred

    run_dir = run_benchmark(cfg)
    _print_summary(run_dir, cfg)


@app.command()
def summary(
    run_id: Annotated[str, typer.Argument(help="Run id under the results directory")],
    config: ConfigOpt = Path("config.yaml"),
) -> None:
    """Print the summary table for an existing (possibly partial) run."""
    cfg = load_config(config)
    run_dir = cfg.run.results_dir / run_id
    if not run_dir.exists():
        raise typer.BadParameter(f"no such run: {run_dir}")
    _print_summary(run_dir, cfg)


def _print_summary(run_dir: Path, cfg: BenchConfig) -> None:
    from indicasr_bench.runner import summarize

    rows = summarize(run_dir, cfg.metrics.normalization)
    if not rows:
        console.print("[yellow]no results found in[/yellow]", str(run_dir))
        return
    table = Table(title=f"IndicASR-Bench — {run_dir.name}", title_style="bold")
    for col, justify in (
        ("Model", "left"),
        ("Dataset", "left"),
        ("Lang", "left"),
        ("N", "right"),
        ("WER %", "right"),
        ("CER %", "right"),
        ("p50 (s)", "right"),
        ("p95 (s)", "right"),
        ("RTF", "right"),
    ):
        table.add_column(col, justify=justify)  # type: ignore[arg-type]
    for r in rows:
        table.add_row(
            r.model,
            r.dataset,
            r.language,
            str(r.samples),
            f"{r.wer * 100:.2f}",
            f"{r.cer * 100:.2f}",
            f"{r.latency_p50_s:.2f}",
            f"{r.latency_p95_s:.2f}",
            f"{r.rtf:.3f}",
        )
    console.print(table)


@app.command()
def models(config: ConfigOpt = Path("config.yaml")) -> None:
    """List configured models."""
    from indicasr_bench.models import registered_model_types

    cfg = load_config(config)
    table = Table(title="Configured models", title_style="bold")
    for col in ("Name", "Type", "Repo(s)", "Enabled", "Notes"):
        table.add_column(col)
    for m in cfg.models:
        repos = m.repo or ", ".join(f"{k}:{v}" for k, v in m.repos_by_language.items())
        notes = "requires allow_large_models" if m.requires_large_memory else ""
        table.add_row(m.name, m.type, repos, "yes" if m.enabled else "no", notes)
    console.print(table)
    console.print(f"registered plugin types: {', '.join(registered_model_types())}")


@app.command()
def datasets(config: ConfigOpt = Path("config.yaml")) -> None:
    """List configured datasets."""
    cfg = load_config(config)
    table = Table(title="Configured datasets", title_style="bold")
    for col in ("Name", "Type", "Repo", "Split", "N/lang", "Languages", "Enabled"):
        table.add_column(col)
    for d in cfg.datasets:
        table.add_row(
            d.name,
            d.type,
            d.repo,
            d.split,
            str(d.samples_per_language),
            ",".join(d.configs_by_language),
            "yes" if d.enabled else "no",
        )
    console.print(table)


@app.command()
def categorize(
    run_id: Annotated[str, typer.Argument(help="Run id under the results directory")],
    config: ConfigOpt = Path("config.yaml"),
) -> None:
    """Classify error patterns for a run via the local LLM (Ollama). Resumable."""
    cfg = load_config(config)
    run_dir = cfg.run.results_dir / run_id
    if not run_dir.exists():
        raise typer.BadParameter(f"no such run: {run_dir}")

    from indicasr_bench.errors import categorize_run

    try:
        out = categorize_run(cfg, run_dir)
    except ConnectionError as e:
        console.print(
            f"[red]cannot reach Ollama at {cfg.categorizer.ollama_host}[/red] — "
            f"start it with `ollama serve` and pull the model with "
            f"`ollama pull {cfg.categorizer.model}` ({e})"
        )
        raise typer.Exit(1) from None
    console.print(f"[green]error classifications written:[/green] {out}")


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run id under the results directory")],
    config: ConfigOpt = Path("config.yaml"),
    pdf: Annotated[bool, typer.Option(help="Also render the designed PDF report")] = True,
) -> None:
    """Generate report.json (+ designed report.pdf) for a run."""
    cfg = load_config(config)
    run_dir = cfg.run.results_dir / run_id
    if not run_dir.exists():
        raise typer.BadParameter(f"no such run: {run_dir}")

    from indicasr_bench.report.build import write_report_json

    out = write_report_json(run_dir, cfg.metrics.normalization)
    console.print(f"[green]report written:[/green] {out}")
    if pdf:
        from indicasr_bench.report.pdf import build_pdf

        pdf_out = build_pdf(run_dir, cfg.run.cache_dir, cfg.metrics.normalization)
        console.print(f"[green]pdf written:[/green] {pdf_out}")


@app.command()
def serve(
    config: ConfigOpt = Path("config.yaml"),
    host: Annotated[str | None, typer.Option(help="Bind host (default from config)")] = None,
    port: Annotated[int | None, typer.Option(help="Bind port (default from config)")] = None,
) -> None:
    """Serve benchmark results over HTTP (OpenAPI docs at /docs)."""
    import uvicorn

    from indicasr_bench.api import create_app

    cfg = load_config(config)
    app_ = create_app(cfg)
    uvicorn.run(app_, host=host or cfg.api.host, port=port or cfg.api.port)


@app.command("clean-cache")
def clean_cache(
    config: ConfigOpt = Path("config.yaml"),
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation")] = False,
) -> None:
    """Delete the cache directory (datasets + model weights). Results are untouched."""
    cfg = load_config(config)
    cache = cfg.run.cache_dir
    if not cache.exists():
        console.print(f"[green]cache already clean:[/green] {cache}")
        return
    size_gb = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e9
    if not yes:
        typer.confirm(f"Delete {cache} ({size_gb:.2f} GB)?", abort=True)
    shutil.rmtree(cache)
    console.print(f"[green]freed {size_gb:.2f} GB[/green] ({cache})")


if __name__ == "__main__":
    app()
