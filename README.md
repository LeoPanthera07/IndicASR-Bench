# IndicASR-Bench

Benchmark ASR models on Indic languages — 100% local inference, zero API cost,
optimized for Apple Silicon (16GB-friendly).

**Models:** Whisper tiny→large-v3 (via [mlx-whisper](https://github.com/ml-explore/mlx-examples)),
Meta MMS, IndicWhisper (Vistaar checkpoints) — each a single-file plugin.
**Languages:** Hindi, Gujarati, English, Marathi, Kannada.
**Datasets:** FLEURS (default, ungated), Common Voice, IndicSUPERB — streamed
subsets only, never full dumps.
**Metrics:** WER/CER (with careful Indic text normalization), latency p50/p95, RTF —
stratified by noise level (SNR), code-switching, and speaking style.
**Error intelligence:** a LangGraph pipeline classifies every error span
(matra/diacritic, named entity, transliteration, omission, …) with a local
LLM via Ollama — zero API cost.

> Phases 1–2 complete (engine, stratification, error categorizer, JSON
> reports, FastAPI). Phase 3 adds the React dashboard, PDF reports, and
> Docker/Spaces deployment.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Apple Silicon (for MLX models).

```bash
make install        # create venv + install deps
make test           # offline unit tests (<5s)
make bench-smoke    # whisper-tiny × {hi,en} × 10 FLEURS clips → WER table
```

Full benchmark (edit `config.yaml` to taste):

```bash
make bench                          # everything enabled in config.yaml
uv run indicasr bench --profile demo   # 2 models x 3 languages x 30 clips (~15 min)
uv run indicasr bench --run-id X    # reuse an id to RESUME a crashed run
uv run indicasr summary <run-id>    # re-print a run's table
make clean-cache                    # free SSD (datasets + weights; results kept)
```

Error categorization + reports + API (Phase 2):

```bash
ollama pull qwen2.5:3b              # once; ~2GB, runs fully locally
uv run indicasr categorize <run-id> # classify error patterns (resumable)
uv run indicasr report <run-id>     # write schema-versioned report.json
make serve                          # API + Swagger UI at localhost:8000/docs
```

Results land in `results/<run-id>/results.jsonl` (one JSON record per scored
sample, `schema_version`-ed) alongside `run_meta.json` (config snapshot + seed
for reproducibility).

## Configuration

Everything is driven by [config.yaml](config.yaml): models, languages,
datasets, sample counts, audio limits, normalization toggles. Env overrides:
`INDICASR_CACHE_DIR`, `INDICASR_RESULTS_DIR`, `HF_TOKEN` (needed only for the
gated datasets: Common Voice, IndicSUPERB), `INDICASR_LOG_LEVEL`.

Whisper large-v3 is implemented but gated behind `run.allow_large_models:
true` — it is tight on 16GB unified memory.

## Docs

- [docs/phased_updates.md](docs/phased_updates.md) — running progress log with
  verification commands.
- [docs/project_understanding.md](docs/project_understanding.md) — every design
  decision, its alternatives, and its failure modes.

## Adding a model

One file: subclass `ASRModel`, decorate with `@register_model("my_type")`,
implement `prepare / transcribe / unload`, add a `config.yaml` entry with
`type: my_type`. See `src/indicasr_bench/models/whisper_mlx.py`.

## License

MIT
