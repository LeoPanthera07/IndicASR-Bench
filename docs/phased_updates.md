# IndicASR-Bench — Progress Log

Running log of everything built, in order, with exact commands to verify each
piece. Newest entries at the bottom of each phase section.

---

## Phase 1 — Core Benchmarking Engine

### 2026-07-14 — Repo scaffold & configuration system

**Built:**
- Project scaffold: `pyproject.toml` (uv/hatchling, pinned Python 3.11–3.12 for
  MLX wheel availability), `.gitignore` (datasets/weights/results never
  committed), `Makefile` with `install / test / lint / typecheck / bench-smoke /
  clean-cache` targets.
- `config.yaml` — single source of truth: models, languages, datasets, sample
  counts, audio limits, normalization toggles, `smoke` profile.
- `src/indicasr_bench/config.py` — pydantic-validated config with profiles
  (`apply_profile`), large-model gating (`run.allow_large_models`), and env
  overrides (`INDICASR_CACHE_DIR`, `INDICASR_RESULTS_DIR`).
- `src/indicasr_bench/log.py` — rich-styled logging, `INDICASR_LOG_LEVEL` env.

**Verify:**
```bash
make install
uv run indicasr models      # table of configured models
uv run indicasr datasets    # table of configured datasets
```

### 2026-07-14 — Metrics engine (normalization + WER/CER + latency)

**Built:**
- `metrics/normalize.py` — Indic-aware text normalization: Unicode NFC,
  ZWJ/ZWNJ stripping, punctuation removal by Unicode category (covers danda ।
  and ॥), Latin-only lowercasing, whitespace collapse. Every decision is
  documented in the module docstring and `project_understanding.md`.
- `metrics/compute.py` — per-sample WER/CER (jiwer), corpus-level pooled
  WER/CER (pooling, not averaging — see docs), latency p50/p95/mean and RTF.

**Files:** `src/indicasr_bench/metrics/*.py`, tests in
`tests/test_normalize.py`, `tests/test_metrics.py`.

**Verify:** `make test` (normalization + metrics tests run offline, <5s).

### 2026-07-14 — Audio pipeline & dataset loaders

**Built:**
- `data/audio.py` — every clip: mono mixdown → soxr resample to 16kHz →
  duration gate (1–30s) → peak-normalize to −3dBFS. All models see identical
  input regardless of dataset source format.
- `data/base.py` — `DatasetLoader` ABC + registry; streams from HF with
  `streaming=True` and a seed-shuffled 2000-row buffer → deterministic subsets,
  never full-corpus downloads.
- Loaders: `fleurs.py` (open, default, smoke source), `common_voice.py`
  (gated, needs `HF_TOKEN`, disabled by default), `indicsuperb.py` (Kathbath,
  gated, disabled by default; schema-tolerant field extraction).

**Verify:** `make test` (audio tests synthesize tones; no network).

### 2026-07-14 — Model plugin system

**Built:**
- `models/base.py` — `ASRModel` ABC (`prepare / transcribe / unload`), plugin
  registry (`@register_model("type")` → one-file plugins), memory helpers
  (`free_accelerator_memory` clears gc + MPS + MLX caches,
  `pick_torch_device` resolves auto→MPS→CPU).
- `models/whisper_mlx.py` — all Whisper sizes via mlx-whisper, greedy T=0.
- `models/mms.py` — facebook/mms-1b-all; trunk loaded once, per-language
  adapters swapped in place (ISO 639-3 codes in config).
- `models/hf_whisper.py` — generic HF Whisper plugin used for IndicWhisper
  (Vistaar per-language checkpoints); releases previous language's weights
  before loading the next.

**Verify:** `uv run indicasr models` shows registered plugin types.

### 2026-07-14 — Benchmark runner (checkpointing, resume, prefetch, CLI)

**Built:**
- `runner/checkpoint.py` — append-only JSONL, flushed per record, torn-line
  tolerant, `schema_version` on every record; `load_records` for summaries.
- `runner/prefetch.py` — bounded background-thread prefetch: audio decode
  overlaps GPU inference (backpressure keeps ≤ depth clips in memory).
- `runner/bench.py` — sequential model loop honoring the 16GB contract
  (one model in memory; gc + cache clears between models), per-slice skip
  when already complete, per-sample resume, rich progress bars,
  `run_meta.json` reproducibility snapshot. Model failures don't kill the
  run — remaining models still execute.
- `runner/summary.py` — pooled corpus WER/CER + latency stats per
  (model × dataset × language).
- `cli.py` — `indicasr bench|summary|models|datasets|clean-cache`; HF cache
  redirected under the config cache dir so `clean-cache` really frees the SSD.

**Verify:**
```bash
make bench-smoke              # whisper-tiny × {hi,en} × 10 FLEURS clips
uv run indicasr summary <run-id>
make clean-cache
```

### 2026-07-14 — Audio decode hardening (datasets 5.x)

`datasets` ≥4 requires torchcodec+FFmpeg for audio decoding. Loaders now use
`Audio(decode=False)` and decode raw bytes via soundfile (librosa fallback) —
no system FFmpeg needed, one decode path for all datasets. Verified against
live FLEURS streaming (Hindi). Rationale in `project_understanding.md` §6.

### 2026-07-14 — Smoke-run findings: duplicate ids + warm-up (both fixed)

First live `make bench-smoke` surfaced two real issues:
1. **FLEURS reuses sentence ids across speakers** → the resume ledger keyed on
   dataset-native ids silently dropped duplicates (N=9 instead of 10). Fix:
   sample ids are now prefixed with the deterministic stream position.
2. **First timed clip absorbed model load + Metal shader compile** (13.6s p95
   outlier). Fix: one untimed warm-up inference on silence after `prepare()`.

Verified rerun: 20/20 samples, en p95 0.08s / hi p95 0.85s, total wall time
2:09 (< 5 min budget). Resume re-verified via
`indicasr bench --profile smoke --run-id <id>` → both slices skipped, 0 new
records.

**Smoke result (whisper-tiny, FLEURS, 10 clips/lang):**
| Lang | WER % | CER % | p50 | p95 | RTF |
|---|---|---|---|---|---|
| en | 16.02 | 7.79 | 0.05s | 0.08s | 0.006 |
| hi | 104.13 | 162.58 | 0.08s | 0.85s | 0.023 |

(whisper-tiny's Hindi numbers are legitimately terrible — it transliterates
into Latin/mixed script; that's the model, and exactly what the benchmark is
built to expose. Larger models in the full run will show the gradient.)

### 2026-07-14 — Test suite

- Unit (offline, fast): normalization (10 tests), metrics math (11), config
  (10), checkpoint/resume (5), audio preprocessing (6), registries + prefetch (7).
- Integration (`-m integration`): whisper-tiny × 5 real FLEURS Hindi clips
  end-to-end incl. resume-adds-nothing check.

**Verify:** `make test` (offline) · `make test-all` (includes integration).

---

### Phase 1 summary — delivered checklist

- [x] Repo scaffold, `pyproject.toml`, uv-based env, Makefile
- [x] Config system: one `config.yaml`, pydantic-validated, profiles, env overrides
- [x] Rich logging
- [x] `ASRModel` ABC + registry; plugins: mlx-whisper (tiny→large-v3), MMS, IndicWhisper (hf_whisper)
- [x] large-v3 gated behind `run.allow_large_models` with memory warning
- [x] Dataset loaders: FLEURS (open), Common Voice + IndicSUPERB (gated, implemented, disabled by default) — streaming + deterministic seeded subsets, no full dumps
- [x] Audio preprocessing: 16kHz mono, peak normalization, duration filtering
- [x] Metrics: WER/CER via jiwer with justified Indic normalization; latency p50/p95; RTF
- [x] Runner: sequential model loading, JSONL incremental checkpointing, crash-resume, prefetch pipeline, rich progress
- [x] `make clean-cache` (SSD hygiene)
- [x] pytest suite: 49 unit tests + integration test
- [x] `make bench-smoke` deliverable

**Current state:** Phase 1 complete, verified by user 2026-07-15.

---

## Phase 2 — Stratified Evaluation, Error Intelligence, Reports, API

### 2026-07-15 — Stratification engine

**Built:** `strata/` — energy-based SNR estimation (25ms frames, p90/p10
RMS ratio) → clean/moderate/noisy buckets; script-mixing code-switch
detection (Latin tokens in Indic text, acronym-tolerant, mislabel guard);
corpus-level style tags (`style:` per dataset in config). Strata are
computed in the loader while audio is in memory and stored in every result
record's metadata.

**Verify:** `uv run pytest tests/test_strata.py -v` (12 tests, offline).

### 2026-07-15 — LangGraph error categorizer (Ollama, qwen2.5:3b)

**Built:** `errors/` — jiwer-alignment span extraction (substitute/delete/
insert runs with context), closed 12-category taxonomy (word_boundary,
named_entity, matra_diacritic, transliteration_script, code_switch, …),
LangGraph graph: extract → classify (Ollama structured output) → validate →
retry-with-feedback ≤2 → salvage-aware fallback. Batched (6 spans/call),
JSONL-cached per record, resumable, keyed by prompt_version + llm model.
CLI: `indicasr categorize <run-id>`.

**Live-validated** on the Phase-1 smoke run: first pass surfaced two real
issues, both fixed — (1) Ollama's first call absorbs model load →
transport failures now skip-and-retry per record instead of aborting, and
(2) the 3B model returns partially-valid classification sets → validation
now salvages valid labels and retries only missing indices (fallback
'other' rate dropped from 14/26 spans to 0 — see next entry).

**Verify (needs Ollama):** `ollama pull qwen2.5:3b`, then
`uv run indicasr categorize <run-id>`. Mocked-LLM tests:
`uv run pytest tests/test_errors.py -v`.

### 2026-07-15 — Versioned JSON reports + FastAPI backend

**Built:** `report/` — pydantic `BenchmarkReport` (schema v1): rankings
(macro-averaged across languages, per dataset), summary rows, strata
breakdowns, error-category distributions; `indicasr report <run-id>` writes
`report.json`. `api/` — read-only FastAPI app: `/health`, `/runs`,
`/runs/{id}/report`, `/runs/{id}/report.json` (download),
`/runs/{id}/samples` (filter + paginate, worst-first),
`/runs/{id}/errors`; OpenAPI docs at `/docs`; path-traversal guard; CORS.
CLI: `indicasr serve`.

**Verify:**
```bash
uv run indicasr report <run-id>
uv run indicasr serve            # then open http://127.0.0.1:8000/docs
curl -s localhost:8000/runs | python3 -m json.tool
uv run pytest tests/test_report_api.py -v
```

### 2026-07-15 — Phase 2 deliverable run (demo-phase2)

Real benchmark: **whisper-tiny + whisper-base × hi/en/kn × 30 FLEURS
clips** (`--profile demo`, run id `demo-phase2`), fully categorized (369
error spans, 4.9% fallback rate) and reported. Findings along the way:

- whisper-base transiently failed mid-run (unauthenticated HF download
  flake); failure isolation kept tiny's results, resume completed base.
  Added a LOUD end-of-run "INCOMPLETE RUN" error listing failed models —
  a summary that silently omits a model reads as complete.
- Report strata populated: FLEURS is 79% clean / 21% moderate by our SNR
  estimate, zero code-switched (formal news text — the code-switch stratum
  activates with Common Voice).
- whisper-base > whisper-tiny on every language, as expected (en WER
  10.0% vs 16.4%); both are unusable on kn (>150% WER) — the gradient the
  bigger models will fill in.

**Verify:**
```bash
uv run indicasr summary demo-phase2
uv run indicasr report demo-phase2 && open results/demo-phase2/report.json
make serve   # then: curl -s localhost:8000/runs/demo-phase2/report | python3 -m json.tool | less
```

### Phase 2 summary — delivered checklist

- [x] Stratification engine (SNR noise buckets, code-switch detection, style tags) + 12 tests
- [x] LangGraph error categorizer: Ollama qwen2.5:3b, closed 12-category taxonomy, batched/cached/resumable, salvage-aware validation + 13 mocked-LLM tests — live-validated twice
- [x] Versioned JSON report schema (v1) + builder (`indicasr report`)
- [x] FastAPI backend: /health, /runs, report, samples (filtered/paginated), errors; OpenAPI docs; 10 contract tests
- [x] Design system spec drafted (docs/design_system.md) — **approved 2026-07-15**
      (via interactive demo rendered with real demo-phase2 data; user asked for
      Gujarati coverage + overflow fixes, both applied)
- [x] PDF report — `indicasr report <run-id>` renders report.pdf: ReportLab
      drawn natively from the design tokens (styles.py), Inter/JetBrains
      Mono/Noto Indic fetched once from Google Fonts into the cache,
      HarfBuzz shaping (`shapable=True`) so Devanagari/Gujarati/Kannada
      conjuncts render correctly; sections: cover, best-WER tiles, ranking
      bars, summary table, strata dot plot, error composition, worst-samples
      appendix. Offline fallback to built-in fonts (tests are offline).
- [x] Deliverable run: 2 models × 4 languages (hi/en/gu/kn), categorized
      (482 spans, 3.7% fallback) + reported (JSON + PDF) + served

**Current state:** Phase 2 COMPLETE (design approved, PDF delivered).
Verify the PDF: `uv run indicasr report demo-phase2 && open results/demo-phase2/report.pdf`

### 2026-07-15 — HF token integration + gated-dataset status

`.env` support added to the config loader (gitignored file, real env wins;
no python-dotenv dependency). Token verified (`LeoPanthera`, write scope —
a read-scope fine-grained token would be tighter hygiene). Findings:
- **Common Voice 17**: access granted, BUT the dataset is script-based and
  `datasets` ≥4 dropped script support; no parquet conversion exists
  upstream (checked `refs/convert/parquet` — absent). Needs a dedicated
  loader streaming the audio tarballs + transcript TSVs via
  `huggingface_hub` (planned with PRD FR-5/P1 work).
- **Kathbath (IndicSUPERB)**: terms not yet accepted — one click at
  hf.co/datasets/ai4bharat/kathbath while logged in as LeoPanthera.

### 2026-07-15 — Design system draft (approval gate)

`docs/design_system.md` drafted: Inter + JetBrains Mono + Noto Indic,
warm-gray neutrals, 4px spacing grid, borders-first elevation, 160ms
motion, fixed model→color mapping (Whisper family = ordinal blue ramp,
MMS = aqua, IndicWhisper = orange; CVD-validated ΔE 25.0/27.6 both modes),
chart-form table per data type. **PDF and dashboard code are blocked on
user approval of this document.**
