# IndicASR-Bench — Project Understanding (Interview Defense)

Organized by system component. For every choice: what, why (with rejected
alternatives), how it works, what breaks without it, and likely interview
questions with strong answers.

---

## 1. Inference engine choice: mlx-whisper (not openai-whisper / faster-whisper)

**What:** All Whisper-family models run through `mlx-whisper`
(Apple's MLX framework port of Whisper).

**Why, vs the alternatives:**

| Option | Verdict | Reason |
|---|---|---|
| `openai-whisper` (PyTorch) | rejected | MPS backend works but is markedly slower than MLX for Whisper on M-series; fp16 support on MPS is patchy; higher memory overhead from PyTorch allocator. |
| `faster-whisper` (CTranslate2) | rejected | CTranslate2 has **no Metal/GPU backend** — on macOS it runs CPU-only (int8 helps, but the M5 GPU sits idle). Great on NVIDIA, wrong tool here. |
| `whisper.cpp` | rejected | Fast, but C++ binary integration + Python bindings add build friction; no clean single-file plugin path; MLX is comparably fast on M-series and pure Python. |
| `mlx-whisper` | **chosen** | Native Metal execution via MLX; unified memory means zero-copy between "CPU" and "GPU" arrays; lazy weight loading; models published pre-converted under `mlx-community/*`; pip-installable pure-Python API. |

**How it works:** MLX is Apple's array framework with lazy evaluation and a
Metal backend. `mlx_whisper.transcribe(audio, path_or_hf_repo=...)` pulls the
converted weights from the HF repo (cached), runs the standard Whisper
seq2seq decode. We pass `temperature=0.0` → pure greedy decoding →
deterministic output.

**What breaks if swapped:** Swapping to PyTorch Whisper roughly 2–4× slows
the benchmark wall-clock and increases peak memory; swapping to
faster-whisper abandons the GPU entirely on this machine.

**Interview Qs:**
- *"Why is unified memory an advantage here?"* — No host↔device copies: the
  16GB pool is shared, so a 3GB model + audio buffers don't exist twice. It's
  also the reason we must be strict about sequential model loading — CPU and
  GPU allocations compete for the same 16GB.
- *"Why not batch multiple audio clips through Whisper at once?"* —
  Whisper's 30s log-mel context means batching pads everything to the same
  length; on a single M-series GPU queue with memory as the binding
  constraint, prefetching I/O and keeping the GPU saturated serially is the
  better trade.

## 2. Model plugin architecture (`ASRModel` ABC + registry)

**What:** `models/base.py` defines `ASRModel` with three methods —
`prepare(language)`, `transcribe(audio, sr, language)`, `unload()` — and a
`@register_model("type_key")` class decorator populating a registry dict.
`config.yaml` entries carry a `type` field that selects the plugin class.

**Why:** Requirement: "adding a new model is a single-file plugin". The
registry decouples config from code — a new engine is one file with one
decorated class; no edits to the runner, CLI, or config parser.
Alternatives rejected: entry-points/importlib plugin discovery (overkill for
a benchmark, adds packaging ceremony), if/elif factory (every new model
touches shared code — merge conflicts, violates open/closed).

**Why `prepare(language)` exists separately from `__init__`:** three real
model shapes must fit one interface:
1. One multilingual checkpoint (mlx Whisper) → `prepare` just records the language.
2. One trunk + per-language adapters (MMS) → `prepare` swaps adapters in place.
3. Per-language checkpoints (IndicWhisper/Vistaar) → `prepare` frees the old
   checkpoint and loads the new one.
The runner doesn't know which shape it has — it calls `prepare(lang)` before
each (dataset, language) slice and the model does the right thing.

**What breaks if removed:** Without `unload()` + the runner's
`free_accelerator_memory()`, the second model loads while the first still
holds GBs → swap-death on 16GB.

**Interview Qs:**
- *"How would you add NVIDIA Parakeet or a cloud ASR?"* — One file:
  `@register_model("parakeet")`, implement the three methods, add a config
  entry. The runner, metrics, checkpointing are untouched.
- *"Why an ABC and not a Protocol?"* — The ABC also carries shared behavior
  (`resolve_repo`, constructor storing config); Protocol would only give
  static duck-typing. Registration needs a concrete class anyway.

## 3. Memory management on 16GB unified memory

**What:** Strictly sequential model loading. After each model:
`unload()` → drop references → `gc.collect()` → `torch.mps.empty_cache()` →
`mx.clear_cache()` → `gc.collect()`.

**Why sequential:** Whisper-medium is ~3GB in fp16; MMS-1b ~4GB fp32;
macOS + Python + caches consume several GB. Two models resident
simultaneously exceeds comfortable headroom and macOS starts compressing/
swapping — which silently destroys latency measurements (RTF numbers become
garbage). Correct benchmarks require a quiet memory profile.

**Why both cache clears:** PyTorch-MPS and MLX keep separate allocator
pools; releasing Python references returns memory to *the pool*, not the OS.
`empty_cache()`/`clear_cache()` return it to the OS so the next framework
can claim it.

**Whisper large-v3 gating:** ~3.1GB weights (fp16) + KV cache + mel buffers
approaches the practical ceiling with anything else running. Implemented,
but `run.allow_large_models: false` by default; the runner logs an explicit
warning naming the flag. Default ceiling is whisper-medium.

**Interview Qs:**
- *"Why do latency numbers go bad before you OOM?"* — macOS memory
  compression and swap kick in under pressure; the process doesn't crash, it
  just stalls unpredictably — p95 latency inflates and RTF becomes
  machine-state-dependent instead of model-dependent.

## 4. Indic text normalization (the WER-critical part)

**What (`metrics/normalize.py`), in order:**
1. **Unicode NFC** — Devanagari has dual encodings (precomposed क़ U+0958 vs
   क + nukta); NFC canonicalizes so canonically-equivalent strings compare
   equal. NFKC rejected: it also folds compatibility characters (changes
   visible text, too aggressive for scoring).
2. **Zero-width stripping** (ZWNJ U+200C, ZWJ U+200D, ZWSP, soft hyphen,
   BOM) — these control glyph shaping, not pronunciation. Corpus references
   use them inconsistently; ASR output rarely emits them → keeping them
   creates phantom "errors" between visually identical strings.
3. **Punctuation removal by Unicode category `P*`** — catches Latin
   punctuation AND danda । (U+0964) / double danda ॥ (U+0965) (both
   category Po) plus everything Gujarati/Kannada share. Replaced with a
   space, not deleted, so "पहला।दूसरा" splits into two tokens instead of
   fusing into a fake compound.
4. **Lowercase** — only cased scripts are affected; Brahmic scripts are
   caseless so it's a no-op for Indic text. Standard for English WER.
5. **Whitespace collapse.**

**Deliberate non-choices:**
- **No number spoken-form normalization** ("2" ↔ "दो"): requires per-language
  inverse text normalization; a partial version biases WER unpredictably.
  Documented, revisitable.
- **No indic-nlp-library dependency:** it does script-level canonicalization
  we get from NFC, plus lossy operations (nukta variants) we don't want
  applied silently. Our needs are narrow and auditable in ~40 lines.

**Symmetry rule:** reference and hypothesis pass through the *same*
function. Asymmetric normalization is a classic way to fake better WER.

**Interview Qs:**
- *"Why does WER change materially with normalization?"* — Example: reference
  "मैं घर जा रहा हूँ।" vs hypothesis "मैं घर जा रहा हूँ" is 1 error in 5 words
  (20% WER) un-normalized, 0% normalized. Danda and ZWNJ artifacts are
  pervasive in Indic corpora — un-normalized Indic WER can be inflated by
  double-digit percentages.
- *"WER vs CER for abugidas?"* — A Devanagari word is few "words" but many
  codepoints; one wrong matra = 100% word error but ~10% char error. For
  morphologically rich, agglutinative-leaning languages (Kannada especially),
  CER is more stable and cross-language comparable; WER remains the headline
  metric for comparability with literature. We report both.

## 5. Metrics engine (jiwer; pooling vs averaging)

**Why jiwer:** battle-tested C-accelerated (RapidFuzz) Levenshtein
alignment; hand-rolled WER is easy to get subtly wrong (alignment ties,
multiple-sequence pooling) and impossible to cite. Rejected:
`torchmetrics.text` (drags torch into the metrics layer),
`evaluate`/`sacrebleu` (heavier, same underlying math).

**Corpus WER = pooled, not averaged:** `corpus_wer` concatenates edit
operations over normalized pairs (jiwer list mode): Σedits / Σref-words.
Mean-of-per-sample-WERs overweights short utterances (a 1-word error in a
2-word clip counts like 50 errors in a 100-word clip). Per-sample WERs are
still stored in the JSONL for distribution analysis in Phase 2.

**Latency/RTF:** wall-clock (`time.perf_counter`) around `transcribe()`
only — preprocessing excluded (it's overlapped and identical across models).
RTF = Σlatency / Σaudio-duration; <1.0 = faster than realtime. p50/p95 by
linear interpolation (numpy-compatible), implemented without numpy to keep
the metrics module dependency-light.

**Empty-edge policy:** empty reference after normalization → sample skipped
and logged (WER undefined); empty hypothesis with non-empty reference →
WER=CER=1.0.

## 6. Dataset strategy (streaming, determinism, gating)

**What:** All loaders use HF `datasets` `streaming=True`, then
`.shuffle(seed, buffer_size=2000)` and take N samples.

**Why streaming + seeded buffer shuffle:** never downloads a full corpus
(512GB SSD constraint); the buffered shuffle gives a *deterministic* subset
that isn't just "first N rows of shard 0" (HF shards are often ordered by
speaker/upload batch — first-N is a biased sample). Same seed → same subset
→ reproducible and resumable runs.

**Why FLEURS is the default/smoke source:** the only one of the three that
is ungated (no HF token, no terms acceptance) — `make bench-smoke` must work
on a fresh clone with zero setup. Common Voice 17 and Kathbath (IndicSUPERB)
loaders are implemented and tested for extraction logic but ship disabled
with instructions (accept terms, `export HF_TOKEN=...`, flip `enabled`).

**Why we decode audio bytes ourselves (`Audio(decode=False)`):** since
`datasets` 4.x, HF's built-in audio decoding requires `torchcodec`, which in
turn needs FFmpeg shared libraries on the host — an install-time landmine on
a fresh Mac. We instead request raw bytes and decode with `soundfile`
(libsndfile is bundled in its wheel; handles WAV/FLAC/OGG/MP3) with a
`librosa.load` fallback for exotic codecs. One decode path for every
dataset, zero system dependencies. Tradeoff: we re-implement ~15 lines HF
would do for us; acceptable for the portability win.

**Schema tolerance in IndicSUPERB loader:** AI4Bharat uploads vary in column
naming; extraction tries known text/id field candidates and raises a
descriptive error listing actual columns rather than KeyError-ing blind.

**Interview Qs:**
- *"Is first-N-after-shuffle statistically sound?"* — With buffer 2000 and
  N≤500 per language/stratum it decorrelates from upload order; it is not a
  uniform draw over the full split, and that's an accepted, documented trade
  for bounded network/disk. The seed is in `run_meta.json` for exact reruns.

## 7. Audio preprocessing pipeline

Mono mixdown (mean over the short axis — handles both (C,S) and (S,C)) →
soxr resample to 16kHz (librosa's default engine; higher quality than
scipy's polyphase at comparable speed) → duration gate 1–30s (sub-1s clips
give degenerate WER; >30s exceeds Whisper's context and the memory budget)
→ peak normalize to −3dBFS (levels differ wildly across corpora; MMS's CTC
is amplitude-sensitive; −3dB leaves headroom against clipping after
resample ringing). Every model sees byte-identical input for a given
sample — fairness requirement.

## 8. Checkpointing & resume (JSONL, not SQLite)

**What:** `results/<run_id>/results.jsonl`, one self-contained JSON record
per scored sample, flushed after every append. On startup the checkpoint
reads existing lines into a done-set keyed by
`(model, dataset, language, sample_id)`; the runner skips done keys, and
skips whole (model×dataset×language) slices without touching the network
when the done-count already meets the quota.

**Why JSONL over SQLite:** single writer, append-only, no queries during the
run. Crash safety = "a torn final line", which the loader detects and
drops (that one sample is simply redone). Bonus properties SQLite lacks:
`jq`/`grep`-able, streamable, diffable, no locking or migration machinery.
SQLite would win with concurrent writers or in-run queries — we have
neither. Rejected: Parquet (not appendable), pickle (opaque, unsafe).

**Why `schema_version` on every record:** Phase 2's report generator can
evolve the schema and still consume old runs unambiguously.

**`run_meta.json`:** full config snapshot + seed + platform + package
version per run — a benchmark number you can't reproduce is a rumor.

## 9. Runner design (sequential models, prefetch pipeline)

**Execution shape:** models outermost (load once, free once — loading is
the expensive operation), then dataset×language slices, then samples.

**"Async" as implemented — a deliberate interpretation:** the spec says
async with parallel segment processing "where memory allows". True parallel
*inference* on one M-series GPU with 16GB shared memory is a pessimization
(queue contention + doubled buffers). What actually overlaps usefully is
I/O: `runner/prefetch.py` runs the dataset iterator (network streaming +
decode + resample) on a background thread into a bounded queue
(depth = 2×prefetch_workers) while the GPU transcribes. Backpressure caps
in-flight preprocessed audio. asyncio was rejected because neither HF
streaming nor the inference libs expose awaitable APIs — it would be
threads wearing an async costume.

**Sample identity (learned the hard way):** dataset-native ids are not
unique — FLEURS assigns one id per *sentence*, and the same sentence is read
by up to three speakers. Keying the resume ledger on native ids silently
deduplicated real samples (first smoke run yielded 9/10). Sample ids are
therefore `"<stream position>-<native id>"`; the stream position is
deterministic because the seeded shuffle fixes iteration order, so resume
alignment survives restarts.

**Warm-up inference:** after `prepare()`, the runner transcribes one second
of silence untimed. Without it, the first measured clip absorbs weight
loading and Metal shader compilation (observed: 13.6s vs 0.85s p95 on the
same slice) — that's benchmarking the loader, not the model.

**Failure isolation:** a model that fails to load/run logs the full
traceback and the run continues with the next model; everything scored so
far is already on disk. Per-sample transcription failures are logged and
*not* checkpointed, so resume retries them.

## 10. Config system (pydantic + one YAML)

Single `config.yaml` validated by pydantic v2 models with cross-field
checks (duration window sanity, unique names, repo-or-repos required).
Profiles (`smoke`) narrow the full config by *disabling* non-listed
models/datasets — the same code path always runs, so smoke tests exercise
production logic. Env overrides only for environment-specific things
(cache/results dirs, HF token, log level) — sample counts and model lists
stay in reviewable YAML. Rejected: Hydra/OmegaConf (composition machinery
this project doesn't need), argparse-only (not reviewable/persistent),
pydantic-settings (still wants a file backend for nested structures).

**HF cache redirection:** the CLI sets `HF_HOME` under the configured cache
dir (unless the user already set it), so model weights AND datasets land in
one place and `indicasr clean-cache` genuinely frees the SSD.

## 11. Model-specific notes

**MMS (`facebook/mms-1b-all`):** wav2vec2-CTC trunk + per-language adapter
weights, selected by ISO 639-3 code (config maps hi→hin etc.). Trunk loads
once; language switches are `tokenizer.set_target_lang` +
`model.load_adapter` — cheap, memory-neutral. fp32 on MPS (fp16 CTC on MPS
has known numeric issues). Greedy argmax CTC decode = deterministic.

**IndicWhisper = Vistaar checkpoints:** AI4Bharat/SPRING-Lab published
per-language Whisper-medium fine-tunes (HF `vasista22/whisper-<lang>-medium`)
trained on the Vistaar collection (10.7k hours). No English checkpoint —
config simply omits `en`, and `supports_language` excludes it from the run
matrix. The plugin (`hf_whisper`) is generic: any HF Whisper fine-tune
benchmarks with a config entry only. Repo IDs are config, not code — if a
better IndicWhisper release appears, it's a YAML edit.

**Determinism across all three:** greedy decoding everywhere (T=0 /
`do_sample=False, num_beams=1` / CTC argmax) + fixed seeds + fixed subset
selection ⇒ bit-stable hypotheses run-over-run.

## 12. Testing strategy

Unit tests are offline and fast (<5s): metrics math with hand-computable
cases (including matra-level CER), normalization invariants (NFC dual
encodings, danda, ZWNJ, token fusion), config validation/profile edge
cases, checkpoint torn-line recovery, prefetch ordering/exception/overlap.
The integration test (marked, excluded from `make test`) runs whisper-tiny
on 5 real FLEURS Hindi clips end-to-end and asserts the resume property
(second run adds zero records). CER<0.9 assertion rather than WER — tiny's
Hindi WER is legitimately terrible; CER bounds "is it transcribing at all".

## 14. Stratification engine (Phase 2)

**SNR estimation (`strata/snr.py`):** no corpus we use ships per-clip SNR,
so it's estimated: 25ms/10ms short-time RMS; noise floor = p10 frame
energy (speech pauses expose background), speech level = p90; SNR =
20·log10(p90/p10). Buckets: clean ≥20dB, noisy ≤10dB, moderate between.
*Known failure modes (documented, accepted):* non-stationary babble that
never pauses inflates the floor (SNR underestimated); pause-free clips do
the same. Alternatives rejected: WADA-SNR (better calibrated but needs a
reference implementation dependency for marginal bucket-level gain), a
neural VAD (a model download + inference pass per clip for a 3-way label).

**Code-switch detection (`strata/codeswitch.py`):** script mixing as the
primary signal — Unicode block classification per token; foreign-script
word tokens ≥2 and ≥10% of scored tokens ⇒ code-switched. ALL-CAPS
acronyms (NASA, ISRO) excluded; 100%-foreign text is treated as a
mislabeled sample, not switching. *Honest limitation:* romanized Hinglish
("main ghar ja raha hoon") is invisible to script analysis — catching it
needs token-level LID; our corpora transcribe Indic in native script, so
precision-over-recall is the right trade.

**Why strata are computed in the loader:** SNR needs the waveform; audio
is never stored (disk constraint), so annotating at load time — while the
decoded clip is in memory — is the only free moment. Annotations ride in
`record.metadata` so the report layer can group without re-decoding.

**Interview Qs:** *"Why not stratify post-hoc?"* — you'd have to re-stream
every clip from HF (network-bound, slow) or store audio (disk-bound).
Metadata-at-ingest is O(0) extra I/O.

## 15. Error categorizer (LangGraph + Ollama)

**Model choice — qwen2.5:3b over llama3.2:3b:** (a) markedly stronger
multilingual training coverage including Indic scripts — the classifier
must *read Devanagari/Gujarati/Kannada spans*; (b) better
instruction-following and JSON-schema adherence at the 3B scale;
(c) same memory class (~2GB Q4). Both are free pulls; swapping is one
config line (`categorizer.model`).

**Why the LLM sees alignment spans, not raw transcripts:** jiwer's
Levenshtein alignment extracts substitute/delete/insert runs with ±3 words
of context. A 3B model asked to diff two Hindi sentences itself will
hallucinate differences; asked "this exact span changed — which of these
12 categories?" it is reliable. It also pins every label to a concrete
edit operation (auditability) and keeps prompts small (batches of 6).

**Graph design:** extract → classify → validate, with two cycles:
retry-with-feedback (validate appends the failure reason to the next
prompt) and a salvage-aware fallback. State is a TypedDict flowing through
nodes; each node is a pure-ish function unit-testable without LangGraph
running anything. **LangGraph's checkpointer is deliberately unused** —
resume granularity is one result record, handled by the same JSONL-ledger
pattern as the benchmark runner (one resume mechanism to explain, not two).

**Live-run lessons (both fixed, both tested):**
1. *All-or-nothing validation was wrong for 3B models.* qwen frequently
   returns 5 of 6 requested classifications. v1 discarded the response and
   eventually labeled everything "other" (14/26 spans!). v2 salvages valid
   labels, retries listing only missing indices, and the fallback fills
   only what's still missing. Fallback rate on the same data: 0.
2. *Transport failures must not abort the run.* Ollama's first call
   absorbs weight loading (can exceed a polite timeout). Per-record
   try/except skips-and-continues (record stays un-done → retried on
   resume); 5 consecutive failures aborts with a "is Ollama healthy" error.

**Determinism:** temperature 0 + fixed seed in Ollama options; Ollama
structured outputs (`format`=JSON schema) make responses parse by
construction; validate still defends (defense in depth — schema constrains
shape, not span-index correctness).

**Interview Qs:** *"Why not classify with rules instead of an LLM?"* —
matra_diacritic and word_boundary are partially rule-detectable
(codepoint diffs), but named_entity/technical_term/code_switch need world
knowledge. The design allows a rules-first pre-pass later (add a node
before classify that short-circuits obvious categories — cheap LangGraph
extension). *"Why is 'other' rate a KPI?"* — it's the categorizer's
honesty metric: fallback inflates it mechanically, so we log fallback
separately from genuine-other.

## 16. Report schema & aggregation (Phase 2)

Pydantic `BenchmarkReport`, `report_schema_version = 1` at the top.
Consumers (API, dashboard, PDF) parse by version — old runs stay readable
forever. Rankings macro-average corpus WER across languages per (model,
dataset): every language counts equally, so a model can't buy rank by
being great at English. Strata rows re-pool WER *within* each bucket using
the same jiwer pooling as headline numbers — a stratum WER is computed
identically to a corpus WER, just on a subset. Error breakdowns count
category occurrences per (model, language) from errors.jsonl.

## 17. FastAPI backend

App-factory pattern (`create_app(cfg)`) so tests construct isolated apps
against tmp dirs — no global state. Read-only by design (GET-only CORS):
the API serves precomputed JSONL/JSON from disk and never triggers
inference, which is exactly what the HF Spaces free tier can host
(Phase 3). `report.json` acts as a materialized view (built on first
request, `?rebuild=true` to refresh after categorization). Path traversal
guarded before any filesystem access. Contract tests hit every endpoint
with a synthetic run fixture, including the 400/404 paths.

## 18. Design system (docs/design_system.md, awaiting approval)

Load-bearing decisions: **model→color is a fixed global mapping** (color
follows entity, never rank — filtering can't repaint survivors); the
Whisper family gets an *ordinal blue ramp* because it is genuinely ordered
(size), while MMS/IndicWhisper get own hues (aqua/orange) — the set is
CVD-validated (worst adjacent ΔE 25.0 light / 27.6 dark, target ≥12).
Languages are structural (panels/rows), never color-coded — two competing
categorical mappings in one chart forces a rainbow. Inter + JetBrains
Mono + Noto Indic are all SIL-OFL (zero cost). Dark mode uses re-stepped,
re-validated data colors, never an automatic flip.

## 19a. PDF report generator (post-design-approval)

**ReportLab-native drawing, not matplotlib embedding** (deviation from the
spec's suggestion, deliberate): the approved design fixes exact hex tokens,
hairline weights, rounded data-ends, and type — drawing with ReportLab
primitives applies those verbatim, while matplotlib would add a second
text/color engine to fight and a heavyweight dependency. The cost is ~150
lines of layout code (cursor-based `_Page` with automatic page breaks and
orphan-heading protection).

**Indic shaping:** ReportLab 5.x supports HarfBuzz shaping via
`TTFont(..., shapable=True)` + uharfbuzz. Without it, Devanagari matras
and conjuncts render decomposed (a classic ReportLab failure). Verified
visually on the demo run's appendix (hi/gu/kn worst samples).

**Fonts at zero cost, zero repo bloat:** static TTFs (Inter, JetBrains
Mono, Noto Sans Devanagari/Gujarati/Kannada — all SIL-OFL) are resolved
through the Google Fonts CSS API with a plain-curl User-Agent (returns
`truetype` URLs), downloaded once into the cache dir, and registered.
Offline fallback: built-in Helvetica/Courier with a loud warning — layout
survives, shaping doesn't. Tests monkeypatch the fetcher, so CI never
touches the network.

**Interview Qs:** *"Why does Indic text break in most PDF generators?"* —
PDF text drawing takes glyph sequences; complex scripts need OpenType
shaping (GSUB/GPOS) to map codepoints to correct conjunct glyphs and
reposition matras. Libraries that skip HarfBuzz emit nominal glyphs —
readable Latin, broken Devanagari.

## 19. Known limitations / explicit cuts (Phase 2)

- PDF report: **deliberately not built yet** — hard-gated on design-system
  approval per project protocol.
- SNR and code-switch detectors are heuristics with documented failure
  modes (see §14); thresholds are config, not code.
- Accent stratification only materializes for corpora with accent metadata
  (Common Voice); FLEURS-only runs have `accent: null` and no accent rows.
- The categorizer classifies every errorful record; there is no sampling
  cap yet — a 200-clip × 7-model full run means a few thousand LLM calls
  (hours on a 3B local model). A `--sample` cap is a Phase 3 candidate.
- `/runs/{id}/errors` returns the raw ledger (fine for tens of KB; would
  paginate before a dashboard ships).

## 20. Known limitations / explicit cuts (Phase 1)

- Common Voice & IndicSUPERB loaders unexercised against live gated repos
  until the user provides `HF_TOKEN` (extraction logic unit-testable, field
  candidates schema-tolerant).
- No VAD/long-form chunking: clips are gated to ≤30s instead. Fine for
  benchmark corpora; a real-world long-form mode would need chunking (Phase
  2+ candidate).
- Latency measured per-clip including model-internal mel computation —
  consistent across models, but not a pure "decoder speed" metric.
- `mlx_whisper` model cache clearing pokes a private attr (with fallback to
  gc) — pinned-version acceptable, noted for review on upgrades.
