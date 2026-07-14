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

## 13. Known limitations / explicit cuts (Phase 1)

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
