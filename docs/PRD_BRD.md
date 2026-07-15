# IndicASR-Bench — BRD & PRD

**Version 1.0 · 2026-07-15 · Status: Draft for approval**

This document exists because of a real finding: our first benchmark runs
produced WER numbers above 100% that read as noise. Investigation (§ A3)
showed they are not noise — they are three separable phenomena that the
product currently fails to separate. This BRD/PRD defines the business case
and the requirements to turn the benchmark from a scoreboard of opaque
numbers into an instrument that explains them.

---

# Part 1 — Business Requirements Document (BRD)

## B1. Problem statement

Over 1.5 billion people speak Indic languages, yet ASR quality for them
lags English dramatically — and, worse, **the gap is poorly measured**.
Published WERs for Indic languages are scattered across papers with
incompatible text normalization (danda handling, ZWJ stripping, and script
canonicalization each move WER by double digits), unreported sampling, and
no failure-mode analysis. A developer choosing a speech model for a Hindi
or Gujarati product today cannot answer basic questions:

1. Which open model is actually best for my language, on my kind of audio?
2. *Why* does a model fail — does it mishear, or does it hear correctly
   and write in the wrong script? (These need completely different fixes.)
3. Can I trust the number — what's the confidence interval, what was the
   normalization, can I reproduce it?

## B2. Business objectives

| # | Objective | Measure of success |
|---|---|---|
| O1 | Trustworthy, reproducible Indic ASR comparison | Any reported number regenerable from a config + seed; normalization documented and versioned |
| O2 | **Explainable** results — no black-box scores | Every headline WER decomposes into script / hallucination / lexical components; every aggregate drills down to inspectable samples |
| O3 | Actionable model guidance | A "which model should I use for language X" answer with evidence, incl. specialized (IndicWhisper, MMS) vs generalist (Whisper) |
| O4 | Zero-cost, local-first operation | Runs end-to-end on a 16GB Apple Silicon laptop; no paid APIs or hosting, ever |
| O5 | Portfolio/credibility value for the author | Interview-defensible docs; methodology a senior ML engineer would sign off on |

## B3. Stakeholders

| Stakeholder | Interest |
|---|---|
| Project owner (student) | Learning depth, interview defense, public portfolio artifact |
| App developers targeting Indic users | Model selection with evidence |
| ASR / speech researchers | Reproducible baselines, failure-mode taxonomy for low-resource languages |
| Open-source community | Extensible harness (single-file model/dataset plugins) |

## B4. Scope

**In scope:** local benchmarking of open ASR models (Whisper family, MMS,
IndicWhisper, pluggable others) across hi/gu/en/mr/kn on open datasets
(FLEURS; Common Voice & IndicSUPERB when user provides HF token); metric
computation with documented Indic normalization; failure-mode diagnostics;
LLM-assisted error categorization (local Ollama); JSON/PDF reports;
dashboard (Phase 3).
**Out of scope:** training or fine-tuning models; paid/cloud inference;
speech synthesis; streaming/real-time ASR; audio data collection.

## B5. Constraints & assumptions

- Hard: **zero cost** (no paid APIs/hosting), **16GB unified memory**
  (one model resident at a time), **512GB disk** (streamed dataset subsets
  only), fully local inference.
- Assumption: FLEURS read-news audio is *clean speech*; noise/accent/
  code-switch strata become fully meaningful only when Common Voice (gated)
  is enabled. Stated on every report.

## B6. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Misreading measurement artifacts as model quality (**realized** — see A3) | Users draw wrong conclusions; project credibility | R-series requirements below: diagnostics, decomposition, decode-config hygiene |
| Small-sample noise (n=30 demo runs) | Unstable rankings | Bootstrap CIs (FR-7); 200/lang defaults for citable runs |
| LLM categorizer mislabels | Wrong failure narrative | Closed taxonomy, validation, fallback rate tracked and reported (currently 3.7%) |
| Gated datasets unavailable | Strata thinly populated | Ship FLEURS-only mode honestly labeled; document token setup |

---

# Part 2 — Product Requirements Document (PRD)

## A1. Product vision

**The benchmark that tells you *why*, not just *how much*.** Every number
must be decomposable one level down, ending at real (reference, hypothesis)
pairs a human can read.

## A2. Personas

- **P1 — Priya, app developer** (Hindi voice notes app): wants "use model
  X, expect ~Y% WER on clean speech, watch out for Z" in five minutes.
- **P2 — Arjun, ML engineer**: wants per-stratum numbers, CIs, the exact
  normalization, and the decode config before he believes anything.
- **P3 — the author**: must be able to explain any number's provenance in
  an interview without hand-waving.

## A3. The evidence this PRD is built on (2026-07-15 investigation)

Run `demo-phase2` (whisper-tiny/base × hi/en/gu/kn × 30 FLEURS clips)
reported Indic WER between 121% and 180%, English 10–16%. Per-sample
analysis of all 240 records found:

1. **Script drift dominates — it is not "mishearing".** 119/120 Indic
   hypotheses per model were in the wrong script. whisper-base transcribed
   Hindi audio nearly perfectly *in Urdu script* (Hindi and Urdu are the
   same spoken language): REF "ऐसा माना जाता है कि पेरिस के…" → HYP
   "ایسا مانا جاتا ہے کہ پیرس کی…". Strict WER scores this ~100% wrong.
   whisper-tiny drifts to Latin transliteration ("Channanda Root Pair" for
   "चुनिंदा रूट पर") and occasionally to outright English translation.
2. **Hallucination loops inflate WER past 100%.** 2–5 clips per Indic
   slice degenerate into repetition ("15.00.000.000…", "BLOGING
   1.1.2.2.2…"). Root cause is partly **our own decode config**: we forced
   `temperature=0.0` with no fallback ladder for determinism; stock
   Whisper uses a temperature+compression-ratio fallback precisely to
   escape these loops.
3. **Controlled experiment:** adding a Devanagari `initial_prompt` (script
   anchor) to whisper-base on Hindi dropped per-clip WER by 20–50 points
   (107→57, 112→88, 100→75, 100→83) and produced human-auditable
   Devanagari output.
4. **The models that would anchor the story haven't run yet**: IndicWhisper
   (Vistaar fine-tunes) and MMS are implemented but unexercised; published
   results suggest ~10–20% Hindi WER for IndicWhisper — the
   specialized-vs-generalist contrast is the benchmark's core narrative.

**Conclusion:** the platform measured correctly but *explained nothing* —
by strict-WER standards the numbers are right, and still nearly useless
for a reader. That is the product gap.

## A4. Goals / non-goals

**Goals:** G1 decompose every score into failure modes; G2 fix decode
hygiene so we benchmark models, not our own misconfiguration; G3 run the
full model matrix incl. Indic-specialized models; G4 make every aggregate
drillable to examples; G5 statistical honesty (CIs, n, caveats).
**Non-goals:** improving the models themselves; leaderboard-chasing SOTA;
supporting non-Indic languages beyond English-as-baseline.

## A5. Functional requirements

Priority: **P0** = required before any number is shown publicly ·
**P1** = required for Phase 3 launch · **P2** = fast-follow.

### FR-1 (P0) Per-sample diagnostics
Every result record gains a `diagnostics` block computed at scoring time:
- `script_dist`: share of hypothesis letters per detected script
  (devanagari / gujarati / kannada / latin / arabic / other)
- `script_match`: hypothesis majority-script == reference script
- `loop_score`: repeated-token ratio; `looped` = score > threshold (config)
- `len_ratio`: hypothesis/reference char ratio (`blowup` if > 2.5×)
- `empty`: hypothesis empty after normalization
Acceptance: fields present in results.jsonl for every new record; schema_version bumped; unit tests cover Urdu-script, Latin-drift, loop, and clean cases.

### FR-2 (P0) Decode hygiene for Whisper models
- Restore mlx-whisper's default temperature fallback ladder +
  compression-ratio/logprob thresholds (kills loops); config-exposed;
  determinism tradeoff documented (fallback triggers only on degenerate
  outputs).
- Config flag `condition_on_previous_text: false` default for ≤30s clips.
Acceptance: loop rate on demo-phase2 rerun < 1/30 per slice (was up to 5/30).

### FR-3 (P0) Script anchoring (validated 2026-07-15)
Per-language `initial_prompt` for Whisper-family models (config-driven,
default on, one-line disable for ablation). Native-script anchor sentence
per language.
Acceptance: wrong-script rate on hi/gu/kn with whisper-base < 30% (from ~100%); ablation runnable via config.

### FR-4 (P0) Score decomposition in reports
Report (JSON, PDF, dashboard) shows, per model×language:
`WER (raw)` · `wrong-script %` · `looped %` · `WER on script-matched,
non-looped subset` (labeled "lexical WER", the "did it hear right" number).
Rankings remain on raw WER; decomposition sits beside it. No number
without its n.
Acceptance: a reader can answer "is this model mishearing or mis-writing?" from the report alone.

### FR-5 (P1) Full model matrix run
whisper-tiny→medium + MMS + IndicWhisper × all 5 languages × ≥100
FLEURS clips, categorized, reported. This is the first *citable* run and
the README/dashboard centerpiece (specialized vs generalist narrative).

### FR-6 (P1) Transliteration-aware supplementary metric
For wrong-script hypotheses, transliterate to reference script
(Aksharamukha or indic-transliteration; Urdu→Devanagari best-effort) and
report `WER_translit` as a clearly-labeled diagnostic (never the headline).
Quantifies "how much was purely script".

### FR-7 (P1) Statistical honesty
Bootstrap 95% CIs on corpus WER/CER (1k resamples over utterances);
shown as intervals in reports; strata rows with n < 10 render greyed with
an "insufficient n" tag instead of a number.

### FR-8 (P1) Plain-language run narrative
A generated "What this run says" section (local Ollama, from the computed
diagnostics — the LLM formats *our* numbers, it does not invent analysis):
3–6 sentences, embedded in report.json, PDF page 1, dashboard header.

### FR-9 (P2) Example-grounded reporting
PDF/dashboard error sections show 1–2 real (REF, HYP) pairs per top error
category, not just counts. Dashboard sample browser with diagnostics
filters (`wrong-script only`, `loops only`, …).

### FR-10 (P2) Categorizer taxonomy upgrade
Add `script_mismatch` as a first-class category (currently smeared across
`transliteration_script`/`other`); pre-classify mechanically detectable
categories (script, loops) with rules before the LLM sees spans — cheaper
and more reliable; LLM handles the genuinely semantic ones.

## A6. Success metrics (product-level)

| Metric | Target |
|---|---|
| Unexplained WER>100% rows in a default report | 0 (all carry decomposition) |
| Wrong-script rate, whisper-base × hi, defaults | <30% (baseline ~100%) |
| Loop rate per slice, defaults | <3% (baseline up to 17%) |
| Categorizer fallback-to-'other' | <5% (currently 3.7% — hold) |
| Time for P1-persona to answer "which model for Hindi" | <5 min from README/dashboard |

## A7. Release plan

- **R1 "Explainability" (P0, next):** FR-1…4 + demo rerun + docs. This
  precedes and reshapes Phase 3's dashboard (decomposition becomes the
  primary view).
- **R2 "The real run" (P1):** FR-5…8, overnight full-matrix run.
- **R3 "Polish" (P2):** FR-9…10, folded into Phase 3 deliverables.

## A8. Open questions (owner input wanted)

1. FR-5 full-matrix run is ~6–10h wall-clock on the M5 (mostly
   whisper-medium + MMS download/inference) — run overnight, or trim to
   3 languages first?
2. Headline metric for the README: raw WER (strict, comparable to
   literature) with decomposition beside it — agreed? (Recommended.)
3. Is Urdu-script output "wrong" for your use cases? (For a Hindi keyboard
   app: yes. For a call-center transcriber with Urdu-literate staff:
   maybe not.) Current stance: wrong for headline WER, quantified
   separately — confirm.
