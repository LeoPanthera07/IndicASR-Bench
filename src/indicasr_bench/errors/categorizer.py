"""LangGraph error categorizer: (reference, hypothesis, language) → taxonomy.

Graph shape (one invocation per result record):

    extract ──(no spans)──────────────► END
       │
       ▼
    classify ──► validate ──(ok)──────► END
       ▲             │
       └─(retry w/ feedback, ≤N)─┘
                     │
                     └─(retries exhausted)─► fallback («other») ─► END

Why LangGraph at all (vs a plain loop): the retry-with-feedback cycle is a
real graph edge, state transitions are explicit and unit-testable per node,
and Phase 2+ extensions (per-category confidence node, second-opinion model)
are add-a-node changes. We deliberately do NOT use LangGraph's checkpointer:
resume granularity is "one result record", handled by our own JSONL ledger —
the same mechanism the benchmark runner uses, one pattern everywhere.

The LLM runs locally via Ollama (default `qwen2.5:3b`), temperature 0, with
Ollama's structured-output mode (`format` = JSON schema) so responses parse
by construction in the common case; the validate node still defends against
out-of-taxonomy labels and bad span indices.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from indicasr_bench.config import BenchConfig, CategorizerConfig
from indicasr_bench.errors.alignment import ErrorSpan, extract_error_spans
from indicasr_bench.errors.taxonomy import (
    ERROR_CATEGORIES,
    ClassifiedError,
    SpanClassification,
)
from indicasr_bench.log import console, get_logger
from indicasr_bench.runner.checkpoint import load_records

log = get_logger(__name__)

ERRORS_SCHEMA_VERSION = 1

# Injected LLM callable: (system_prompt, user_prompt) -> raw JSON string.
# Tests swap this for a stub; production wires it to Ollama.
LlmFn = Callable[[str, str], str]


class CategorizerState(TypedDict, total=False):
    reference: str
    hypothesis: str
    language: str
    spans: list[ErrorSpan]
    classifications: list[ClassifiedError]
    invalid_reason: str | None
    retries: int


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

_LANG_NAMES = {"hi": "Hindi", "gu": "Gujarati", "en": "English", "mr": "Marathi", "kn": "Kannada"}


def build_system_prompt() -> str:
    cats = "\n".join(f"- {name}: {desc}" for name, desc in ERROR_CATEGORIES.items())
    return (
        "You classify ASR (speech recognition) errors in Indic languages. "
        "You are given numbered error spans from an alignment between a "
        "reference transcript and an ASR hypothesis. Assign EXACTLY ONE "
        "category to each span, from this closed list:\n\n"
        f"{cats}\n\n"
        "Respond with JSON only: "
        '{"classifications": [{"span_index": <int>, "category": "<name>", '
        '"rationale": "<one short sentence>"}]}. '
        "Include every span index exactly once. Use only the listed category names."
    )


def build_user_prompt(state: CategorizerState) -> str:
    lang = _LANG_NAMES.get(state["language"], state["language"])
    n = len(state["spans"])
    lines = [
        f"Language: {lang}",
        f"There are exactly {n} spans. Return exactly {n} classifications, "
        f"one for each span_index 0..{n - 1}.",
        "",
    ]
    for i, span in enumerate(state["spans"]):
        lines.append(f"Span {i} [{span.op}]")
        lines.append(f"  reference: {span.ref_words or '(nothing)'}")
        lines.append(f"  hypothesis: {span.hyp_words or '(nothing)'}")
        lines.append(f"  context: …{span.ref_context}…")
    if state.get("invalid_reason"):
        lines += ["", f"Your previous answer was invalid: {state['invalid_reason']}. Fix it."]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Graph nodes
# --------------------------------------------------------------------------


def _make_graph(cfg: CategorizerConfig, llm_fn: LlmFn):
    def extract(state: CategorizerState) -> CategorizerState:
        # Callers may pre-extract and batch spans (categorize_run does, to cap
        # prompt size); extraction only runs when they haven't.
        spans = (
            state["spans"]
            if state.get("spans") is not None
            else extract_error_spans(state["reference"], state["hypothesis"])
        )
        return {"spans": spans, "retries": 0, "classifications": []}

    def classify(state: CategorizerState) -> CategorizerState:
        raw = llm_fn(build_system_prompt(), build_user_prompt(state))
        try:
            parsed = SpanClassification.model_validate_json(raw)
            return {"classifications": parsed.classifications, "invalid_reason": None}
        except Exception as e:  # malformed JSON — validate() decides on retry
            return {"classifications": [], "invalid_reason": f"unparseable JSON ({e})"}

    def validate(state: CategorizerState) -> CategorizerState:
        if state.get("invalid_reason"):  # classify couldn't even parse JSON
            return {"retries": state["retries"] + 1}
        # Salvage everything usable: small models often return a partially
        # correct set (a missed index, a duplicate). Keep the valid subset
        # and retry only for what's missing — discarding good labels because
        # of one bad index wastes LLM calls and biases counts toward the
        # fallback label.
        want = set(range(len(state["spans"])))
        cleaned: dict[int, ClassifiedError] = {}
        for c in state["classifications"]:
            if c.category in ERROR_CATEGORIES and c.span_index in want:
                cleaned.setdefault(c.span_index, c)
        missing = sorted(want - cleaned.keys())
        keep = sorted(cleaned.values(), key=lambda c: c.span_index)
        if not missing:
            return {"classifications": keep, "invalid_reason": None}
        return {
            "classifications": keep,
            "invalid_reason": (
                f"no valid classification for span indices {missing} — return one "
                f"entry per span, span_index 0..{len(want) - 1}, categories from the list"
            ),
            "retries": state["retries"] + 1,
        }

    def fallback(state: CategorizerState) -> CategorizerState:
        # Retries exhausted: keep whatever was validly classified and label
        # only the still-missing spans honestly as unclassifiable.
        have = {c.span_index for c in state.get("classifications", [])}
        log.warning("categorizer fallback for spans %s (%s)",
                    sorted(set(range(len(state["spans"]))) - have),
                    state.get("invalid_reason"))
        filled = list(state.get("classifications", []))
        filled += [
            ClassifiedError(span_index=i, category="other", rationale="llm output invalid")
            for i in range(len(state["spans"]))
            if i not in have
        ]
        return {
            "classifications": sorted(filled, key=lambda c: c.span_index),
            "invalid_reason": None,
        }

    def after_extract(state: CategorizerState) -> str:
        return "classify" if state["spans"] else END

    def after_validate(state: CategorizerState) -> str:
        if not state.get("invalid_reason"):
            return END
        return "classify" if state["retries"] <= cfg.max_retries else "fallback"

    g = StateGraph(CategorizerState)
    g.add_node("extract", extract)
    g.add_node("classify", classify)
    g.add_node("validate", validate)
    g.add_node("fallback", fallback)
    g.set_entry_point("extract")
    g.add_conditional_edges("extract", after_extract, {"classify": "classify", END: END})
    g.add_edge("classify", "validate")
    g.add_conditional_edges(
        "validate", after_validate, {"classify": "classify", "fallback": "fallback", END: END}
    )
    g.add_edge("fallback", END)
    return g.compile()


# --------------------------------------------------------------------------
# Ollama LLM + run-level orchestration (batched, cached, resumable)
# --------------------------------------------------------------------------


def make_ollama_llm(cfg: CategorizerConfig) -> LlmFn:
    """Production LLM callable backed by a local Ollama server."""
    import ollama

    client = ollama.Client(host=cfg.ollama_host, timeout=cfg.timeout_s)
    schema = SpanClassification.model_json_schema()

    def call(system_prompt: str, user_prompt: str) -> str:
        resp = client.chat(
            model=cfg.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=schema,  # Ollama structured outputs: JSON valid by construction
            options={"temperature": cfg.temperature, "seed": 42},
            keep_alive="15m",  # keep weights resident across the whole run
        )
        return str(resp["message"]["content"])

    return call


def _record_key(rec: dict[str, Any]) -> tuple[str, str, str, str]:
    return (rec["model"], rec["dataset"], rec["language"], rec["sample_id"])


def categorize_run(
    cfg: BenchConfig,
    run_dir: Path,
    llm_fn: LlmFn | None = None,
) -> Path:
    """Classify every errorful record of a run; write/extend errors.jsonl.

    Resumable: records already present in errors.jsonl (same prompt_version
    and llm model) are skipped, so a Ctrl-C costs nothing.
    """
    ccfg = cfg.categorizer
    llm = llm_fn or make_ollama_llm(ccfg)
    graph = _make_graph(ccfg, llm)

    records = load_records(run_dir)
    if not records:
        raise FileNotFoundError(f"no results.jsonl records under {run_dir}")

    out_path = run_dir / "errors.jsonl"
    done: set[tuple[str, str, str, str]] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    if (
                        rec.get("prompt_version") == ccfg.prompt_version
                        and rec.get("llm_model") == ccfg.model
                    ):
                        done.add(_record_key(rec))
                except json.JSONDecodeError:
                    continue
        if done:
            log.info("categorizer resuming: %d records already classified", len(done))

    todo = [r for r in records if _record_key(r) not in done]
    log.info("categorizing %d records (%d cached) with %s", len(todo), len(done), ccfg.model)

    with out_path.open("a", encoding="utf-8") as out:
        failures = 0
        for n, rec in enumerate(todo, 1):
            spans_class: list[dict[str, Any]] = []
            all_spans = extract_error_spans(rec["reference"], rec["hypothesis"])
            try:
                # Batch long records so a 3B model never sees a huge prompt.
                for start in range(0, len(all_spans), ccfg.spans_per_call):
                    batch = all_spans[start : start + ccfg.spans_per_call]
                    final = graph.invoke(
                        {
                            "reference": rec["reference"],
                            "hypothesis": rec["hypothesis"],
                            "language": rec["language"],
                            "spans": batch,
                        }
                    )
                    by_index = sorted(
                        final.get("classifications", []), key=lambda c: c.span_index
                    )
                    for span, cls in zip(batch, by_index, strict=False):
                        spans_class.append({**asdict(span), **cls.model_dump()})
            except Exception as e:
                # Transport-level failure (Ollama timeout/restart). Don't write
                # the record — it stays "not done" and is retried on resume.
                failures += 1
                log.warning(
                    "categorizer skipped %s (%s: %s) — will retry on next run",
                    rec["sample_id"],
                    type(e).__name__,
                    e,
                )
                if failures >= 5:
                    raise RuntimeError(
                        "5 consecutive LLM failures — is Ollama healthy? "
                        f"(host: {ccfg.ollama_host}, model: {ccfg.model})"
                    ) from e
                continue
            failures = 0

            out.write(
                json.dumps(
                    {
                        "model": rec["model"],
                        "dataset": rec["dataset"],
                        "language": rec["language"],
                        "sample_id": rec["sample_id"],
                        "errors": spans_class,
                        "llm_model": ccfg.model,
                        "prompt_version": ccfg.prompt_version,
                        "schema_version": ERRORS_SCHEMA_VERSION,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out.flush()
            if n % 10 == 0 or n == len(todo):
                console.print(f"  categorized {n}/{len(todo)} records", style="dim")
    return out_path
