"""Error intelligence: span extraction + LangGraph categorizer with a mocked LLM."""

import json
from pathlib import Path

import pytest

from indicasr_bench.config import BenchConfig
from indicasr_bench.errors import extract_error_spans
from indicasr_bench.errors.categorizer import (
    build_system_prompt,
    build_user_prompt,
    categorize_run,
)
from indicasr_bench.errors.taxonomy import ERROR_CATEGORIES
from indicasr_bench.runner import JsonlCheckpoint, ResultRecord

# ---------------------------------------------------------------------------
# Alignment / span extraction
# ---------------------------------------------------------------------------


def test_perfect_match_no_spans():
    assert extract_error_spans("मैं घर जा रहा हूँ", "मैं घर जा रहा हूँ।") == []


def test_substitution_span():
    spans = extract_error_spans("the cat sat down", "the dog sat down")
    assert len(spans) == 1
    assert spans[0].op == "substitute"
    assert spans[0].ref_words == "cat"
    assert spans[0].hyp_words == "dog"
    assert "cat" in spans[0].ref_context


def test_deletion_span():
    spans = extract_error_spans("aa bb cc", "aa cc")
    assert [(s.op, s.ref_words, s.hyp_words) for s in spans] == [("delete", "bb", "")]


def test_insertion_span():
    spans = extract_error_spans("aa cc", "aa bb cc")
    assert [(s.op, s.ref_words, s.hyp_words) for s in spans] == [("insert", "", "bb")]


def test_empty_hypothesis_single_delete_span():
    spans = extract_error_spans("नमस्ते दुनिया", "")
    assert len(spans) == 1
    assert spans[0].op == "delete"
    assert spans[0].ref_words == "नमस्ते दुनिया"


def test_empty_reference_no_spans():
    assert extract_error_spans("", "anything") == []


def test_contiguous_run_grouped():
    spans = extract_error_spans("w x y z end", "a b c d end")
    assert len(spans) == 1
    assert spans[0].ref_words == "w x y z"


# ---------------------------------------------------------------------------
# Categorizer graph with mocked LLM
# ---------------------------------------------------------------------------


@pytest.fixture()
def run_with_results(tmp_path: Path) -> tuple[BenchConfig, Path]:
    cfg = BenchConfig.model_validate(
        {
            "languages": ["hi"],
            "models": [{"name": "m1", "type": "mlx_whisper", "repo": "x/y"}],
            "datasets": [
                {
                    "name": "fleurs",
                    "type": "fleurs",
                    "repo": "google/fleurs",
                    "configs_by_language": {"hi": "hi_in"},
                }
            ],
        }
    )
    run_dir = tmp_path / "run1"
    with JsonlCheckpoint(run_dir) as ckpt:
        ckpt.append(
            ResultRecord(
                model="m1", dataset="fleurs", language="hi", sample_id="s1",
                reference="मैं घर जा रहा हूँ", hypothesis="मैं घर जा रही हूँ",
                wer=0.2, cer=0.05, ref_words=5, ref_chars=13,
                latency_s=0.5, audio_duration_s=3.0,
            )
        )
        ckpt.append(
            ResultRecord(
                model="m1", dataset="fleurs", language="hi", sample_id="s2",
                reference="नमस्ते", hypothesis="नमस्ते",
                wer=0.0, cer=0.0, ref_words=1, ref_chars=6,
                latency_s=0.2, audio_duration_s=1.5,
            )
        )
    return cfg, run_dir


def _good_llm(system: str, user: str) -> str:
    n_spans = user.count("Span ")
    return json.dumps(
        {
            "classifications": [
                {"span_index": i, "category": "morphological", "rationale": "gender agreement"}
                for i in range(n_spans)
            ]
        }
    )


def test_categorize_run_classifies_and_caches(run_with_results):
    cfg, run_dir = run_with_results
    out = categorize_run(cfg, run_dir, llm_fn=_good_llm)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2  # both records present, incl. the perfect one
    errorful = next(rec for rec in lines if rec["sample_id"] == "s1")
    assert errorful["errors"][0]["category"] == "morphological"
    assert errorful["errors"][0]["op"] == "substitute"
    perfect = next(rec for rec in lines if rec["sample_id"] == "s2")
    assert perfect["errors"] == []

    # Second invocation: everything cached, file unchanged.
    calls = []

    def counting_llm(s: str, u: str) -> str:
        calls.append(1)
        return _good_llm(s, u)

    categorize_run(cfg, run_dir, llm_fn=counting_llm)
    assert calls == []
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_invalid_category_retried_then_fixed(run_with_results):
    cfg, run_dir = run_with_results
    attempts = []

    def flaky_llm(system: str, user: str) -> str:
        attempts.append(user)
        if len(attempts) == 1:
            return json.dumps(
                {"classifications": [{"span_index": 0, "category": "not_a_category"}]}
            )
        return _good_llm(system, user)

    categorize_run(cfg, run_dir, llm_fn=flaky_llm)
    assert len(attempts) == 2
    assert "previous answer was invalid" in attempts[1]


def test_garbage_llm_falls_back_to_other(run_with_results):
    cfg, run_dir = run_with_results

    def broken_llm(system: str, user: str) -> str:
        return "I am not JSON at all"

    out = categorize_run(cfg, run_dir, llm_fn=broken_llm)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    errorful = next(rec for rec in lines if rec["sample_id"] == "s1")
    assert all(e["category"] == "other" for e in errorful["errors"])


def test_partial_response_salvaged_not_discarded(run_with_results, tmp_path):
    """A response covering only some spans keeps the valid labels; after
    retries, only the still-missing spans fall back to 'other'."""
    cfg, run_dir = run_with_results
    # Force multi-span extraction: rewrite s1 with two separated errors.
    results = run_dir / "results.jsonl"
    lines = results.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["reference"] = "एक दो तीन चार पाँच छह"
    rec["hypothesis"] = "एक तो तीन चार पाँच खह"  # 2 separate substitutions
    results.write_text(json.dumps(rec, ensure_ascii=False) + "\n" + lines[1] + "\n",
                       encoding="utf-8")

    def partial_llm(system: str, user: str) -> str:
        # Always answers only span 0, never span 1.
        return json.dumps(
            {"classifications": [
                {"span_index": 0, "category": "phonetic_confusion", "rationale": "similar"}
            ]}
        )

    out = categorize_run(cfg, run_dir, llm_fn=partial_llm)
    errs = next(
        json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["sample_id"] == "s1"
    )
    cats = [e["category"] for e in errs["errors"]]
    assert cats == ["phonetic_confusion", "other"]  # salvaged + honest fallback


def test_prompts_contain_taxonomy_and_spans():
    system = build_system_prompt()
    for cat in ERROR_CATEGORIES:
        assert cat in system
    spans = extract_error_spans("the cat sat", "the dog sat")
    user = build_user_prompt({"language": "en", "spans": spans})
    assert "Span 0 [substitute]" in user
    assert "cat" in user and "dog" in user
