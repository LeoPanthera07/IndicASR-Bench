"""PDF report generation — offline (fonts mocked to built-in fallbacks)."""

import json
from pathlib import Path

import pytest

from indicasr_bench.report import styles
from indicasr_bench.report.pdf import build_pdf
from indicasr_bench.runner import JsonlCheckpoint, ResultRecord


@pytest.fixture(autouse=True)
def offline_fonts(monkeypatch: pytest.MonkeyPatch):
    """Never touch the network in tests; layout must survive on fallbacks."""
    monkeypatch.setattr(styles, "_fetch_ttf", lambda family, dest: None)


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    d = tmp_path / "run1"
    with JsonlCheckpoint(d) as ckpt:
        for model, wer in (("whisper-tiny", 0.6), ("whisper-base", 0.3)):
            for lang in ("hi", "en"):
                ckpt.append(
                    ResultRecord(
                        model=model, dataset="fleurs", language=lang, sample_id=f"{model}-{lang}",
                        reference="मैं घर जा रहा हूँ" if lang == "hi" else "hello world out there",
                        hypothesis="मैं घर" if lang == "hi" else "hello word out",
                        wer=wer, cer=wer / 2, ref_words=5, ref_chars=13,
                        latency_s=0.4, audio_duration_s=4.0,
                        metadata={"noise": "clean", "code_switched": False,
                                  "style": "read_formal", "accent": None},
                    )
                )
    (d / "errors.jsonl").write_text(
        json.dumps({
            "model": "whisper-tiny", "dataset": "fleurs", "language": "hi",
            "sample_id": "whisper-tiny-hi",
            "errors": [{"op": "delete", "ref_words": "जा रहा हूँ", "hyp_words": "",
                        "ref_context": "…", "span_index": 0, "category": "omission",
                        "rationale": ""}],
            "llm_model": "qwen2.5:3b", "prompt_version": 2, "schema_version": 1,
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return d


def test_pdf_builds_and_is_valid(run_dir: Path, tmp_path: Path):
    out = build_pdf(run_dir, cache_dir=tmp_path / "cache")
    assert out.exists()
    head = out.read_bytes()[:8]
    assert head.startswith(b"%PDF-")
    assert out.stat().st_size > 5_000  # multiple drawn sections, not a stub


def test_pdf_empty_run_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_pdf(tmp_path / "missing", cache_dir=tmp_path / "cache")
