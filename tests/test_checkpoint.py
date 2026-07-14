"""Checkpointing: append, resume, torn-line tolerance, summaries."""

from pathlib import Path

from indicasr_bench.runner import JsonlCheckpoint, ResultRecord, load_records, summarize


def _record(sample_id: str, wer: float = 0.0, model: str = "m1") -> ResultRecord:
    return ResultRecord(
        model=model,
        dataset="fleurs",
        language="hi",
        sample_id=sample_id,
        reference="मैं घर जा रहा हूँ",
        hypothesis="मैं घर जा रहा हूँ" if wer == 0.0 else "मैं घर",
        wer=wer,
        cer=wer / 2,
        ref_words=5,
        ref_chars=14,
        latency_s=0.5,
        audio_duration_s=3.0,
    )


def test_append_and_resume(tmp_path: Path):
    with JsonlCheckpoint(tmp_path) as ckpt:
        ckpt.append(_record("s1"))
        ckpt.append(_record("s2"))

    # New instance over the same dir sees prior work.
    with JsonlCheckpoint(tmp_path) as resumed:
        assert resumed.is_done(("m1", "fleurs", "hi", "s1"))
        assert resumed.is_done(("m1", "fleurs", "hi", "s2"))
        assert not resumed.is_done(("m1", "fleurs", "hi", "s3"))
        assert resumed.count_done("m1", "fleurs", "hi") == 2
        assert resumed.count_done("m2", "fleurs", "hi") == 0


def test_torn_final_line_ignored(tmp_path: Path):
    with JsonlCheckpoint(tmp_path) as ckpt:
        ckpt.append(_record("s1"))
    # Simulate a crash mid-write of the second record.
    with (tmp_path / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"model": "m1", "dataset": "fle')

    with JsonlCheckpoint(tmp_path) as resumed:
        assert resumed.is_done(("m1", "fleurs", "hi", "s1"))
        assert resumed.count_done("m1", "fleurs", "hi") == 1
    assert len(load_records(tmp_path)) == 1


def test_records_survive_roundtrip_with_unicode(tmp_path: Path):
    with JsonlCheckpoint(tmp_path) as ckpt:
        ckpt.append(_record("s1"))
    rec = load_records(tmp_path)[0]
    assert rec["reference"] == "मैं घर जा रहा हूँ"  # ensure_ascii=False kept it readable
    assert rec["schema_version"] == 1


def test_summarize_groups_and_pools(tmp_path: Path):
    with JsonlCheckpoint(tmp_path) as ckpt:
        ckpt.append(_record("s1", wer=0.0))
        ckpt.append(_record("s2", wer=0.6))
        ckpt.append(_record("s3", wer=0.0, model="m2"))

    rows = summarize(tmp_path)
    assert {(r.model, r.samples) for r in rows} == {("m1", 2), ("m2", 1)}
    m1 = next(r for r in rows if r.model == "m1")
    # s2 hypothesis drops 3 of 5 words -> pooled WER = 3/10.
    assert abs(m1.wer - 0.3) < 1e-9
    assert m1.rtf == 1.0 / 6.0  # 1.0s compute over 6.0s audio


def test_summarize_empty_run(tmp_path: Path):
    assert summarize(tmp_path) == []
