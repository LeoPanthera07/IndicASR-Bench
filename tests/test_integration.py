"""End-to-end integration: whisper-tiny on 5 real FLEURS Hindi clips.

Downloads ~40MB of model weights and streams a handful of audio clips, so
it is marked `integration` and excluded from `make test`. Run explicitly:

    uv run pytest -m integration -v
"""

from pathlib import Path

import pytest

from indicasr_bench.config import load_config
from indicasr_bench.runner import load_records, run_benchmark, summarize

pytestmark = pytest.mark.integration


@pytest.fixture()
def tiny_config(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(
        f"""
run:
  run_id: itest
  results_dir: {tmp_path / "results"}
  cache_dir: {tmp_path / "cache"}
languages: [hi]
models:
  - name: whisper-tiny
    type: mlx_whisper
    repo: mlx-community/whisper-tiny
datasets:
  - name: fleurs
    type: fleurs
    repo: google/fleurs
    split: test
    samples_per_language: 5
    configs_by_language: {{ hi: hi_in }}
""",
        encoding="utf-8",
    )
    return p


def test_end_to_end_tiny_hindi(tiny_config: Path):
    cfg = load_config(tiny_config)
    run_dir = run_benchmark(cfg)

    records = load_records(run_dir)
    assert len(records) == 5
    for rec in records:
        assert rec["model"] == "whisper-tiny"
        assert rec["language"] == "hi"
        assert rec["hypothesis"], "model produced empty output"
        assert rec["cer"] >= 0.0, "CER must be non-negative"
        assert rec["latency_s"] > 0
        assert rec["audio_duration_s"] >= 1.0

    rows = summarize(run_dir, cfg.metrics.normalization)
    assert len(rows) == 1
    row = rows[0]
    assert row.samples == 5
    # whisper-tiny largely transliterates Hindi into Latin script, so CER can
    # exceed 1.0 (every Devanagari ref char substituted + Latin insertions).
    # This bound is a pipeline sanity check, not a model quality bar: garbage
    # decoding or double-scored audio would blow past it.
    assert row.cer < 3.0
    assert row.rtf > 0

    # Resume: a second run over the same run_id must add nothing.
    run_benchmark(cfg)
    assert len(load_records(run_dir)) == 5
