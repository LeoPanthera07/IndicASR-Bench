"""Report builder + FastAPI contract tests."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from indicasr_bench.api import create_app
from indicasr_bench.config import BenchConfig
from indicasr_bench.report import REPORT_SCHEMA_VERSION, BenchmarkReport
from indicasr_bench.report.build import build_report, write_report_json
from indicasr_bench.runner import JsonlCheckpoint, ResultRecord


def _rec(model: str, sample_id: str, wer: float, noise: str, cs: bool) -> ResultRecord:
    return ResultRecord(
        model=model, dataset="fleurs", language="hi", sample_id=sample_id,
        reference="मैं घर जा रहा हूँ", hypothesis="मैं घर जा रहा हूँ" if wer == 0 else "मैं घर",
        wer=wer, cer=wer / 2, ref_words=5, ref_chars=13,
        latency_s=0.4, audio_duration_s=4.0,
        metadata={"noise": noise, "code_switched": cs, "style": "read_formal", "accent": None},
    )


@pytest.fixture()
def populated(tmp_path: Path) -> tuple[BenchConfig, Path]:
    cfg = BenchConfig.model_validate(
        {
            "run": {"results_dir": str(tmp_path)},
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
        ckpt.append(_rec("m1", "s1", 0.0, "clean", False))
        ckpt.append(_rec("m1", "s2", 0.6, "noisy", True))
        ckpt.append(_rec("m2", "s1", 0.6, "clean", False))
    (run_dir / "errors.jsonl").write_text(
        json.dumps(
            {
                "model": "m1", "dataset": "fleurs", "language": "hi", "sample_id": "s2",
                "errors": [
                    {"op": "delete", "ref_words": "जा रहा हूँ", "hyp_words": "",
                     "ref_context": "…", "span_index": 0, "category": "omission",
                     "rationale": ""},
                ],
                "llm_model": "qwen2.5:3b", "prompt_version": 1, "schema_version": 1,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg, run_dir


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------


def test_report_builds_with_all_sections(populated):
    _, run_dir = populated
    report = build_report(run_dir)
    assert report.report_schema_version == REPORT_SCHEMA_VERSION
    assert report.run_id == "run1"
    assert {r.model for r in report.summary} == {"m1", "m2"}

    # Rankings: m1 (pooled WER 3/10) beats m2 (3/5).
    assert [e.model for e in report.rankings] == ["m1", "m2"]
    assert report.rankings[0].rank == 1

    noise_rows = [s for s in report.strata if s.dimension == "noise"]
    assert {(s.bucket, s.model) for s in noise_rows} == {
        ("clean", "m1"), ("noisy", "m1"), ("clean", "m2"),
    }
    cs_rows = [s for s in report.strata if s.dimension == "code_switched" and s.model == "m1"]
    assert {s.bucket for s in cs_rows} == {"yes", "no"}

    assert report.errors[0].categories == {"omission": 1}


def test_recategorized_records_not_double_counted(populated):
    _, run_dir = populated
    # Append a superseding classification (prompt v2) for the same record.
    with (run_dir / "errors.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "model": "m1", "dataset": "fleurs", "language": "hi", "sample_id": "s2",
                    "errors": [
                        {"op": "delete", "ref_words": "जा रहा हूँ", "hyp_words": "",
                         "ref_context": "…", "span_index": 0,
                         "category": "morphological", "rationale": ""},
                    ],
                    "llm_model": "qwen2.5:3b", "prompt_version": 2, "schema_version": 1,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    report = build_report(run_dir)
    assert report.errors[0].categories == {"morphological": 1}  # v1 line superseded
    assert report.errors[0].total_spans == 1


def test_report_json_roundtrip(populated):
    _, run_dir = populated
    path = write_report_json(run_dir)
    parsed = BenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))
    assert parsed.run_id == "run1"


def test_report_empty_run_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path / "nope")


# ---------------------------------------------------------------------------
# API contract
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(populated) -> TestClient:
    cfg, _ = populated
    return TestClient(create_app(cfg))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_list_runs(client):
    runs = client.get("/runs").json()
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run1"
    assert runs[0]["records"] == 3
    assert runs[0]["has_errors"] is True


def test_report_endpoint_schema(client):
    resp = client.get("/runs/run1/report")
    assert resp.status_code == 200
    body = resp.json()
    assert body["report_schema_version"] == REPORT_SCHEMA_VERSION
    assert len(body["rankings"]) == 2
    assert len(body["strata"]) > 0


def test_report_download(client):
    resp = client.get("/runs/run1/report.json")
    assert resp.status_code == 200
    assert "indicasr-run1.json" in resp.headers["content-disposition"]


def test_samples_filtering_and_paging(client):
    body = client.get("/runs/run1/samples", params={"model": "m1", "min_wer": 0.1}).json()
    assert body["total"] == 1
    assert body["items"][0]["sample_id"] == "s2"
    page = client.get("/runs/run1/samples", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 3 and len(page["items"]) == 1


def test_errors_endpoint(client):
    body = client.get("/runs/run1/errors").json()
    assert body[0]["errors"][0]["category"] == "omission"


def test_unknown_run_404(client):
    assert client.get("/runs/nope/report").status_code == 404


def test_path_traversal_rejected(client):
    assert client.get("/runs/..%2Fsecrets/report").status_code in (400, 404)
