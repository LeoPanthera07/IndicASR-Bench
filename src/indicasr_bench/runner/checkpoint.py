"""Incremental JSONL result checkpointing with resume support.

Why JSONL over SQLite: results are append-only, one process writes, and the
failure mode we defend against is a crash mid-run — an append-then-flush of
one self-contained JSON line is atomic enough (a torn final line is detected
and ignored on resume), trivially inspectable (`jq`), and diff/git friendly.
SQLite would add locking and schema-migration machinery for zero benefit at
this scale.

Every record carries `schema_version` so Phase 2's report generator can
evolve the schema without ambiguity.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indicasr_bench.log import get_logger

log = get_logger(__name__)

SCHEMA_VERSION = 1

# A result is uniquely identified by (model, dataset, language, sample_id)
# within a run; run_id lives in the file path.
ResultKey = tuple[str, str, str, str]


@dataclass
class ResultRecord:
    """One scored (model, sample) pair — one line in results.jsonl."""

    model: str
    dataset: str
    language: str
    sample_id: str
    reference: str
    hypothesis: str
    wer: float
    cer: float
    ref_words: int
    ref_chars: int
    latency_s: float
    audio_duration_s: float
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def key(self) -> ResultKey:
        return (self.model, self.dataset, self.language, self.sample_id)


class JsonlCheckpoint:
    """Append-only result log for one run; knows what's already done."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.path = run_dir / "results.jsonl"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._done: set[ResultKey] = set()
        self._load_existing()
        self._fh = self.path.open("a", encoding="utf-8")

    def _load_existing(self) -> None:
        if not self.path.exists():
            return
        skipped = 0
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._done.add(
                        (rec["model"], rec["dataset"], rec["language"], rec["sample_id"])
                    )
                except (json.JSONDecodeError, KeyError):
                    skipped += 1  # torn line from a crash mid-write; redone this run
        if self._done:
            log.info("resuming: %d results already checkpointed in %s", len(self._done), self.path)
        if skipped:
            log.warning("ignored %d corrupt line(s) in %s (crash artifact)", skipped, self.path)

    def is_done(self, key: ResultKey) -> bool:
        return key in self._done

    def count_done(self, model: str, dataset: str, language: str) -> int:
        return sum(
            1 for m, d, lang, _ in self._done if (m, d, lang) == (model, dataset, language)
        )

    def append(self, record: ResultRecord) -> None:
        self._fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        self._fh.flush()  # crash-safety: every result survives the next line's failure
        self._done.add(record.key())

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> JsonlCheckpoint:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_records(run_dir: Path) -> list[dict[str, Any]]:
    """Read all valid result records from a run directory (for summaries/reports)."""
    path = run_dir / "results.jsonl"
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
