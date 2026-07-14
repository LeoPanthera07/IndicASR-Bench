"""FLEURS loader (google/fleurs).

Fully open (no HF token), 16kHz audio, per-language configs like ``hi_in``.
This is the default benchmark source and the smoke-test dataset.
"""

from __future__ import annotations

from typing import Any

from indicasr_bench.data.base import DatasetLoader, register_loader


@register_loader("fleurs")
class FleursLoader(DatasetLoader):
    def _hf_config_name(self, language: str) -> str:
        return self.cfg.configs_by_language[language]

    def _extract(self, row: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        # `transcription` is the normalized text; `raw_transcription` keeps
        # original casing/punctuation. We score against raw and let our own
        # normalizer handle it, so every dataset is normalized identically.
        reference = row.get("raw_transcription") or row.get("transcription") or ""
        metadata = {"gender": row.get("gender"), "source": "fleurs"}
        return str(row["id"]), reference, metadata
