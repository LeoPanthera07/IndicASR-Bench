"""Mozilla Common Voice loader (mozilla-foundation/common_voice_17_0).

GATED on HuggingFace: accept the terms on the dataset page and export
``HF_TOKEN`` before enabling this dataset in config.yaml. Audio is 48kHz
MP3 — the shared preprocessing pipeline resamples to 16kHz.

Rich metadata (accents, age, up/down votes) is preserved for Phase 2
stratification (accented speech buckets).
"""

from __future__ import annotations

from typing import Any

from indicasr_bench.data.base import DatasetLoader, register_loader


@register_loader("common_voice")
class CommonVoiceLoader(DatasetLoader):
    def _hf_config_name(self, language: str) -> str:
        return self.cfg.configs_by_language[language]

    def _extract(self, row: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        sample_id = row.get("path") or row.get("client_id", "unknown")
        # Keep only the basename-ish tail; CV paths are long.
        sample_id = str(sample_id).rsplit("/", 1)[-1].removesuffix(".mp3")
        metadata = {
            "accent": row.get("accent") or row.get("accents"),
            "age": row.get("age"),
            "gender": row.get("gender"),
            "up_votes": row.get("up_votes"),
            "down_votes": row.get("down_votes"),
            "source": "common_voice",
        }
        return sample_id, row.get("sentence", ""), metadata
