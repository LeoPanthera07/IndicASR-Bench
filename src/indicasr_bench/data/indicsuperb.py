"""IndicSUPERB loader (built on AI4Bharat's Kathbath corpus).

GATED on HuggingFace (``ai4bharat/kathbath``): requires HF_TOKEN. Field
names differ across AI4Bharat uploads, so text extraction tries the common
candidates rather than assuming one schema; a loud error names the actual
columns if none match.
"""

from __future__ import annotations

from typing import Any

from indicasr_bench.data.base import DatasetLoader, register_loader

_TEXT_FIELDS = ("transcription", "text", "sentence", "transcript")
_ID_FIELDS = ("id", "audio_id", "path", "audio_filepath")


@register_loader("indicsuperb")
class IndicSuperbLoader(DatasetLoader):
    def _hf_config_name(self, language: str) -> str:
        return self.cfg.configs_by_language[language]

    def _extract(self, row: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        reference = next((row[f] for f in _TEXT_FIELDS if row.get(f)), None)
        if reference is None:
            raise KeyError(
                f"IndicSUPERB row has no known text field; columns: {sorted(row.keys())}"
            )
        raw_id = next((row[f] for f in _ID_FIELDS if row.get(f)), None)
        sample_id = str(raw_id).rsplit("/", 1)[-1] if raw_id else str(abs(hash(reference)))
        metadata = {"gender": row.get("gender"), "source": "indicsuperb"}
        return sample_id, str(reference), metadata
