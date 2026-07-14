"""Meta MMS (facebook/mms-1b-all) via HuggingFace Transformers.

MMS is a wav2vec2-CTC model with per-language adapter weights: one shared
1B-parameter trunk plus a small adapter per language (ISO 639-3 codes).
Switching languages swaps the adapter + tokenizer vocab in place — the
trunk is loaded once, which matters on 16GB.

CTC decoding is greedy argmax -> deterministic by construction.
"""

from __future__ import annotations

import numpy as np

from indicasr_bench.log import get_logger
from indicasr_bench.models.base import ASRModel, pick_torch_device, register_model

log = get_logger(__name__)


@register_model("mms")
class MMSModel(ASRModel):
    _model = None
    _processor = None
    _device: str | None = None
    _current_iso3: str | None = None

    def _iso3(self, language: str) -> str:
        try:
            return self.cfg.language_codes[language]
        except KeyError:
            raise KeyError(
                f"model '{self.name}': no ISO 639-3 code configured for '{language}' "
                "(add it under `language_codes` in config.yaml)"
            ) from None

    def prepare(self, language: str) -> None:
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        iso3 = self._iso3(language)
        repo = self.resolve_repo(language)

        if self._model is None:
            self._device = pick_torch_device(self.hardware)
            log.info("[%s] loading %s on %s (adapter: %s)", self.name, repo, self._device, iso3)
            self._processor = AutoProcessor.from_pretrained(repo, target_lang=iso3)
            self._model = Wav2Vec2ForCTC.from_pretrained(
                repo,
                target_lang=iso3,
                ignore_mismatched_sizes=True,  # required: adapter head sizes vary per language
                torch_dtype=torch.float32,  # MPS fp16 CTC is numerically fragile
            )
            self._model.to(self._device)  # type: ignore[arg-type]
            self._model.eval()
            self._current_iso3 = iso3
        elif iso3 != self._current_iso3:
            log.info("[%s] switching adapter -> %s", self.name, iso3)
            self._processor.tokenizer.set_target_lang(iso3)
            self._model.load_adapter(iso3)
            self._model.to(self._device)
            self._current_iso3 = iso3

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        import torch

        assert self._model is not None and self._processor is not None, "prepare() not called"
        inputs = self._processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self._model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        return str(self._processor.decode(ids)).strip()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._current_iso3 = None
