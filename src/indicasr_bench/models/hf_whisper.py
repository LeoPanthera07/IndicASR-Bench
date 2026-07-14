"""Generic HuggingFace Whisper checkpoints — used for IndicWhisper.

"IndicWhisper" here means the Vistaar-trained per-language Whisper-medium
checkpoints (AI4Bharat / SPRING Lab, IIT Madras), published as separate HF
repos per language (see `repos_by_language` in config.yaml). This plugin is
deliberately generic: ANY HF Whisper fine-tune can be benchmarked by adding
a config entry with type `hf_whisper` — no new code.

Per-language checkpoints don't fit MLX's converted-repo ecosystem, so these
run through PyTorch on MPS. `prepare()` releases the previous language's
weights before loading the next (16GB memory contract).
"""

from __future__ import annotations

import numpy as np

from indicasr_bench.log import get_logger
from indicasr_bench.models.base import (
    ASRModel,
    free_accelerator_memory,
    pick_torch_device,
    register_model,
)

log = get_logger(__name__)


@register_model("hf_whisper")
class HFWhisperModel(ASRModel):
    _model = None
    _processor = None
    _device: str | None = None
    _current_repo: str | None = None

    def prepare(self, language: str) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        repo = self.resolve_repo(language)
        if repo == self._current_repo:
            return
        if self._model is not None:
            # Per-language checkpoints: drop the old one before loading the new.
            self._model = None
            self._processor = None
            free_accelerator_memory()

        self._device = pick_torch_device(self.hardware)
        log.info("[%s] loading %s on %s", self.name, repo, self._device)
        self._processor = WhisperProcessor.from_pretrained(repo)
        self._model = WhisperForConditionalGeneration.from_pretrained(
            repo, torch_dtype=torch.float32
        )
        self._model.to(self._device)  # type: ignore[arg-type]
        self._model.eval()
        self._current_repo = repo

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        import torch

        assert self._model is not None and self._processor is not None, "prepare() not called"
        features = self._processor(
            audio, sampling_rate=sample_rate, return_tensors="pt"
        ).input_features.to(self._device)

        generate_kwargs: dict = {"do_sample": False, "num_beams": 1, "max_new_tokens": 220}
        # Fine-tuned checkpoints usually bake in forced decoder ids; only force
        # the task/language when the tokenizer still knows the language token.
        try:
            forced = self._processor.get_decoder_prompt_ids(language=language, task="transcribe")
            generate_kwargs["forced_decoder_ids"] = forced
        except (KeyError, ValueError):
            pass

        with torch.inference_mode():
            ids = self._model.generate(features, **generate_kwargs)
        text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]
        return str(text).strip()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._current_repo = None
