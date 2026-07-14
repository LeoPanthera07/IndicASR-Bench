"""Whisper via MLX (mlx-whisper), Apple-Silicon-native.

Why mlx-whisper over openai-whisper / faster-whisper: MLX runs directly on
the M-series GPU through Metal with zero-copy unified memory, so it is both
faster and lighter than PyTorch-MPS whisper on this hardware, and
faster-whisper's CTranslate2 backend has no Metal GPU path at all (CPU-only
on macOS). Full comparison in docs/project_understanding.md.

Determinism: temperature 0.0 with no fallback schedule -> pure greedy
decoding, identical output across runs.
"""

from __future__ import annotations

import numpy as np

from indicasr_bench.log import get_logger
from indicasr_bench.models.base import ASRModel, register_model

log = get_logger(__name__)


@register_model("mlx_whisper")
class MlxWhisperModel(ASRModel):
    _language: str | None = None
    _ready: bool = False

    def prepare(self, language: str) -> None:
        # mlx_whisper loads weights lazily inside transcribe() and caches them
        # per repo; one multilingual checkpoint serves every language, so
        # "prepare" only records the decode language.
        self._language = language
        if not self._ready:
            log.info("[%s] using MLX repo %s", self.name, self.resolve_repo(language))
            self._ready = True

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        import mlx_whisper

        if sample_rate != 16_000:
            raise ValueError(f"mlx-whisper expects 16kHz input, got {sample_rate}")
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.resolve_repo(language),
            language=language,  # Whisper uses ISO 639-1 codes directly
            temperature=0.0,
            fp16=True,
            verbose=None,
        )
        return str(result["text"]).strip()

    def unload(self) -> None:
        # mlx_whisper caches the loaded model in a module-level dict keyed by
        # repo path; drop it so the next model starts from a clean footprint.
        try:
            from mlx_whisper import transcribe as _t

            for attr in ("_MODEL_CACHE", "MODEL_CACHE", "_model_cache"):
                cache = getattr(_t, attr, None)
                if isinstance(cache, dict):
                    cache.clear()
        except Exception:  # pragma: no cover - internal API moved
            log.debug("[%s] mlx-whisper cache attr not found; relying on gc", self.name)
        self._ready = False
