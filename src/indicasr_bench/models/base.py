"""ASR model base class and plugin registry.

Adding a new model family is a single-file plugin:

    @register_model("my_engine")
    class MyModel(ASRModel):
        def prepare(self, language): ...
        def transcribe(self, audio, sample_rate, language): ...
        def unload(self): ...

Memory contract (16GB unified memory, non-negotiable): the runner holds at
most ONE model in memory. `prepare()` may be called multiple times with
different languages (per-language checkpoints / adapters) and must release
any previously-held weights itself. `unload()` must leave the process near
its baseline footprint — the runner follows it with gc + MPS cache clears.
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from indicasr_bench.config import HardwareConfig, ModelConfig
from indicasr_bench.log import get_logger

log = get_logger(__name__)

_MODEL_REGISTRY: dict[str, type[ASRModel]] = {}


def register_model(type_key: str):
    """Class decorator that registers a model under its config `type` key."""

    def deco(cls: type[ASRModel]) -> type[ASRModel]:
        if type_key in _MODEL_REGISTRY:
            raise ValueError(f"duplicate model type: {type_key}")
        _MODEL_REGISTRY[type_key] = cls
        cls.type_key = type_key
        return cls

    return deco


def create_model(cfg: ModelConfig, hardware: HardwareConfig, cache_dir: Path) -> ASRModel:
    if cfg.type not in _MODEL_REGISTRY:
        available = ", ".join(sorted(_MODEL_REGISTRY)) or "(none)"
        raise KeyError(f"unknown model type '{cfg.type}'; registered: {available}")
    return _MODEL_REGISTRY[cfg.type](cfg, hardware, cache_dir)


def registered_model_types() -> list[str]:
    return sorted(_MODEL_REGISTRY)


class ASRModel(ABC):
    """One ASR engine (possibly spanning several per-language checkpoints)."""

    type_key: str = ""

    def __init__(self, cfg: ModelConfig, hardware: HardwareConfig, cache_dir: Path) -> None:
        self.cfg = cfg
        self.hardware = hardware
        self.cache_dir = cache_dir

    @property
    def name(self) -> str:
        return self.cfg.name

    @abstractmethod
    def prepare(self, language: str) -> None:
        """Load (or switch to) the weights needed for `language`."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> str:
        """Transcribe one 16kHz mono float32 clip. Deterministic (greedy/T=0)."""

    @abstractmethod
    def unload(self) -> None:
        """Release all weights. Called exactly once, after the model's last clip."""

    # ---- shared helpers -------------------------------------------------

    def resolve_repo(self, language: str) -> str:
        """Config repo for `language` (per-language mapping wins over `repo`)."""
        if self.cfg.repos_by_language:
            try:
                return self.cfg.repos_by_language[language]
            except KeyError:
                raise KeyError(
                    f"model '{self.name}' has no checkpoint for language '{language}'"
                ) from None
        assert self.cfg.repo is not None  # validated by ModelConfig
        return self.cfg.repo


def free_accelerator_memory() -> None:
    """Best-effort release of Python, MPS, and MLX cached memory.

    Called by the runner between models. Each block is independent and
    tolerant of the backend being absent (e.g. MLX off-macOS in CI).
    """
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # pragma: no cover - torch missing or backend quirk
        pass
    try:
        import mlx.core as mx

        # API moved from mx.metal.clear_cache() to mx.clear_cache() in newer MLX.
        clear = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
        if clear is not None:
            clear()
    except Exception:  # pragma: no cover
        pass
    gc.collect()


def pick_torch_device(hardware: HardwareConfig) -> str:
    """Resolve `auto` to MPS when available, else CPU (never CUDA — Apple Silicon)."""
    if hardware.device != "auto":
        return hardware.device
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover
        pass
    return "cpu"
