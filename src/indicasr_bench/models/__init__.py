"""ASR models: plugin registry + built-in engines (MLX Whisper, MMS, HF Whisper)."""

from indicasr_bench.models.base import (
    ASRModel,
    create_model,
    free_accelerator_memory,
    pick_torch_device,
    register_model,
    registered_model_types,
)

# Importing the modules registers their engines.
from indicasr_bench.models import hf_whisper, mms, whisper_mlx  # noqa: F401  isort: skip

__all__ = [
    "ASRModel",
    "create_model",
    "free_accelerator_memory",
    "pick_torch_device",
    "register_model",
    "registered_model_types",
]
