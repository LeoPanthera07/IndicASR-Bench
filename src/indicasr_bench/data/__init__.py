"""Datasets: loaders (FLEURS, Common Voice, IndicSUPERB) and audio preprocessing."""

from indicasr_bench.data.audio import AudioSample, preprocess_audio
from indicasr_bench.data.base import DatasetLoader, create_loader, register_loader

# Importing the modules registers their loaders.
from indicasr_bench.data import common_voice, fleurs, indicsuperb  # noqa: F401  isort: skip

__all__ = [
    "AudioSample",
    "DatasetLoader",
    "create_loader",
    "preprocess_audio",
    "register_loader",
]
