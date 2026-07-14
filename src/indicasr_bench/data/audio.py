"""Audio preprocessing: resample to 16kHz mono, peak-normalize, duration-filter.

Every clip from every dataset passes through :func:`preprocess_audio` before
inference, so all models see identical input regardless of source format
(Common Voice ships 48kHz MP3, FLEURS 16kHz WAV, Kathbath mixed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import librosa
import numpy as np

from indicasr_bench.config import AudioConfig


@dataclass
class AudioSample:
    """One preprocessed utterance ready for inference and scoring."""

    sample_id: str
    dataset: str
    language: str  # ISO 639-1
    audio: np.ndarray  # float32 mono at `sample_rate`
    sample_rate: int
    duration_s: float
    reference: str
    metadata: dict[str, Any] = field(default_factory=dict)


def preprocess_audio(
    array: np.ndarray,
    source_rate: int,
    cfg: AudioConfig,
) -> tuple[np.ndarray, float] | None:
    """Convert a raw decoded waveform to benchmark-ready form.

    Returns ``(audio, duration_s)`` or ``None`` when the clip falls outside
    the configured duration window (too short to score meaningfully, or too
    long to fit the 30s Whisper context / memory budget).
    """
    audio = np.asarray(array, dtype=np.float32)

    if cfg.mono and audio.ndim > 1:
        # (channels, samples) or (samples, channels) -> average the short axis.
        axis = 0 if audio.shape[0] < audio.shape[-1] else -1
        audio = audio.mean(axis=axis)

    if source_rate != cfg.sample_rate:
        # librosa uses the soxr resampler by default: high quality, fast.
        audio = librosa.resample(audio, orig_sr=source_rate, target_sr=cfg.sample_rate)

    duration_s = len(audio) / cfg.sample_rate
    if duration_s < cfg.min_duration_s or duration_s > cfg.max_duration_s:
        return None

    if cfg.normalize_dbfs is not None:
        peak = float(np.abs(audio).max())
        if peak > 0:
            target = 10.0 ** (cfg.normalize_dbfs / 20.0)
            audio = audio * (target / peak)

    return audio.astype(np.float32), duration_s
