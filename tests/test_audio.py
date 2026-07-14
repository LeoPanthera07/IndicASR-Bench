"""Audio preprocessing: resampling, mono mixdown, duration gates, normalization."""

import numpy as np
import pytest

from indicasr_bench.config import AudioConfig
from indicasr_bench.data import preprocess_audio

CFG = AudioConfig(min_duration_s=1.0, max_duration_s=30.0, normalize_dbfs=-3.0)


def _tone(seconds: float, rate: int, channels: int = 1) -> np.ndarray:
    t = np.linspace(0, seconds, int(seconds * rate), endpoint=False)
    wave = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    if channels > 1:
        wave = np.stack([wave] * channels)
    return wave


def test_resamples_48k_to_16k():
    out = preprocess_audio(_tone(2.0, 48_000), 48_000, CFG)
    assert out is not None
    audio, duration = out
    assert duration == pytest.approx(2.0, abs=0.01)
    assert len(audio) == pytest.approx(2.0 * 16_000, abs=160)
    assert audio.dtype == np.float32


def test_stereo_mixed_down_to_mono():
    out = preprocess_audio(_tone(2.0, 16_000, channels=2), 16_000, CFG)
    assert out is not None
    assert out[0].ndim == 1


def test_duration_gates():
    assert preprocess_audio(_tone(0.5, 16_000), 16_000, CFG) is None  # too short
    assert preprocess_audio(_tone(31.0, 16_000), 16_000, CFG) is None  # too long
    assert preprocess_audio(_tone(1.5, 16_000), 16_000, CFG) is not None


def test_peak_normalized_to_target_dbfs():
    out = preprocess_audio(_tone(2.0, 16_000), 16_000, CFG)
    assert out is not None
    peak = float(np.abs(out[0]).max())
    assert peak == pytest.approx(10 ** (-3.0 / 20.0), abs=0.01)


def test_silence_not_divided_by_zero():
    silent = np.zeros(16_000 * 2, dtype=np.float32)
    out = preprocess_audio(silent, 16_000, CFG)
    assert out is not None
    assert float(np.abs(out[0]).max()) == 0.0


def test_normalization_disabled():
    cfg = AudioConfig(normalize_dbfs=None)
    out = preprocess_audio(_tone(2.0, 16_000), 16_000, cfg)
    assert out is not None
    assert float(np.abs(out[0]).max()) == pytest.approx(0.5, abs=0.01)
