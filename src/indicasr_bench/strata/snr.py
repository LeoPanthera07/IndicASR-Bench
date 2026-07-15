"""Energy-based SNR estimation for noise stratification.

None of our corpora ship per-clip SNR metadata, so we estimate it from the
waveform. Method: short-time RMS energy (25ms frames, 10ms hop); the noise
floor is taken as the 10th-percentile frame energy (speech has pauses — the
quietest frames are background), the speech level as the 90th percentile,
and SNR = 20·log10(p90/p10).

This is a crude but standard energy-based estimate. It assumes (a) the clip
contains some non-speech frames and (b) noise is roughly stationary. It
cannot separate babble noise that never pauses, and clips with no pauses
bias the floor upward (SNR underestimated). Good enough for three-way
bucketing; not a calibrated acoustic measurement — documented in
docs/project_understanding.md.
"""

from __future__ import annotations

import numpy as np

from indicasr_bench.config import SNRConfig

_FRAME_S = 0.025
_HOP_S = 0.010
_EPS = 1e-10


def estimate_snr_db(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate SNR (dB) of a mono float waveform."""
    frame = max(1, int(_FRAME_S * sample_rate))
    hop = max(1, int(_HOP_S * sample_rate))
    if len(audio) < frame:
        return 0.0

    n_frames = 1 + (len(audio) - frame) // hop
    # Strided view -> per-frame RMS without copying the waveform.
    shape = (n_frames, frame)
    strides = (audio.strides[0] * hop, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=shape, strides=strides)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))

    noise_floor = float(np.percentile(rms, 10))
    speech_level = float(np.percentile(rms, 90))
    return float(20.0 * np.log10((speech_level + _EPS) / (noise_floor + _EPS)))


def noise_bucket(snr_db: float, cfg: SNRConfig | None = None) -> str:
    """Map an SNR estimate to a stratum: clean / moderate / noisy."""
    cfg = cfg or SNRConfig()
    if snr_db >= cfg.clean_min_db:
        return "clean"
    if snr_db <= cfg.noisy_max_db:
        return "noisy"
    return "moderate"
