"""Assemble the strata annotations for one sample.

Called by the dataset loader while the decoded waveform is still in memory
(SNR needs audio; recomputing later would require re-downloading clips).
The returned dict is merged into the sample's metadata and travels through
the runner into every checkpointed result record, where the report layer
groups by it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from indicasr_bench.config import StrataConfig
from indicasr_bench.strata.codeswitch import detect_code_switch
from indicasr_bench.strata.snr import estimate_snr_db, noise_bucket


def compute_strata(
    audio: np.ndarray,
    sample_rate: int,
    reference: str,
    language: str,
    dataset_style: str,
    metadata: dict[str, Any] | None = None,
    cfg: StrataConfig | None = None,
) -> dict[str, Any]:
    """Return the stratum annotations for one preprocessed sample."""
    cfg = cfg or StrataConfig()
    metadata = metadata or {}
    snr_db = estimate_snr_db(audio, sample_rate)
    accent = metadata.get("accent")
    return {
        "snr_db": round(snr_db, 1),
        "noise": noise_bucket(snr_db, cfg.snr),
        "code_switched": detect_code_switch(reference, language, cfg.codeswitch),
        # Speaking style is corpus-level for read-speech benchmarks; a
        # conversational dataset tags itself via config (`style:`).
        "style": dataset_style,
        # Accent only exists where the corpus provides it (Common Voice).
        "accent": accent if accent else None,
    }
