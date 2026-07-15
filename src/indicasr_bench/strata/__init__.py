"""Stratification: noise (SNR), code-switching, speaking style, accent."""

from indicasr_bench.strata.codeswitch import detect_code_switch
from indicasr_bench.strata.snr import estimate_snr_db, noise_bucket
from indicasr_bench.strata.stratify import compute_strata

__all__ = ["compute_strata", "detect_code_switch", "estimate_snr_db", "noise_bucket"]
