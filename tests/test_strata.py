"""Stratification: SNR estimation, noise buckets, code-switch detection."""

import numpy as np

from indicasr_bench.config import CodeSwitchConfig, SNRConfig
from indicasr_bench.strata import (
    compute_strata,
    detect_code_switch,
    estimate_snr_db,
    noise_bucket,
)

RATE = 16_000


def _speech_like(seconds: float, noise_amp: float) -> np.ndarray:
    """Bursts of tone separated by pauses, over a noise floor."""
    rng = np.random.default_rng(0)
    n = int(seconds * RATE)
    signal = rng.normal(0, noise_amp, n).astype(np.float32)
    t = np.arange(n) / RATE
    burst = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    # Speech on for 0.4s, off for 0.3s, repeating.
    gate = ((t % 0.7) < 0.4).astype(np.float32)
    return signal + burst * gate


def test_snr_orders_clean_vs_noisy():
    clean = estimate_snr_db(_speech_like(3.0, noise_amp=0.001), RATE)
    noisy = estimate_snr_db(_speech_like(3.0, noise_amp=0.2), RATE)
    assert clean > noisy
    assert clean > 20.0
    assert noisy < 15.0


def test_snr_degenerate_inputs():
    assert estimate_snr_db(np.zeros(RATE, dtype=np.float32), RATE) == 0.0
    assert estimate_snr_db(np.zeros(10, dtype=np.float32), RATE) == 0.0


def test_noise_buckets():
    cfg = SNRConfig(clean_min_db=20, noisy_max_db=10)
    assert noise_bucket(25.0, cfg) == "clean"
    assert noise_bucket(15.0, cfg) == "moderate"
    assert noise_bucket(5.0, cfg) == "noisy"


def test_code_switch_hindi_with_english():
    text = "मैंने कल नया laptop खरीदा और उसका screen बहुत अच्छा है"
    assert detect_code_switch(text, "hi") is True


def test_pure_hindi_not_code_switched():
    assert detect_code_switch("मैं घर जा रहा हूँ और खाना खाऊँगा", "hi") is False


def test_acronyms_dont_count_as_switches():
    text = "उन्होंने NASA और ISRO के बारे में बात की और फिर घर चले गए"
    assert detect_code_switch(text, "hi") is False


def test_single_foreign_word_below_threshold():
    text = "मैंने कल नया laptop खरीदा और घर चला गया"
    assert detect_code_switch(text, "hi", CodeSwitchConfig(min_foreign_tokens=2)) is False


def test_english_with_devanagari_is_switched():
    assert detect_code_switch("the word नमस्ते and धन्यवाद are greetings", "en") is True


def test_all_foreign_is_mislabel_not_switch():
    # Entirely-English text labeled Hindi: mislabeled sample, not code-switching.
    assert detect_code_switch("this is just english text here", "hi") is False


def test_kannada_gujarati_scripts():
    assert detect_code_switch("ಅವನು office ಗೆ train ನಲ್ಲಿ ಹೋದನು", "kn") is True
    assert detect_code_switch("હું ઘરે જાઉં છું અને જમવાનું ખાઈશ", "gu") is False


def test_compute_strata_shape():
    audio = _speech_like(2.0, noise_amp=0.001)
    strata = compute_strata(
        audio, RATE, "मैं घर जा रहा हूँ", "hi", "read_formal", {"accent": "rajasthani"}
    )
    assert set(strata) == {"snr_db", "noise", "code_switched", "style", "accent"}
    assert strata["noise"] in {"clean", "moderate", "noisy"}
    assert strata["code_switched"] is False
    assert strata["style"] == "read_formal"
    assert strata["accent"] == "rajasthani"
