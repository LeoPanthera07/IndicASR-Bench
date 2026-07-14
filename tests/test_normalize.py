"""Normalization tests — these encode the WER-affecting decisions."""

import unicodedata

from indicasr_bench.config import NormalizationConfig
from indicasr_bench.metrics import normalize_text


def test_nfc_canonicalizes_decomposed_devanagari():
    # क़ precomposed (U+0958) vs क + nukta (U+0915 U+093C) must compare equal.
    precomposed = "क़"
    decomposed = "क़"
    assert unicodedata.normalize("NFC", precomposed) == unicodedata.normalize("NFC", decomposed)
    assert normalize_text(precomposed) == normalize_text(decomposed)


def test_zero_width_joiners_stripped():
    # ZWNJ inside a Devanagari word changes rendering, not speech.
    with_zwnj = "क्‌ष"
    without = "क्ष"
    assert normalize_text(with_zwnj) == normalize_text(without)


def test_danda_and_double_danda_removed():
    assert normalize_text("मैं घर जा रहा हूँ।") == "मैं घर जा रहा हूँ"
    assert normalize_text("श्लोक समाप्त॥") == "श्लोक समाप्त"


def test_punctuation_becomes_word_boundary_not_fusion():
    # "word।word" must split into two tokens, not fuse into one.
    assert normalize_text("पहला।दूसरा") == "पहला दूसरा"
    assert normalize_text("hello,world") == "hello world"


def test_latin_lowercased_indic_untouched():
    assert normalize_text("Hello WORLD") == "hello world"
    text = "ગુજરાતી ಕನ್ನಡ हिन्दी"
    assert normalize_text(text) == text


def test_whitespace_collapsed_and_stripped():
    assert normalize_text("  a\t\tb \n c  ") == "a b c"


def test_gujarati_and_kannada_pass_through():
    assert normalize_text("ಅವನು ಮನೆಗೆ ಹೋದನು.") == "ಅವನು ಮನೆಗೆ ಹೋದನು"
    assert normalize_text("હું ઘરે જાઉં છું!") == "હું ઘરે જાઉં છું"


def test_digits_preserved():
    # Spoken-form normalization is out of scope (documented tradeoff).
    assert normalize_text("मेरे पास 2 किताबें हैं") == "मेरे पास 2 किताबें हैं"


def test_config_toggles_respected():
    cfg = NormalizationConfig(remove_punctuation=False, lowercase=False)
    assert normalize_text("Hello, World!", cfg) == "Hello, World!"


def test_empty_and_whitespace_only():
    assert normalize_text("") == ""
    assert normalize_text("   ।।  ") == ""
