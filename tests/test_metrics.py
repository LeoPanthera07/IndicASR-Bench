"""Metrics math: WER/CER edge cases, corpus pooling, latency percentiles."""

import pytest

from indicasr_bench.metrics import (
    aggregate_latency,
    corpus_cer,
    corpus_wer,
    sample_metrics,
)


def test_perfect_match_zero_error():
    m = sample_metrics("मैं घर जा रहा हूँ", "मैं घर जा रहा हूँ।")  # punctuation normalized away
    assert m is not None
    assert m.wer == 0.0
    assert m.cer == 0.0


def test_single_substitution_wer():
    # 1 substitution over 4 reference words.
    m = sample_metrics("the cat sat down", "the dog sat down")
    assert m is not None
    assert m.wer == pytest.approx(0.25)


def test_empty_hypothesis_is_total_error():
    m = sample_metrics("नमस्ते दुनिया", "")
    assert m is not None
    assert m.wer == 1.0
    assert m.cer == 1.0


def test_empty_reference_returns_none():
    assert sample_metrics("", "something") is None
    assert sample_metrics("।।", "something") is None  # empty after normalization


def test_insertion_can_exceed_one():
    m = sample_metrics("घर", "घर घर घर")
    assert m is not None
    assert m.wer == pytest.approx(2.0)


def test_cer_finer_than_wer_for_matra_error():
    # One wrong vowel sign: whole word wrong for WER, one char for CER.
    m = sample_metrics("किताब", "कितीब")
    assert m is not None
    assert m.wer == 1.0
    assert m.cer < 0.5


def test_corpus_wer_pools_not_averages():
    refs = ["a b c d e f g h i j", "x"]  # 10 + 1 reference words
    hyps = ["a b c d e f g h i j", "y"]  # 0 + 1 errors
    # Pooled: 1/11. Mean-of-sample-WERs would be (0 + 1)/2 = 0.5.
    assert corpus_wer(refs, hyps) == pytest.approx(1 / 11)


def test_corpus_skips_empty_references():
    refs = ["नमस्ते", "।"]
    hyps = ["नमस्ते", "काला"]
    assert corpus_wer(refs, hyps) == 0.0
    assert corpus_cer(refs, hyps) == 0.0


def test_corpus_length_mismatch_raises():
    with pytest.raises(ValueError):
        corpus_wer(["a"], ["a", "b"])


def test_latency_percentiles_and_rtf():
    lat = [1.0, 2.0, 3.0, 4.0]  # seconds of compute
    dur = [10.0, 10.0, 10.0, 10.0]  # seconds of audio
    stats = aggregate_latency(lat, dur)
    assert stats.p50_s == pytest.approx(2.5)
    assert stats.mean_s == pytest.approx(2.5)
    assert stats.rtf_mean == pytest.approx(0.25)
    assert stats.p95_s == pytest.approx(3.85)  # linear interpolation


def test_latency_empty_and_single():
    empty = aggregate_latency([], [])
    assert empty.p50_s == 0.0 and empty.rtf_mean == 0.0
    one = aggregate_latency([2.0], [4.0])
    assert one.p50_s == 2.0 and one.p95_s == 2.0 and one.rtf_mean == 0.5
