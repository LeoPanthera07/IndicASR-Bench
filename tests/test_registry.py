"""Plugin registries and the prefetch pipeline."""

import time

import pytest

from indicasr_bench.config import AudioConfig, DatasetConfig, HardwareConfig, ModelConfig
from indicasr_bench.data import create_loader
from indicasr_bench.models import create_model, registered_model_types
from indicasr_bench.runner.prefetch import prefetch


def test_builtin_model_types_registered():
    assert {"mlx_whisper", "mms", "hf_whisper"} <= set(registered_model_types())


def test_create_model_unknown_type_raises():
    cfg = ModelConfig(name="x", type="does_not_exist", repo="a/b")
    with pytest.raises(KeyError, match="does_not_exist"):
        create_model(cfg, HardwareConfig(), cache_dir=None)  # type: ignore[arg-type]


def test_create_loader_unknown_type_raises(tmp_path):
    cfg = DatasetConfig(name="x", type="does_not_exist", repo="a/b")
    with pytest.raises(KeyError, match="does_not_exist"):
        create_loader(cfg, AudioConfig(), tmp_path, seed=0)


def test_create_known_loader(tmp_path):
    cfg = DatasetConfig(
        name="fleurs", type="fleurs", repo="google/fleurs", configs_by_language={"hi": "hi_in"}
    )
    loader = create_loader(cfg, AudioConfig(), tmp_path, seed=0)
    assert loader.type_key == "fleurs"


def test_prefetch_preserves_order_and_values():
    assert list(prefetch(range(100), depth=4)) == list(range(100))


def test_prefetch_propagates_producer_exception():
    def gen():
        yield 1
        raise RuntimeError("boom")

    it = prefetch(gen(), depth=2)
    assert next(it) == 1
    with pytest.raises(RuntimeError, match="boom"):
        list(it)


def test_prefetch_actually_overlaps():
    # Producer sleeps 50ms/item; consumer sleeps 50ms/item. Serial would be
    # ~600ms for 6 items; overlapped should be well under that.
    def slow_gen():
        for i in range(6):
            time.sleep(0.05)
            yield i

    start = time.perf_counter()
    for _ in prefetch(slow_gen(), depth=4):
        time.sleep(0.05)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.55
