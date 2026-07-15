"""Dataset loader base class and registry.

Adding a new dataset is a single-file plugin:

    @register_loader("my_dataset")
    class MyLoader(DatasetLoader):
        def iter_samples(self, language, limit): ...

Loaders STREAM from HuggingFace (``streaming=True``) and take a
deterministic, seed-shuffled subset — full corpora are never downloaded
(hard constraint: 512GB SSD).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from indicasr_bench.config import AudioConfig, DatasetConfig, StrataConfig
from indicasr_bench.data.audio import AudioSample, preprocess_audio
from indicasr_bench.log import get_logger
from indicasr_bench.strata import compute_strata

log = get_logger(__name__)

_LOADER_REGISTRY: dict[str, type[DatasetLoader]] = {}


def register_loader(type_key: str):
    """Class decorator that registers a loader under its config `type` key."""

    def deco(cls: type[DatasetLoader]) -> type[DatasetLoader]:
        if type_key in _LOADER_REGISTRY:
            raise ValueError(f"duplicate dataset loader type: {type_key}")
        _LOADER_REGISTRY[type_key] = cls
        cls.type_key = type_key
        return cls

    return deco


def create_loader(
    cfg: DatasetConfig,
    audio_cfg: AudioConfig,
    cache_dir: Path,
    seed: int,
    strata_cfg: StrataConfig | None = None,
) -> DatasetLoader:
    if cfg.type not in _LOADER_REGISTRY:
        available = ", ".join(sorted(_LOADER_REGISTRY)) or "(none)"
        raise KeyError(f"unknown dataset type '{cfg.type}'; registered: {available}")
    return _LOADER_REGISTRY[cfg.type](cfg, audio_cfg, cache_dir, seed, strata_cfg)


class DatasetLoader(ABC):
    """Streams a stratified, deterministic subset of one HF dataset."""

    type_key: str = ""

    # Shuffle buffer for streaming subset selection. Big enough to decorrelate
    # from upload order, small enough to keep memory/network bounded.
    SHUFFLE_BUFFER = 2_000

    def __init__(
        self,
        cfg: DatasetConfig,
        audio_cfg: AudioConfig,
        cache_dir: Path,
        seed: int,
        strata_cfg: StrataConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.audio_cfg = audio_cfg
        self.cache_dir = cache_dir
        self.seed = seed
        self.strata_cfg = strata_cfg or StrataConfig()

    # ---- subclass API -------------------------------------------------

    @abstractmethod
    def _hf_config_name(self, language: str) -> str:
        """Map ISO 639-1 language to this dataset's HF config name."""

    @abstractmethod
    def _extract(self, row: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
        """Return (sample_id, reference_text, metadata) for one raw row."""

    # ---- shared pipeline ----------------------------------------------

    def _load_stream(self, language: str):
        """Open the HF dataset in streaming mode with a deterministic shuffle."""
        from datasets import Audio, load_dataset  # deferred: heavy import

        token = os.environ.get("HF_TOKEN")
        ds = load_dataset(
            self.cfg.repo,
            self._hf_config_name(language),
            split=self.cfg.split,
            streaming=True,
            token=token,
        )
        # decode=False: hand us raw bytes instead of decoding through
        # torchcodec (a hard dependency on FFmpeg since datasets 4.x). We
        # decode with soundfile/librosa ourselves — fewer moving parts, and
        # identical handling across datasets.
        ds = ds.cast_column("audio", Audio(decode=False))
        # Seeded shuffle over a bounded buffer -> deterministic subset that
        # isn't just the first N rows of the shard.
        return ds.shuffle(seed=self.seed, buffer_size=self.SHUFFLE_BUFFER)

    @staticmethod
    def _decode_audio(audio_field: dict[str, Any]) -> tuple[Any, int] | None:
        """Decode a raw HF audio cell ({'bytes': ..., 'path': ...}) to (array, rate)."""
        import io

        import soundfile as sf

        raw = audio_field.get("bytes")
        source = io.BytesIO(raw) if raw else audio_field.get("path")
        if source is None:
            return None
        try:
            array, rate = sf.read(source, dtype="float32", always_2d=False)
        except Exception:
            # Fallback for formats libsndfile can't read (rare codecs).
            import librosa

            if isinstance(source, io.BytesIO):
                source.seek(0)
            array, rate = librosa.load(source, sr=None, mono=False)
        return array, int(rate)

    def iter_samples(self, language: str, limit: int) -> Iterator[AudioSample]:
        """Yield up to `limit` preprocessed samples for `language`."""
        if not self.cfg.supports_language(language):
            log.warning("[%s] no config for language '%s'; skipping", self.cfg.name, language)
            return
        stream = self._load_stream(language)
        yielded = 0
        skipped = 0
        for position, row in enumerate(stream):
            if yielded >= limit:
                break
            sample_id, reference, metadata = self._extract(row)
            # Prefix with the (deterministic, seed-fixed) stream position:
            # dataset-native ids are NOT unique — FLEURS reuses one id for the
            # same sentence read by different speakers, which would collide in
            # the resume ledger and silently drop samples.
            sample_id = f"{position:05d}-{sample_id}"
            if not reference or not reference.strip():
                skipped += 1
                continue
            decoded = self._decode_audio(row["audio"])
            if decoded is None:
                skipped += 1
                continue
            processed = preprocess_audio(decoded[0], decoded[1], self.audio_cfg)
            if processed is None:
                skipped += 1
                continue
            audio, duration_s = processed
            metadata.update(
                compute_strata(
                    audio,
                    self.audio_cfg.sample_rate,
                    reference,
                    language,
                    self.cfg.style,
                    metadata,
                    self.strata_cfg,
                )
            )
            yielded += 1
            yield AudioSample(
                sample_id=f"{self.cfg.name}/{language}/{sample_id}",
                dataset=self.cfg.name,
                language=language,
                audio=audio,
                sample_rate=self.audio_cfg.sample_rate,
                duration_s=duration_s,
                reference=reference.strip(),
                metadata=metadata,
            )
        if skipped:
            log.debug(
                "[%s/%s] yielded %d samples (%d filtered by duration/empty text)",
                self.cfg.name,
                language,
                yielded,
                skipped,
            )
