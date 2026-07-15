"""Configuration system.

One ``config.yaml`` drives the entire benchmark. This module loads it,
validates it with pydantic, and applies environment-variable overrides
(``INDICASR_CACHE_DIR``, ``INDICASR_RESULTS_DIR``). Nothing else in the
codebase reads YAML or environment variables for paths.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Language = str  # ISO 639-1 code, e.g. "hi"


class RunConfig(BaseModel):
    run_id: str | None = None
    seed: int = 42
    results_dir: Path = Path("results")
    cache_dir: Path = Path("cache")
    allow_large_models: bool = False

    def resolved_run_id(self) -> str:
        """Return the explicit run id, or a timestamp-based one."""
        return self.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")


class HardwareConfig(BaseModel):
    device: Literal["auto", "mps", "cpu"] = "auto"
    prefetch_workers: int = Field(default=2, ge=1, le=8)


class AudioConfig(BaseModel):
    sample_rate: int = 16000
    mono: bool = True
    min_duration_s: float = 1.0
    max_duration_s: float = 30.0
    normalize_dbfs: float | None = -3.0

    @model_validator(mode="after")
    def _check_durations(self) -> AudioConfig:
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError("audio.min_duration_s must be < audio.max_duration_s")
        return self


class NormalizationConfig(BaseModel):
    unicode_form: Literal["NFC", "NFKC"] = "NFC"
    remove_zero_width: bool = True
    remove_punctuation: bool = True
    lowercase: bool = True
    collapse_whitespace: bool = True


class MetricsConfig(BaseModel):
    normalization: NormalizationConfig = NormalizationConfig()


class SNRConfig(BaseModel):
    """Thresholds (dB) for noise-bucket stratification."""

    clean_min_db: float = 20.0
    noisy_max_db: float = 10.0

    @model_validator(mode="after")
    def _ordered(self) -> SNRConfig:
        if self.noisy_max_db >= self.clean_min_db:
            raise ValueError("strata.snr.noisy_max_db must be < clean_min_db")
        return self


class CodeSwitchConfig(BaseModel):
    """Thresholds for code-switching detection on reference text."""

    min_foreign_tokens: int = 2
    min_foreign_ratio: float = 0.1


class StrataConfig(BaseModel):
    snr: SNRConfig = SNRConfig()
    codeswitch: CodeSwitchConfig = CodeSwitchConfig()


class CategorizerConfig(BaseModel):
    """LangGraph + Ollama error categorizer settings."""

    ollama_host: str = "http://localhost:11434"
    model: str = "qwen2.5:3b"
    temperature: float = 0.0
    spans_per_call: int = Field(default=6, ge=1, le=32)
    max_retries: int = Field(default=2, ge=0, le=5)
    prompt_version: int = 2
    # Skip LLM classification for records whose WER is 0 (nothing to classify).
    timeout_s: float = 300.0


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class ModelConfig(BaseModel):
    name: str
    type: str  # registry key: mlx_whisper | mms | hf_whisper | ...
    repo: str | None = None
    repos_by_language: dict[Language, str] = Field(default_factory=dict)
    language_codes: dict[Language, str] = Field(default_factory=dict)
    enabled: bool = True
    requires_large_memory: bool = False

    @model_validator(mode="after")
    def _check_repo(self) -> ModelConfig:
        if not self.repo and not self.repos_by_language:
            raise ValueError(f"model '{self.name}': need `repo` or `repos_by_language`")
        return self

    def supports_language(self, lang: Language) -> bool:
        """A model with per-language repos only supports the mapped languages."""
        if self.repos_by_language:
            return lang in self.repos_by_language
        return True


class DatasetConfig(BaseModel):
    name: str
    type: str  # registry key: fleurs | common_voice | indicsuperb
    repo: str
    split: str = "test"
    samples_per_language: int = Field(default=200, ge=1)
    enabled: bool = True
    configs_by_language: dict[Language, str] = Field(default_factory=dict)
    # Corpus-level speaking style (all three Phase-1/2 corpora are read
    # speech; a conversational corpus would tag itself here).
    style: Literal["read_formal", "read_general", "conversational"] = "read_general"

    def supports_language(self, lang: Language) -> bool:
        return lang in self.configs_by_language


class ProfileConfig(BaseModel):
    """A named subset of the full benchmark (e.g. `smoke`)."""

    languages: list[Language] | None = None
    models: list[str] | None = None
    datasets: list[str] | None = None
    samples_per_language: int | None = None


class BenchConfig(BaseModel):
    run: RunConfig = RunConfig()
    hardware: HardwareConfig = HardwareConfig()
    languages: list[Language]
    audio: AudioConfig = AudioConfig()
    metrics: MetricsConfig = MetricsConfig()
    strata: StrataConfig = StrataConfig()
    categorizer: CategorizerConfig = CategorizerConfig()
    api: ApiConfig = ApiConfig()
    models: list[ModelConfig]
    datasets: list[DatasetConfig]
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)

    @field_validator("languages")
    @classmethod
    def _unique_languages(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("languages contains duplicates")
        return v

    @model_validator(mode="after")
    def _unique_names(self) -> BenchConfig:
        for kind, names in (
            ("models", [m.name for m in self.models]),
            ("datasets", [d.name for d in self.datasets]),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate names in `{kind}`")
        return self

    def apply_profile(self, profile_name: str) -> BenchConfig:
        """Return a copy of the config narrowed to the named profile."""
        if profile_name not in self.profiles:
            available = ", ".join(self.profiles) or "(none)"
            raise KeyError(f"profile '{profile_name}' not found; available: {available}")
        p = self.profiles[profile_name]
        cfg = self.model_copy(deep=True)
        if p.languages is not None:
            unknown = set(p.languages) - set(cfg.languages)
            if unknown:
                raise ValueError(f"profile languages not in config.languages: {unknown}")
            cfg.languages = list(p.languages)
        if p.models is not None:
            known = {m.name for m in cfg.models}
            unknown = set(p.models) - known
            if unknown:
                raise ValueError(f"profile models not defined: {unknown}")
            for m in cfg.models:
                m.enabled = m.name in p.models
        if p.datasets is not None:
            known = {d.name for d in cfg.datasets}
            unknown = set(p.datasets) - known
            if unknown:
                raise ValueError(f"profile datasets not defined: {unknown}")
            for d in cfg.datasets:
                d.enabled = d.name in p.datasets
        if p.samples_per_language is not None:
            for d in cfg.datasets:
                d.samples_per_language = p.samples_per_language
        return cfg

    def enabled_models(self) -> list[ModelConfig]:
        models = [m for m in self.models if m.enabled]
        if not self.run.allow_large_models:
            models = [m for m in models if not m.requires_large_memory]
        return models

    def enabled_datasets(self) -> list[DatasetConfig]:
        return [d for d in self.datasets if d.enabled]


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env support: KEY=VALUE lines, real environment always wins.

    Exists so secrets like HF_TOKEN live in a gitignored file instead of
    shell profiles or (never) the repo. No python-dotenv dependency — the
    grammar we need is one line.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config(path: str | Path = "config.yaml") -> BenchConfig:
    """Load, validate, and env-override the benchmark configuration."""
    _load_dotenv()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = BenchConfig.model_validate(raw)

    if cache_dir := os.environ.get("INDICASR_CACHE_DIR"):
        cfg.run.cache_dir = Path(cache_dir)
    if results_dir := os.environ.get("INDICASR_RESULTS_DIR"):
        cfg.run.results_dir = Path(results_dir)
    return cfg
