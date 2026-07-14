"""Config loading, validation, profiles, env overrides."""

from pathlib import Path

import pytest

from indicasr_bench.config import BenchConfig, load_config

MINIMAL = """
languages: [hi, en]
models:
  - name: whisper-tiny
    type: mlx_whisper
    repo: mlx-community/whisper-tiny
  - name: big
    type: mlx_whisper
    repo: mlx-community/whisper-large-v3-mlx
    requires_large_memory: true
  - name: indic
    type: hf_whisper
    repos_by_language: { hi: some/repo-hi }
datasets:
  - name: fleurs
    type: fleurs
    repo: google/fleurs
    configs_by_language: { hi: hi_in, en: en_us }
profiles:
  smoke:
    languages: [hi]
    models: [whisper-tiny]
    samples_per_language: 10
"""


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(MINIMAL, encoding="utf-8")
    return p


def test_loads_and_validates(config_file: Path):
    cfg = load_config(config_file)
    assert cfg.languages == ["hi", "en"]
    assert [m.name for m in cfg.models] == ["whisper-tiny", "big", "indic"]


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_config("does/not/exist.yaml")


def test_large_models_gated_by_default(config_file: Path):
    cfg = load_config(config_file)
    names = [m.name for m in cfg.enabled_models()]
    assert "big" not in names
    cfg.run.allow_large_models = True
    assert "big" in [m.name for m in cfg.enabled_models()]


def test_per_language_model_supports_only_mapped(config_file: Path):
    cfg = load_config(config_file)
    indic = next(m for m in cfg.models if m.name == "indic")
    assert indic.supports_language("hi")
    assert not indic.supports_language("en")


def test_profile_narrows_config(config_file: Path):
    cfg = load_config(config_file).apply_profile("smoke")
    assert cfg.languages == ["hi"]
    assert [m.name for m in cfg.enabled_models()] == ["whisper-tiny"]
    assert cfg.datasets[0].samples_per_language == 10


def test_unknown_profile_raises(config_file: Path):
    with pytest.raises(KeyError):
        load_config(config_file).apply_profile("nope")


def test_profile_with_unknown_model_raises(config_file: Path):
    raw = MINIMAL + "\n  bad:\n    models: [ghost]\n"
    p = config_file.parent / "bad.yaml"
    p.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p).apply_profile("bad")


def test_model_needs_some_repo():
    with pytest.raises(ValueError):
        BenchConfig.model_validate(
            {
                "languages": ["hi"],
                "models": [{"name": "x", "type": "mlx_whisper"}],
                "datasets": [],
            }
        )


def test_duplicate_model_names_rejected(config_file: Path):
    raw = MINIMAL.replace("name: big", "name: whisper-tiny")
    p = config_file.parent / "dup.yaml"
    p.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_env_overrides(config_file: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("INDICASR_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("INDICASR_RESULTS_DIR", str(tmp_path / "r"))
    cfg = load_config(config_file)
    assert cfg.run.cache_dir == tmp_path / "c"
    assert cfg.run.results_dir == tmp_path / "r"
