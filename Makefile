# IndicASR-Bench — developer entrypoints.
# Uses uv (https://docs.astral.sh/uv/). Fallback: `pip install -e ".[dev]"`.

.PHONY: install test test-all lint typecheck bench-smoke bench serve clean-cache

install:
	uv sync --extra dev

test:
	uv run pytest -m "not integration"

test-all:
	uv run pytest

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src/indicasr_bench

# Whisper-tiny on ~10 Hindi + 10 English FLEURS clips; prints a WER table.
bench-smoke:
	uv run indicasr bench --profile smoke

bench:
	uv run indicasr bench

# Results API + Swagger UI (http://127.0.0.1:8000/docs).
serve:
	uv run indicasr serve

# Remove cached datasets/audio (NOT results). Frees disk on the 512GB SSD.
clean-cache:
	uv run indicasr clean-cache
