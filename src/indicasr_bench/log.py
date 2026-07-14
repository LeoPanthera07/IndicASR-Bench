"""Logging setup: rich-styled console output, plain-file option via env.

Usage: ``from indicasr_bench.log import get_logger; log = get_logger(__name__)``.
Configured once, idempotently, on first import.
"""

from __future__ import annotations

import logging
import os

from rich.console import Console
from rich.logging import RichHandler

_CONFIGURED = False

console = Console()


def _configure() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = os.environ.get("INDICASR_LOG_LEVEL", "INFO").upper()
    handler = RichHandler(
        console=console,
        show_path=False,
        rich_tracebacks=True,
        markup=True,
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[handler],
    )
    # Third-party libraries are noisy at INFO.
    for noisy in ("urllib3", "filelock", "fsspec", "datasets", "huggingface_hub", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    return logging.getLogger(name)
