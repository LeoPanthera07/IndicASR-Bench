"""Error intelligence: alignment-based span extraction + LLM categorization."""

from indicasr_bench.errors.alignment import ErrorSpan, extract_error_spans
from indicasr_bench.errors.categorizer import categorize_run
from indicasr_bench.errors.taxonomy import ERROR_CATEGORIES, ClassifiedError

__all__ = [
    "ERROR_CATEGORIES",
    "ClassifiedError",
    "ErrorSpan",
    "categorize_run",
    "extract_error_spans",
]
