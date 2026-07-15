"""Reports: versioned JSON schema + builders (PDF arrives with design approval)."""

from indicasr_bench.report.build import build_report
from indicasr_bench.report.schema import (
    REPORT_SCHEMA_VERSION,
    BenchmarkReport,
    ErrorBreakdown,
    StratumRow,
    SummaryRowModel,
)

__all__ = [
    "REPORT_SCHEMA_VERSION",
    "BenchmarkReport",
    "ErrorBreakdown",
    "StratumRow",
    "SummaryRowModel",
    "build_report",
]
