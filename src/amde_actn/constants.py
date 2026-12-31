"""Constants and strict enumerations for ACTN."""

from __future__ import annotations

EXECUTION_STATUSES: frozenset[str] = frozenset({
    "PASSED",
    "FAILED",
    "PARTIAL",
    "CANCELLED",
})

TASK_STATUSES: frozenset[str] = frozenset({
    "PASSED",
    "FAILED",
    "SKIPPED",
    "CANCELLED",
})

VERIFICATION_STATUSES: frozenset[str] = frozenset({
    "LOCAL_ONLY",
    "SCHEMA_VALIDATED",
    "REPRODUCED",
    "UNVERIFIED",
    "QUARANTINED",
})

FAILURE_CATEGORIES: frozenset[str] = frozenset({
    "INSTALL_FAILURE",
    "IMPORT_FAILURE",
    "RUNTIME_EXCEPTION",
    "INVALID_OUTPUT",
    "PERFORMANCE_REGRESSION",
    "RESOURCE_EXHAUSTION",
    "COMPATIBILITY_ISSUE",
    "NON_DETERMINISTIC",
    "INFRASTRUCTURE_FAILURE",
    "CANCELLED",
})

TASK_CATEGORIES: frozenset[str] = frozenset({
    "correctness",
    "predictive_quality",
    "runtime",
    "memory",
    "reproducibility",
    "compatibility",
})

MAX_REPORT_BYTES = 5 * 1024 * 1024  # 5 MiB strict safety cap
MAX_TRACEBACK_CHARS = 4000
MAX_STRING_FIELD_CHARS = 2000
MAX_TASKS_PER_REPORT = 200
DEFAULT_QUICK_TEST_BUDGET_S = 12.0
DEFAULT_TASK_TIME_BUDGET_S = 10.0
DEFAULT_TASK_MAX_WALL_S = 60.0
DEFAULT_TASK_MAX_MEMORY_MB = 2048.0
DEFAULT_MAX_THREADS = 2
