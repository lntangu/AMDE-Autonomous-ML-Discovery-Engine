"""Universal Core Runtime: lifecycle, config, error taxonomy, monotonic deadline, tracing, and plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import sys
import time
from typing import Any, Callable, Mapping


class AmdeV75Error(RuntimeError):
    """Base error for AMDE V7.5 Foundation."""


class ValidationError(AmdeV75Error):
    """Input, schema, or contract validation failure."""


class DivergenceError(AmdeV75Error):
    """Non-finite or out-of-bounds numerical state."""


class DeadlineExceededError(AmdeV75Error):
    """Task exceeded its monotonic deadline (PR-005)."""


class SecurityBoundaryError(AmdeV75Error):
    """Security or sandbox boundary violation (fail-closed)."""


class LifecycleState(str, Enum):
    CREATED = "CREATED"
    INITIALIZED = "INITIALIZED"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def reject_nonfinite_json(token: str) -> Any:
    raise ValidationError(f"Non-RFC8259 JSON token rejected: {token}")


def strict_json_dumps(obj: Any, *, sort_keys: bool = True, indent: int | None = None) -> str:
    try:
        return json.dumps(obj, sort_keys=sort_keys, indent=indent, allow_nan=False, ensure_ascii=False)
    except ValueError as exc:
        raise ValidationError(f"Non-finite value rejected in strict RFC-8259 JSON: {exc}") from exc


def _reject_nonfinite_float(token: str) -> float:
    import math

    val = float(token)
    if not math.isfinite(val):
        raise ValidationError(f"Non-finite float overflow rejected in strict RFC-8259 JSON: {token}")
    return val


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValidationError(f"Duplicate JSON object key rejected: {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=reject_nonfinite_json,
            parse_float=_reject_nonfinite_float,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed JSON: {exc}") from exc


@dataclass(frozen=True)
class RuntimeConfig:
    max_cpu_threads: int = 4
    max_memory_mib: int = 2048
    default_timeout_s: float = 30.0
    strict_numeric_contract: bool = True
    agkti_package_dir: str = "vendor/agkti_eng_pkg_v1.1.0"

    def __post_init__(self) -> None:
        if self.max_cpu_threads < 1 or self.max_cpu_threads > 64:
            raise ValidationError("max_cpu_threads must be in [1, 64]")
        if self.max_memory_mib < 16:
            raise ValidationError("max_memory_mib must be >= 16")
        if self.default_timeout_s <= 0.0:
            raise ValidationError("default_timeout_s must be > 0")


class StructuredLogger:
    """Emit structured JSON log lines with zero external logging dependencies."""

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self.records: list[dict[str, Any]] = []

    def emit(self, level: str, event: str, **fields: Any) -> dict[str, Any]:
        rec = {"ts": utc_now_iso(), "level": level.upper(), "event": event, **fields}
        self.records.append(rec)
        return rec


@dataclass
class MonotonicDeadline:
    timeout_s: float
    _start: float = field(default_factory=time.monotonic)

    def remaining_s(self) -> float:
        return max(0.0, self.timeout_s - (time.monotonic() - self._start))

    def check(self, label: str = "task") -> None:
        if self.remaining_s() <= 0.0:
            raise DeadlineExceededError(f"{label} exceeded monotonic deadline of {self.timeout_s}s")


class TaskOrchestrator:
    """Minimal synchronous lifecycle & cancellation-aware task runner."""

    def __init__(self, config: RuntimeConfig | None = None, logger: StructuredLogger | None = None) -> None:
        self.config = config or RuntimeConfig()
        self.logger = logger or StructuredLogger()
        self.state = LifecycleState.CREATED
        self._plugins: dict[str, Any] = {}
        self._cancelled = False

    def initialize(self) -> None:
        self.state = LifecycleState.INITIALIZED
        self.logger.emit("INFO", "runtime.initialized", max_cpu_threads=self.config.max_cpu_threads)

    def register_plugin(self, name: str, plugin: Any) -> None:
        if not name or not isinstance(name, str):
            raise ValidationError("plugin name must be non-empty string")
        self._plugins[name] = plugin

    def get_plugin(self, name: str) -> Any:
        return self._plugins[name]

    def list_plugins(self) -> list[str]:
        return sorted(self._plugins)

    def cancel(self) -> None:
        self._cancelled = True

    def run_task(self, name: str, fn: Callable[[MonotonicDeadline], Any], *, timeout_s: float | None = None) -> Any:
        dl = MonotonicDeadline(timeout_s=timeout_s or self.config.default_timeout_s)
        self.state = LifecycleState.RUNNING
        try:
            if self._cancelled:
                raise DeadlineExceededError(f"Task '{name}' cancelled before start")
            dl.check(name)
            result = fn(dl)
            dl.check(name)
            self.logger.emit("INFO", "task.completed", task=name, remaining_s=round(dl.remaining_s(), 4))
            self.state = LifecycleState.INITIALIZED
            return result
        except Exception as exc:
            self.state = LifecycleState.FAILED
            self.logger.emit("ERROR", "task.failed", task=name, error=type(exc).__name__, msg=str(exc))
            raise

    def shutdown(self) -> None:
        self.state = LifecycleState.STOPPING
        self._plugins.clear()
        self.state = LifecycleState.STOPPED


def check_version_compatible(required_major_minor: str, actual: str) -> bool:
    req = required_major_minor.split(".")[:2]
    act = actual.split(".")[:2]
    return req == act


def redact_env(env: Mapping[str, str]) -> dict[str, str]:
    """Strip potential secrets and loader-hijacking vars before logging or spawning isolated subprocesses."""
    deny_substrings = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH", "PASS", "COOKIE", "SESSION", "BEARER", "PRIVATE", "DATABASE_URL")
    deny_exact = frozenset({"LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONSTARTUP", "PYTHONINSPECT", "BASH_ENV", "ENV", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GITHUB_PAT"})
    return {
        k: v
        for k, v in env.items()
        if k.upper() not in deny_exact and not any(d in k.upper() for d in deny_substrings) and not k.upper().endswith("_PAT")
    }
