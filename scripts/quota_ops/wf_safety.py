#!/usr/bin/env python3
"""Shared path, argument, and bounded-subprocess safety helpers for quota-ops workflows."""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

_WINDOWS_RESERVED = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class WorkflowValidationError(ValueError):
    """Raised when workflow arguments, paths, or CLI tokens fail safety validation."""


def validate_no_flag(value: Any, field_name: str, *, max_len: int = 512) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowValidationError(f"{field_name} must be a non-empty string")
    if len(value) > max_len:
        raise WorkflowValidationError(f"{field_name} exceeds max length {max_len}")
    if value.startswith("-") or any(ord(ch) < 32 for ch in value):
        raise WorkflowValidationError(f"Unsafe CLI token for {field_name}: {value!r}")
    return value


def validate_workflow_args(
    args: Any,
    *,
    required_keys: Sequence[str] = (),
    allowed_keys: Sequence[str] = (),
) -> dict[str, Any]:
    if args is None:
        data: dict[str, Any] = {}
    elif isinstance(args, Mapping):
        data = dict(args)
    else:
        raise WorkflowValidationError("Workflow args must be a JSON object or null")

    allowed = set(required_keys) | set(allowed_keys)
    unexpected = sorted(set(data.keys()) - allowed)
    if unexpected:
        raise WorkflowValidationError(f"Unexpected workflow arg key(s): {unexpected}")
    missing = sorted(k for k in required_keys if k not in data or data[k] is None)
    if missing:
        raise WorkflowValidationError(f"Missing required workflow arg key(s): {missing}")
    return data


def validate_strict_number(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkflowValidationError(f"{field_name} must be a finite number (not bool), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise WorkflowValidationError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None:
        if (exclusive_min and fval <= min_value) or (not exclusive_min and fval < min_value):
            op = ">" if exclusive_min else ">="
            raise WorkflowValidationError(f"{field_name} must be {op} {min_value}, got {value!r}")
    return fval


def validate_strict_int(value: Any, field_name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkflowValidationError(f"{field_name} must be an integer (not bool/float), got {value!r}")
    if min_value is not None and value < min_value:
        raise WorkflowValidationError(f"{field_name} must be >= {min_value}, got {value!r}")
    return value


def resolve_safe_workspace_path(
    root: Path,
    raw_path: Any,
    *,
    field_name: str = "path",
    must_exist: bool = True,
    expect_kind: str = "file",
    allow_outside_root: bool = False,
) -> Path:
    """Resolve a user-supplied path safely within root, rejecting traversal and symlinks."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise WorkflowValidationError(f"{field_name} must be a non-empty path string")
    if "\x00" in raw_path:
        raise WorkflowValidationError(f"NUL byte rejected in {field_name}")
    if raw_path != raw_path.strip():
        raise WorkflowValidationError(f"Leading/trailing whitespace rejected in {field_name}: {raw_path!r}")
    if raw_path.startswith("-") or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise WorkflowValidationError(f"Unsafe {field_name}: {raw_path!r}")

    candidate_input = Path(raw_path)
    root_resolved = root.resolve()

    if candidate_input.is_absolute():
        if not allow_outside_root:
            raise WorkflowValidationError(f"Absolute path rejected for {field_name}: {raw_path!r}")
        anchor = candidate_input.anchor
        cur = Path(anchor) if anchor else Path("/")
        if cur.is_symlink():
            raise WorkflowValidationError(f"Symlink rejected in {field_name}: {cur}")
        for part in candidate_input.parts[1:]:
            if part in ("", "."):
                continue
            if part == "..":
                raise WorkflowValidationError(f"Path traversal rejected in {field_name}: {raw_path!r}")
            if ":" in part:
                raise WorkflowValidationError(f"ADS path rejected in {field_name}: {raw_path!r}")
            stem = part.rstrip(" .").split(".", 1)[0].upper()
            if stem in _WINDOWS_RESERVED:
                raise WorkflowValidationError(f"Reserved Windows name rejected in {field_name}: {part!r}")
            cur = cur / part
            if cur.is_symlink():
                raise WorkflowValidationError(f"Symlink rejected for {field_name}: {cur}")
        if candidate_input.is_symlink():
            raise WorkflowValidationError(f"Symlink rejected for {field_name}: {raw_path!r}")
        resolved = candidate_input.resolve(strict=False)
    else:
        # Reject Windows drive-relative paths like "C:foo.txt" and ADS colons.
        if ":" in raw_path:
            raise WorkflowValidationError(f"Drive-relative or ADS path rejected in {field_name}: {raw_path!r}")
        # Inspect raw segments before resolving to block traversal and Windows reserved names.
        normalized = raw_path.replace("\\", "/")
        parts = [p for p in normalized.split("/") if p != ""]
        if any(p == ".." for p in parts):
            raise WorkflowValidationError(f"Path traversal rejected in {field_name}: {raw_path!r}")
        for part in parts:
            stem = part.rstrip(" .").split(".", 1)[0].upper()
            if stem in _WINDOWS_RESERVED:
                raise WorkflowValidationError(f"Reserved Windows name rejected in {field_name}: {part!r}")
        # Walk raw path checking for symlinks at every existing segment.
        cur = root_resolved
        for part in parts:
            cur = cur / part
            if cur.is_symlink():
                raise WorkflowValidationError(f"Symlink rejected in {field_name}: {cur}")
        resolved = (root_resolved / candidate_input).resolve(strict=False)
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise WorkflowValidationError(f"Path escapes workspace root for {field_name}: {raw_path!r}") from exc

    if must_exist and not resolved.exists():
        raise WorkflowValidationError(f"Required {field_name} does not exist: {raw_path!r}")
    if resolved.exists():
        if expect_kind == "file" and not resolved.is_file():
            raise WorkflowValidationError(f"Expected regular file for {field_name}: {raw_path!r}")
        if expect_kind == "dir" and not resolved.is_dir():
            raise WorkflowValidationError(f"Expected directory for {field_name}: {raw_path!r}")
    return resolved


def terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_bounded_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run argv with shell=False, explicit cwd, bounded timeout, and tree cleanup."""
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise WorkflowValidationError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
    if not argv or not all(isinstance(t, str) for t in argv):
        raise WorkflowValidationError("argv must be a non-empty sequence of strings")

    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "shell": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(list(argv), **kwargs)
    except OSError as exc:
        return {
            "returncode": -1,
            "timed_out": False,
            "stdout": "",
            "stderr": f"OSError:{exc}",
        }

    try:
        stdout, stderr = proc.communicate(timeout=float(timeout_s))
        return {
            "returncode": int(proc.returncode),
            "timed_out": False,
            "stdout": stdout or "",
            "stderr": stderr or "",
        }
    except subprocess.TimeoutExpired:
        terminate_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            stdout, stderr = "", ""
        return {
            "returncode": int(proc.returncode) if proc.returncode is not None else -1,
            "timed_out": True,
            "stdout": stdout or "",
            "stderr": (stderr or "") + f"\nTIMEOUT after {timeout_s}s",
        }


def parse_json_stdout(result: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    raw = str(result.get("stdout", ""))
    if not raw.strip():
        return False, {"ok": False, "error": "empty_stdout", "stderr": str(result.get("stderr", ""))[:2000]}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, {
            "ok": False,
            "error": f"invalid_json_stdout:{exc.msg}",
            "raw_stdout_tail": raw[-2000:],
            "stderr": str(result.get("stderr", ""))[:2000],
        }
    if not isinstance(parsed, dict):
        return False, {"ok": False, "error": "stdout_json_not_object"}
    return True, parsed
