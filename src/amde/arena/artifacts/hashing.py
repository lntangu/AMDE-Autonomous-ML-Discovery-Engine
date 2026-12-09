"""Deterministic SHA-256 hashing and strict RFC 8259 JSON serialization."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC8259 JSON constant rejected: {token}")


def sanitize_rfc8259(obj: Any) -> Any:
    """Recursively convert non-finite floats into explicit RFC 8259 strings."""
    if isinstance(obj, float) and not math.isfinite(obj):
        if math.isnan(obj):
            return "NaN"
        return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {str(k): sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_rfc8259(v) for v in obj]
    return obj


def safe_json_dumps(obj: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    """Serialize obj to strict RFC 8259 JSON (no bare NaN/Infinity)."""
    clean = sanitize_rfc8259(obj)
    return json.dumps(clean, indent=indent, sort_keys=sort_keys, allow_nan=False)


def safe_json_loads(text: str) -> Any:
    """Parse strict RFC 8259 JSON, rejecting non-standard NaN/Infinity tokens."""
    return json.loads(text, parse_constant=_reject_nonfinite)


def canonical_json_sha256(obj: Any) -> str:
    """Compute canonical SHA-256 over deterministic compact JSON."""
    encoded = json.dumps(
        sanitize_rfc8259(obj),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Compute raw-byte SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_rfc8259_json(path: str | Path, payload: Any) -> str:
    """Write strict RFC 8259 JSON to disk with POSIX LF endings and return its SHA-256."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(safe_json_dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(target)
