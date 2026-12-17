"""Cross-language ECMAScript/Python canonical JSON serialization and SHA-256 hashing.

Matches JavaScript ``JSON.stringify(canonicalSort(obj))`` byte-for-byte in UTF-8:
- Dict keys converted to ``str`` and sorted by UTF-16BE code units (ECMA-262 ``Array.prototype.sort``).
- Strings emitted as compact UTF-8 (``ensure_ascii=False``) using standard JSON escaping.
- Finite numbers formatted using ECMA-262 ``Number::toString`` base-10 rules (``1.0`` -> ``"1"``,
  ``-0.0`` -> ``"0"``, ``1e-6`` -> ``"0.000001"``, ``1e-7`` -> ``"1e-7"``, ``1e21`` -> ``"1e+21"``).
- ``NaN``, ``Infinity``, ``-Infinity``, and unsupported types raise ``ValueError`` / ``TypeError``.
- ``None`` is emitted explicitly as ``null``; omitted keys remain absent.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any


def _ecmascript_number_to_string(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, float):
        if -9007199254740991 <= value <= 9007199254740991:
            return str(value)
        value = float(value)
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite number rejected in canonical JSON: {fval!r}")
    if fval == 0.0:
        return "0"
    sign = "-" if fval < 0.0 else ""
    abs_f = -fval if fval < 0.0 else fval

    dec = Decimal(repr(abs_f)).normalize()
    dtup = dec.as_tuple()
    digits = "".join(str(d) for d in dtup.digits).rstrip("0") or "0"
    exp = int(dtup.exponent) + (len(dtup.digits) - len(digits))
    # Number is s * 10^(n - k), where len(s) == k and n == k + exp
    k = len(digits)
    n = k + exp
    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    exp_val = n - 1
    exp_str = f"e+{exp_val}" if exp_val > 0 else f"e{exp_val}"
    if k == 1:
        return sign + digits + exp_str
    return sign + digits[0] + "." + digits[1:] + exp_str


def canonical_ecmascript_json_str(obj: Any) -> str:
    """Serialize ``obj`` to canonical compact JSON matching JS ``JSON.stringify(canonicalSort(obj))``."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, (int, float)):
        return _ecmascript_number_to_string(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False, allow_nan=False)
    if isinstance(obj, Mapping):
        items = sorted(
            ((str(k), v) for k, v in obj.items()),
            key=lambda kv: kv[0].encode("utf-16-be"),
        )
        parts = [
            f"{json.dumps(k, ensure_ascii=False, allow_nan=False)}:{canonical_ecmascript_json_str(v)}"
            for k, v in items
        ]
        return "{" + ",".join(parts) + "}"
    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        return "[" + ",".join(canonical_ecmascript_json_str(item) for item in obj) + "]"
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def canonical_ecmascript_json_bytes(obj: Any) -> bytes:
    """Encode ``canonical_ecmascript_json_str(obj)`` as UTF-8 bytes."""
    return canonical_ecmascript_json_str(obj).encode("utf-8")


def canonical_ecmascript_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest over ``canonical_ecmascript_json_bytes(obj)``."""
    return hashlib.sha256(canonical_ecmascript_json_bytes(obj)).hexdigest()


def raw_bytes_sha256(data: bytes) -> str:
    """Compute raw-byte SHA-256 hex digest of binary/UTF-8 bytes."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"Expected bytes/bytearray, got {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()
