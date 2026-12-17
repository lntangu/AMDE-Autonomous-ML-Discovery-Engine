"""Cross-language ECMAScript/Python canonical JSON serialization and SHA-256 hashing.

Matches JavaScript ``JSON.stringify(canonicalSort(obj))`` byte-for-byte in UTF-8:
- Dict keys must be ``str`` (no implicit coercion/collisions) and are sorted by ECMA-262
  ``OrdinaryOwnPropertyKeys`` enumeration order: canonical array indices (``"0"``..``"4294967294"``
  without leading zeros) ascending numerically first, then remaining string keys sorted by
  UTF-16 code units (``Array.prototype.sort``).
- Strings emitted as compact UTF-8 (``ensure_ascii=False``) using ES2019 well-formed
  JSON stringification (unpaired surrogates escaped as lowercase ``\\ud800``..``\\udfff``).
- Finite numbers formatted using ECMA-262 ``Number::toString`` base-10 rules (``1.0`` -> ``"1"``,
  ``-0.0`` -> ``"0"``, ``1e-6`` -> ``"0.000001"``, ``1e-7`` -> ``"1e-7"``, ``1e21`` -> ``"1e+21"``)
  with an isolated ``Decimal`` context independent of caller ``decimal.getcontext()``.
- Integers outside the ECMAScript safe integer range ``[-(2**53-1), 2**53-1]``, ``NaN``,
  ``Infinity``, ``-Infinity``, and unsupported types raise ``ValueError`` / ``TypeError``.
- ``None`` is emitted explicitly as ``null``; omitted keys remain absent.
"""

from __future__ import annotations

import decimal
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

_MAX_ECMA_SAFE_INT = 9007199254740991
_MIN_ECMA_SAFE_INT = -9007199254740991
_MAX_ECMA_ARRAY_INDEX = 4294967294
_ECMA_DECIMAL_CTX = decimal.Context(prec=64, rounding=decimal.ROUND_HALF_EVEN)


def _ecma_array_index(key: str) -> int | None:
    """Return integer index iff ``key`` is a canonical ECMA-262 array index in ``[0, 2**32 - 2]``."""
    if key == "0":
        return 0
    if not key or not key.isascii() or key[0] == "0" or not key.isdigit():
        return None
    idx = int(key)
    return idx if idx <= _MAX_ECMA_ARRAY_INDEX else None


def _ecmascript_key_sort_key(key: str) -> tuple[int, int, bytes]:
    """Sort key matching ECMA-262 ``OrdinaryOwnPropertyKeys`` on ``Object.keys(o).sort()``."""
    idx = _ecma_array_index(key)
    if idx is not None:
        return (0, idx, b"")
    return (1, 0, key.encode("utf-16-be", errors="surrogatepass"))


def _ecmascript_quote_string(value: str) -> str:
    """Serialize a Python ``str`` matching ES2019 well-formed ``JSON.stringify``."""
    if not any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    parts: list[str] = ['"']
    buf: list[str] = []
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            if buf:
                parts.append(json.dumps("".join(buf), ensure_ascii=False, allow_nan=False)[1:-1])
                buf.clear()
            parts.append(f"\\u{code:04x}")
        else:
            buf.append(ch)
    if buf:
        parts.append(json.dumps("".join(buf), ensure_ascii=False, allow_nan=False)[1:-1])
    parts.append('"')
    return "".join(parts)


def _ecmascript_number_to_string(value: int | float) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and not isinstance(value, float):
        if value < _MIN_ECMA_SAFE_INT or value > _MAX_ECMA_SAFE_INT:
            raise ValueError(
                f"Integer {value} outside ECMAScript safe integer range "
                f"[{_MIN_ECMA_SAFE_INT}, {_MAX_ECMA_SAFE_INT}]; refusing silent precision loss."
            )
        return str(value)
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite number rejected in canonical JSON: {fval!r}")
    if fval == 0.0:
        return "0"
    sign = "-" if fval < 0.0 else ""
    abs_f = -fval if fval < 0.0 else fval

    dec = _ECMA_DECIMAL_CTX.normalize(Decimal(repr(abs_f)))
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
        return _ecmascript_quote_string(obj)
    if isinstance(obj, Mapping):
        validated: list[tuple[str, Any]] = []
        seen_keys: set[str] = set()
        for raw_k, v in obj.items():
            if not isinstance(raw_k, str):
                raise TypeError(
                    f"Canonical JSON object keys must be strings, got {type(raw_k).__name__}."
                )
            exact_k = str(raw_k)
            if exact_k in seen_keys:
                raise ValueError(f"Duplicate canonical JSON object key detected: {exact_k!r}")
            seen_keys.add(exact_k)
            validated.append((exact_k, v))
        items = sorted(validated, key=lambda kv: _ecmascript_key_sort_key(kv[0]))
        parts = [
            f"{_ecmascript_quote_string(k)}:{canonical_ecmascript_json_str(v)}"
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
