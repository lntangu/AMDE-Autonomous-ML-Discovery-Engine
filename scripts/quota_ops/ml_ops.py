#!/usr/bin/env python3
"""Hardened ML/dataset/checkpoint/benchmark utilities for AIM ULTRA quota-ops v1.1.

Reuses canonical repository implementations where available:
- src/amde/arena/artifacts/hashing.py (sha256_file, canonical_json_sha256, safe_json_loads)
- Lazy import of src/amde/validation/split.py:compute_duplicate_groups
- Lazy import of src/amde/arena/datasets/leakage_audit.py:audit_split_leakage
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from amde.arena.artifacts.hashing import canonical_json_sha256, safe_json_loads, sha256_file

UNSAFE_PICKLE_EXTS = frozenset({".pt", ".pth", ".pkl", ".pickle", ".joblib", ".bin", ".ckpt"})
SAFETENSORS_HEADER_LIMIT = 64 * 1024 * 1024  # 64 MiB hard cap
DEFAULT_MAX_DATASET_BYTES = 256 * 1024 * 1024  # 256 MiB streaming safety cap
DEFAULT_MAX_JSON_BYTES = 32 * 1024 * 1024  # 32 MiB JSON safety cap
DEFAULT_MAX_ROWS = 500_000

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_MISSING_SENTINEL = object()


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _load_json_safe(path: Path, *, max_bytes: int = DEFAULT_MAX_JSON_BYTES) -> tuple[bool, Any, str | None]:
    if path.is_symlink():
        return False, None, f"symlink_rejected:{path}"
    if not path.is_file():
        return False, None, f"file_not_found:{path}"
    try:
        size = path.stat().st_size
        if size > max_bytes:
            return False, None, f"file_too_large:{size}>{max_bytes}"
        text = path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return False, None, f"invalid_utf8:{exc.reason}"
    except OSError as exc:
        return False, None, f"os_error:{exc}"
    try:
        data = safe_json_loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, None, f"invalid_json:{exc}"
    return True, data, None


def _canonicalize_scalar(val: Any) -> str:
    """Canonical representation for numeric/string normalization (distinct from exact raw)."""
    if val is _MISSING_SENTINEL:
        return "<MISSING_KEY>"
    if val is None:
        return "<NULL>"
    if isinstance(val, bool):
        return f"b:{int(val)}"
    if isinstance(val, (int, float)):
        if not math.isfinite(val):
            return f"f:{val}"
        return f"n:{float(val):.12g}" if float(val) != 0.0 else "n:0"
    if isinstance(val, (dict, list)):
        return "j:" + canonical_json_sha256(val)
    text = unicodedata.normalize("NFC", str(val).strip())
    if text == "":
        return "<EMPTY>"
    if text.lower() in {"nan", "none", "null"}:
        return "<NULL>"
    try:
        num = float(text)
        if math.isfinite(num):
            return f"n:{num:.12g}" if num != 0.0 else "n:0"
    except ValueError:
        pass
    return f"s:{text}"


def _exact_scalar(val: Any) -> str:
    """Lossless type-preserving representation distinguishing missing key, null, and empty."""
    if val is _MISSING_SENTINEL:
        return "<MISSING_KEY>"
    if val is None:
        return "<NULL>"
    if isinstance(val, bool):
        return f"b:{int(val)}"
    if isinstance(val, int):
        return f"i:{val}"
    if isinstance(val, float):
        return f"f:{val!r}"
    if isinstance(val, (dict, list)):
        return "j:" + canonical_json_sha256(val)
    return f"s:{val}"


def _iter_dataset_records(
    path: Path,
    fmt: str,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Bounded-memory streaming reader preserving missing-key vs null vs empty string."""
    errors: list[str] = []
    if fmt == "csv":
        header: list[str] = []
        records: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8", errors="strict", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, [])
                if not header:
                    return [], [], ["empty_csv_header"]
                for idx, row in enumerate(reader, start=2):
                    if len(records) >= max_rows:
                        errors.append(f"row_limit_exceeded:{max_rows}")
                        break
                    if len(row) != len(header):
                        errors.append(f"line_{idx}:expected_{len(header)}_cols_got_{len(row)}")
                        if len(errors) >= 20:
                            errors.append("truncated_schema_errors")
                            break
                        continue
                    records.append({col: val for col, val in zip(header, row)})
        except UnicodeDecodeError as exc:
            errors.append(f"invalid_utf8:{exc.reason}")
        except (OSError, csv.Error) as exc:
            errors.append(f"csv_read_error:{exc}")
        return header, records, errors

    if fmt == "jsonl":
        keys_order: list[str] = []
        seen_keys: set[str] = set()
        records = []
        try:
            with path.open("r", encoding="utf-8", errors="strict") as handle:
                for idx, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if len(records) >= max_rows:
                        errors.append(f"row_limit_exceeded:{max_rows}")
                        break
                    try:
                        obj = safe_json_loads(stripped)
                    except (json.JSONDecodeError, ValueError) as exc:
                        errors.append(f"line_{idx}:invalid_json:{exc}")
                        if len(errors) >= 20:
                            errors.append("truncated_schema_errors")
                            break
                        continue
                    if not isinstance(obj, dict):
                        errors.append(f"line_{idx}:expected_object")
                        continue
                    for key in obj.keys():
                        if key not in seen_keys:
                            seen_keys.add(key)
                            keys_order.append(key)
                    records.append(obj)
        except UnicodeDecodeError as exc:
            errors.append(f"invalid_utf8:{exc.reason}")
        except OSError as exc:
            errors.append(f"jsonl_read_error:{exc}")
        return keys_order, records, errors

    return [], [], [f"unsupported_format:{fmt}"]


def _hash_record(rec: dict[str, Any], cols: list[str], *, canonical: bool) -> str:
    fn = _canonicalize_scalar if canonical else _exact_scalar
    payload = [fn(rec.get(c, _MISSING_SENTINEL)) for c in cols]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def inspect_dataset(
    path: Path,
    *,
    fmt: str | None = None,
    required_columns: list[str] | None = None,
    eval_path: Path | None = None,
    metadata_path: Path | None = None,
    group_column: str | None = None,
    timestamp_column: str | None = None,
    max_bytes: int = DEFAULT_MAX_DATASET_BYTES,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Validate CSV/JSONL schema, dedup, exact & canonical overlap, group/temporal checks.

    NOTE: This CLI check does NOT perform near-duplicate similarity auditing and NEVER
    certifies a dataset as globally leakage-free. For array/DataFrame split auditing,
    call audit_tabular_split_leakage() which delegates to canonical amde.arena.datasets.leakage_audit.
    """
    if path.is_symlink():
        return {"ok": False, "error": f"symlink_rejected:{path}"}
    if not path.is_file():
        return {"ok": False, "error": f"dataset_not_found:{path}"}
    size_bytes = path.stat().st_size
    if size_bytes > max_bytes:
        return {"ok": False, "error": f"dataset_too_large:{size_bytes}>{max_bytes}"}

    resolved_fmt = fmt or path.suffix.lstrip(".").lower()
    if resolved_fmt == "ndjson":
        resolved_fmt = "jsonl"
    if resolved_fmt not in {"csv", "jsonl"}:
        return {"ok": False, "error": f"unsupported_format:{resolved_fmt}"}

    header, records, schema_errors = _iter_dataset_records(path, resolved_fmt, max_rows=max_rows)
    missing_key_counts = {col: 0 for col in header}
    null_counts = {col: 0 for col in header}
    empty_string_counts = {col: 0 for col in header}
    exact_hashes: set[str] = set()
    canonical_hashes: set[str] = set()
    exact_duplicates = 0
    canonical_duplicates = 0

    for rec in records:
        for col in header:
            val = rec.get(col, _MISSING_SENTINEL)
            if val is _MISSING_SENTINEL:
                missing_key_counts[col] += 1
            elif val is None or (isinstance(val, str) and val.strip().lower() in {"nan", "none", "null"}):
                null_counts[col] += 1
            elif isinstance(val, str) and val.strip() == "":
                empty_string_counts[col] += 1
        eh = _hash_record(rec, header, canonical=False)
        ch = _hash_record(rec, header, canonical=True)
        if eh in exact_hashes:
            exact_duplicates += 1
        else:
            exact_hashes.add(eh)
        if ch in canonical_hashes:
            canonical_duplicates += 1
        else:
            canonical_hashes.add(ch)

    missing_required = sorted(set(required_columns or []) - set(header))

    contamination: dict[str, Any] | None = None
    if eval_path is not None:
        if eval_path.is_symlink():
            contamination = {"ok": False, "status": "symlink_rejected", "error": f"symlink_rejected:{eval_path}"}
        elif not eval_path.is_file():
            contamination = {"ok": False, "status": "missing_eval_file", "error": f"eval_file_not_found:{eval_path}"}
        elif eval_path.stat().st_size > max_bytes:
            contamination = {"ok": False, "status": "eval_too_large", "error": "eval_file_exceeds_max_bytes"}
        else:
            eval_fmt = eval_path.suffix.lstrip(".").lower()
            if eval_fmt == "ndjson":
                eval_fmt = "jsonl"
            eval_header, eval_records, eval_errors = _iter_dataset_records(eval_path, eval_fmt, max_rows=max_rows)
            shared = sorted(set(header) & set(eval_header))
            if not shared:
                contamination = {
                    "ok": False,
                    "status": "incompatible_schemas",
                    "eval_path": str(eval_path),
                    "eval_sha256": sha256_file(eval_path),
                    "eval_rows": len(eval_records),
                    "exact_row_overlap": None,
                    "canonical_row_overlap": None,
                    "group_overlap": None,
                    "temporal_violation": None,
                    "near_duplicate_check": "not_performed",
                    "schema_errors": eval_errors,
                }
            else:
                tr_exact = {_hash_record(r, shared, canonical=False) for r in records}
                ev_exact = {_hash_record(r, shared, canonical=False) for r in eval_records}
                tr_canon = {_hash_record(r, shared, canonical=True) for r in records}
                ev_canon = {_hash_record(r, shared, canonical=True) for r in eval_records}
                exact_ov = len(tr_exact & ev_exact)
                canon_ov = len(tr_canon & ev_canon)

                group_ov: int | None = None
                if group_column:
                    if group_column in header and group_column in eval_header:
                        tg = {_canonicalize_scalar(r.get(group_column, _MISSING_SENTINEL)) for r in records}
                        eg = {_canonicalize_scalar(r.get(group_column, _MISSING_SENTINEL)) for r in eval_records}
                        group_ov = len(tg & eg)
                    else:
                        eval_errors.append(f"missing_group_column:{group_column}")

                temporal_violation: bool | None = None
                if timestamp_column:
                    if timestamp_column in header and timestamp_column in eval_header:
                        def _parse_ts(raw_val: Any) -> tuple[bool, float | None, str | None]:
                            if raw_val is _MISSING_SENTINEL or raw_val is None:
                                return True, None, None
                            if isinstance(raw_val, bool):
                                return False, None, None
                            if isinstance(raw_val, (int, float)):
                                fv = float(raw_val)
                                return (True, fv, "numeric") if math.isfinite(fv) else (False, None, None)
                            if isinstance(raw_val, str):
                                s = raw_val.strip()
                                if s == "" or s.lower() in {"nan", "none", "null"}:
                                    return True, None, None
                                try:
                                    fv = float(s)
                                    return (True, fv, "numeric") if math.isfinite(fv) else (False, None, None)
                                except ValueError:
                                    norm = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
                                    try:
                                        dt = datetime.fromisoformat(norm)
                                    except ValueError:
                                        return False, None, None
                                    if dt.tzinfo is None or dt.utcoffset() is None:
                                        return False, None, "iso_naive"
                                    try:
                                        epoch_s = (dt - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
                                    except (ValueError, OSError, OverflowError):
                                        return False, None, None
                                    if not math.isfinite(epoch_s):
                                        return False, None, None
                                    return True, epoch_s, "iso_aware"
                            return False, None, None

                        tr_ts: list[float] = []
                        ev_ts: list[float] = []
                        seen_kinds: set[str] = set()
                        ts_errors: list[str] = []
                        ts_truncated = False

                        def _record_ts_error(msg: str) -> None:
                            nonlocal ts_truncated
                            if len(ts_errors) < 20:
                                ts_errors.append(msg)
                            else:
                                ts_truncated = True

                        for split_name, split_rows, target_ts in (
                            ("train", records, tr_ts),
                            ("eval", eval_records, ev_ts),
                        ):
                            for r in split_rows:
                                raw_ts = r.get(timestamp_column, _MISSING_SENTINEL)
                                ok_t, tv, kind = _parse_ts(raw_ts)
                                if kind is not None:
                                    seen_kinds.add(kind)
                                if not ok_t:
                                    if kind == "iso_naive":
                                        _record_ts_error(f"naive_or_unaware_iso_timestamp:{split_name}:{raw_ts!r}")
                                    else:
                                        _record_ts_error(f"invalid_{split_name}_timestamp:{raw_ts!r}")
                                elif tv is not None:
                                    target_ts.append(tv)

                        if len(seen_kinds) > 1:
                            _record_ts_error(f"mixed_timestamp_formats:{','.join(sorted(seen_kinds))}")

                        if ts_truncated:
                            ts_errors = ts_errors[:19] + ["truncated_timestamp_errors"]
                        eval_errors.extend(ts_errors)

                        if tr_ts and ev_ts and not eval_errors:
                            temporal_violation = max(tr_ts) > min(ev_ts)
                        elif not eval_errors:
                            eval_errors.append(f"empty_timestamp_column:{timestamp_column}")
                    else:
                        eval_errors.append(f"missing_timestamp_column:{timestamp_column}")

                contaminated = (
                    exact_ov > 0
                    or canon_ov > 0
                    or (group_ov is not None and group_ov > 0)
                    or bool(temporal_violation)
                )
                contamination = {
                    "ok": not contaminated and not eval_errors,
                    "status": "contaminated" if contaminated else ("schema_error" if eval_errors else "no_checked_overlap"),
                    "eval_path": str(eval_path),
                    "eval_sha256": sha256_file(eval_path),
                    "eval_rows": len(eval_records),
                    "shared_columns": shared,
                    "exact_row_overlap": exact_ov,
                    "canonical_row_overlap": canon_ov,
                    "group_overlap": group_ov,
                    "temporal_violation": temporal_violation,
                    "near_duplicate_check": "not_performed",
                    "leakage_free_certified": False,
                    "schema_errors": eval_errors,
                }

    license_info: dict[str, Any] | None = None
    if metadata_path is not None:
        meta_ok, meta, meta_err = _load_json_safe(metadata_path)
        if not meta_ok:
            license_info = {"ok": False, "error": meta_err}
        elif not isinstance(meta, dict):
            license_info = {"ok": False, "error": "metadata_must_be_object"}
        else:
            lic = meta.get("license_spdx") or meta.get("license")
            source = meta.get("source")
            license_info = {
                "license": lic if isinstance(lic, str) else None,
                "source": source if isinstance(source, str) else None,
                "ok": isinstance(lic, str) and bool(lic.strip()) and isinstance(source, str) and bool(source.strip()),
            }

    ok = (
        not schema_errors
        and not missing_required
        and (contamination is None or bool(contamination.get("ok")))
        and (license_info is None or bool(license_info.get("ok")))
    )
    return {
        "ok": ok,
        "path": str(path),
        "format": resolved_fmt,
        "size_bytes": size_bytes,
        "sha256": sha256_file(path),
        "columns": header,
        "row_count": len(records),
        "unique_exact_rows": len(exact_hashes),
        "duplicate_rows": exact_duplicates,
        "canonical_duplicate_rows": canonical_duplicates,
        "missing_key_counts": missing_key_counts,
        "null_counts": null_counts,
        "empty_string_counts": empty_string_counts,
        "missing_required_columns": missing_required,
        "schema_errors": schema_errors,
        "contamination": contamination,
        "provenance": license_info,
        "leakage_scope_note": "Exact/canonical row & optional group/temporal checks only; near-duplicate similarity is NOT checked.",
    }


def audit_tabular_split_leakage(X: Any, split: Any) -> dict[str, Any]:
    """Lazy-delegate array/DataFrame split auditing to canonical amde.arena.datasets.leakage_audit."""
    from amde.arena.datasets.leakage_audit import audit_split_leakage

    return audit_split_leakage(X, split).to_dict()


def compute_canonical_duplicate_groups(X: Any) -> Any:
    """Lazy-delegate feature duplicate grouping to canonical amde.validation.split."""
    from amde.validation.split import compute_duplicate_groups

    return compute_duplicate_groups(X)


def _inspect_safetensors_header(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size < 8:
        return {"ok": False, "format": "safetensors", "error": "safetensors_truncated_header_length"}
    try:
        with path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            if header_len == 0 or header_len > SAFETENSORS_HEADER_LIMIT or 8 + header_len > size:
                return {"ok": False, "format": "safetensors", "error": f"safetensors_invalid_header_len:{header_len}"}
            header_bytes = handle.read(header_len)
    except OSError as exc:
        return {"ok": False, "format": "safetensors", "error": f"safetensors_io_error:{exc}"}

    try:
        header = safe_json_loads(header_bytes.decode("utf-8", errors="strict"))
    except UnicodeDecodeError as exc:
        return {"ok": False, "format": "safetensors", "error": f"safetensors_invalid_utf8:{exc.reason}"}
    except (json.JSONDecodeError, ValueError) as exc:
        return {"ok": False, "format": "safetensors", "error": f"safetensors_invalid_json:{exc}"}

    if not isinstance(header, dict):
        return {"ok": False, "format": "safetensors", "error": "safetensors_header_not_object"}

    metadata = header.get("__metadata__", {})
    if metadata is not None and not isinstance(metadata, dict):
        return {"ok": False, "format": "safetensors", "error": "safetensors_metadata_not_object"}

    data_section_len = size - 8 - header_len
    dtypes: dict[str, int] = {}
    total_params = 0
    ranges: list[tuple[int, int, str]] = []
    errors: list[str] = []

    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    for name, info in sorted(tensors.items()):
        if not isinstance(name, str) or not name.strip():
            errors.append("empty_tensor_name")
            continue
        if not isinstance(info, dict):
            errors.append(f"{name}:tensor_entry_not_object")
            continue
        dt = info.get("dtype")
        if not isinstance(dt, str) or dt not in _SAFETENSORS_DTYPE_BYTES:
            errors.append(f"{name}:unsupported_dtype:{dt!r}")
            continue
        shape = info.get("shape")
        if not isinstance(shape, list):
            errors.append(f"{name}:shape_not_list")
            continue
        elem_count = 1
        shape_valid = True
        for dim in shape:
            if not _is_strict_int(dim) or dim <= 0:
                errors.append(f"{name}:invalid_dimension:{dim!r}")
                shape_valid = False
                break
            elem_count *= dim
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_strict_int(offsets[0])
            or not _is_strict_int(offsets[1])
        ):
            errors.append(f"{name}:invalid_data_offsets:{offsets!r}")
            continue
        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > data_section_len:
            errors.append(f"{name}:out_of_bounds_offsets:[{start},{end}]>{data_section_len}")
            continue
        if shape_valid:
            expected_bytes = elem_count * _SAFETENSORS_DTYPE_BYTES[dt]
            actual_bytes = end - start
            if actual_bytes != expected_bytes:
                errors.append(f"{name}:byte_len_mismatch:expected={expected_bytes},actual={actual_bytes}")
                continue
            total_params += elem_count
        dtypes[dt] = dtypes.get(dt, 0) + 1
        ranges.append((start, end, name))

    # Reject overlapping tensor data ranges.
    ranges.sort(key=lambda r: (r[0], r[1]))
    for idx in range(1, len(ranges)):
        prev_start, prev_end, prev_name = ranges[idx - 1]
        cur_start, cur_end, cur_name = ranges[idx]
        if cur_start < prev_end:
            errors.append(f"overlapping_offsets:{prev_name}[{prev_start},{prev_end}]/{cur_name}[{cur_start},{cur_end}]")

    if errors:
        return {
            "ok": False,
            "format": "safetensors",
            "tensor_count": len(tensors),
            "errors": errors[:20],
            "unsafe_load_performed": False,
        }
    return {
        "ok": True,
        "format": "safetensors",
        "tensor_count": len(tensors),
        "estimated_param_count": total_params,
        "dtypes": dtypes,
        "metadata_keys": sorted(metadata.keys()) if isinstance(metadata, dict) else [],
        "unsafe_load_performed": False,
    }


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    """Safely inspect checkpoint metadata without executing pickle deserialization."""
    if path.is_symlink():
        return {"ok": False, "error": f"symlink_rejected:{path}", "unsafe_load_performed": False}
    if not path.exists():
        return {"ok": False, "error": f"checkpoint_not_found:{path}", "unsafe_load_performed": False}

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and not p.is_symlink())
        symlinks = sorted(p.name for p in path.iterdir() if p.is_symlink())
        if symlinks:
            return {"ok": False, "error": f"symlink_entries_rejected:{symlinks}", "unsafe_load_performed": False}
        entries = [
            {"name": item.name, "size_bytes": item.stat().st_size, "sha256": sha256_file(item)}
            for item in files
        ]
        sidecars: dict[str, Any] = {}
        for item in files:
            if item.suffix.lower() == ".json":
                ok_j, data, err_j = _load_json_safe(item)
                sidecars[item.name] = (
                    (sorted(data.keys()) if isinstance(data, dict) else type(data).__name__)
                    if ok_j
                    else f"parse_error:{err_j}"
                )
        return {
            "ok": True,
            "path": str(path),
            "kind": "directory",
            "file_count": len(entries),
            "total_bytes": sum(e["size_bytes"] for e in entries),
            "files": entries,
            "json_sidecar_keys": sidecars,
            "unsafe_load_performed": False,
        }

    ext = path.suffix.lower()
    base: dict[str, Any] = {
        "path": str(path),
        "kind": "file",
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "unsafe_load_performed": False,
    }
    if ext == ".safetensors":
        base.update(_inspect_safetensors_header(path))
        return base
    if ext == ".json":
        ok_j, payload, err_j = _load_json_safe(path)
        if not ok_j:
            base.update({"ok": False, "format": "json", "error": err_j})
            return base
        base.update(
            {
                "ok": True,
                "format": "json",
                "top_level_keys": sorted(payload.keys()) if isinstance(payload, dict) else None,
                "has_optimizer_state": bool(isinstance(payload, dict) and any("optimizer" in k.lower() for k in payload.keys())),
            }
        )
        return base
    if ext in UNSAFE_PICKLE_EXTS:
        base.update(
            {
                "ok": True,
                "format": ext.lstrip("."),
                "inspection_status": "unsafe_pickle_skipped",
                "note": "Refused to deserialize binary/pickle checkpoint for security; verify via sidecar JSON/safetensors.",
            }
        )
        return base
    base.update({"ok": True, "format": ext.lstrip(".") or "unknown", "inspection_status": "hash_only"})
    return base


_LOSS_RE = re.compile(r"\b(?:train_)?loss\s*[=:]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf)\b", re.I)
_STEP_RE = re.compile(r"\b(?:step|epoch)\s*[=:]?\s*(\d+)\b", re.I)
_OOM_RE = re.compile(r"\b(out of memory|cuda oom|memoryerror)\b", re.I)
_CKPT_RE = re.compile(r"(?:saved?|writing)\s+checkpoint\s*(?:to|:)?\s*(\S+)", re.I)


def summarize_training_log(
    path: Path,
    *,
    metric_key: str = "eval_loss",
    metric_direction: str = "lower",
) -> dict[str, Any]:
    """Summarize JSONL or plain-text training logs without dumping raw records."""
    if path.is_symlink():
        return {"ok": False, "error": f"symlink_rejected:{path}"}
    if not path.is_file():
        return {"ok": False, "error": f"training_log_not_found:{path}"}
    if metric_direction not in {"lower", "higher"}:
        return {"ok": False, "error": f"invalid_metric_direction:{metric_direction}"}

    losses: list[float] = []
    metrics: list[tuple[int | None, float]] = []
    max_step: int | None = None
    non_finite_count = 0
    oom_events = 0
    traceback_count = 0
    malformed_jsonl_lines = 0
    checkpoints: list[str] = []
    line_count = 0
    jsonl_records = 0

    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line_count += 1
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        malformed_jsonl_lines += 1
                        continue
                    if isinstance(rec, dict):
                        jsonl_records += 1
                        step_val = rec.get("step", rec.get("epoch"))
                        step_int = int(step_val) if _is_strict_number(step_val) and math.isfinite(step_val) else None
                        if step_int is not None:
                            max_step = step_int if max_step is None else max(max_step, step_int)
                        for k in ("loss", "train_loss"):
                            v = rec.get(k)
                            if _is_strict_number(v):
                                if math.isfinite(v):
                                    losses.append(float(v))
                                else:
                                    non_finite_count += 1
                            elif isinstance(v, str) and v.strip().lower() in {"nan", "inf", "-inf"}:
                                non_finite_count += 1
                        mv = rec.get(metric_key)
                        if _is_strict_number(mv):
                            if math.isfinite(mv):
                                metrics.append((step_int, float(mv)))
                            else:
                                non_finite_count += 1
                        ckpt = rec.get("checkpoint") or rec.get("checkpoint_path")
                        if isinstance(ckpt, str):
                            checkpoints.append(ckpt)
                        continue

                if "Traceback (most recent call last):" in line:
                    traceback_count += 1
                if _OOM_RE.search(line):
                    oom_events += 1
                step_match = _STEP_RE.search(line)
                if step_match:
                    step_val = int(step_match.group(1))
                    max_step = step_val if max_step is None else max(max_step, step_val)
                for match in _LOSS_RE.finditer(line):
                    raw = match.group(1).lower()
                    if raw in {"nan", "inf", "-inf"}:
                        non_finite_count += 1
                    else:
                        parsed_loss = float(raw)
                        if math.isfinite(parsed_loss):
                            losses.append(parsed_loss)
                        else:
                            non_finite_count += 1
                ckpt_match = _CKPT_RE.search(line)
                if ckpt_match:
                    checkpoints.append(ckpt_match.group(1))
    except OSError as exc:
        return {"ok": False, "error": f"os_error:{exc}"}

    best_metric = (
        min(metrics, key=lambda item: item[1])
        if (metrics and metric_direction == "lower")
        else (max(metrics, key=lambda item: item[1]) if metrics else None)
    )
    ok = (
        oom_events == 0
        and traceback_count == 0
        and non_finite_count == 0
        and malformed_jsonl_lines == 0
        and (len(losses) > 0 or len(metrics) > 0 or jsonl_records > 0)
    )
    return {
        "ok": ok,
        "path": str(path),
        "sha256": sha256_file(path),
        "line_count": line_count,
        "jsonl_records": jsonl_records,
        "malformed_jsonl_lines": malformed_jsonl_lines,
        "max_step": max_step,
        "loss_count": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
        "metric_key": metric_key,
        "metric_direction": metric_direction,
        "best_metric": {"step": best_metric[0], "value": best_metric[1]} if best_metric else None,
        "non_finite_count": non_finite_count,
        "oom_events": oom_events,
        "traceback_count": traceback_count,
        "checkpoints": checkpoints[-10:],
    }


def compare_benchmarks(
    baseline_path: Path,
    candidate_path: Path,
    *,
    directions: dict[str, str],
    relative_tolerance: float = 0.01,
    min_replicates: int = 3,
) -> dict[str, Any]:
    """Compare numeric metrics between baseline and candidate JSON files safely.

    Single noisy measurements are NOT marked as statistically supported improvements.
    Provide optional `"<metric>_n"` (replicate count >= min_replicates) and
    `"<metric>_ci95"` (95% CI half-width) to support significance claims.
    """
    if not _is_strict_number(relative_tolerance) or not math.isfinite(relative_tolerance) or relative_tolerance < 0:
        return {"ok": False, "error": f"invalid_relative_tolerance:{relative_tolerance!r}"}
    if not _is_strict_int(min_replicates) or min_replicates < 2:
        return {"ok": False, "error": f"invalid_min_replicates:{min_replicates!r}"}
    if not directions:
        return {"ok": False, "error": "at_least_one_metric_direction_required"}

    ok_b, base, err_b = _load_json_safe(baseline_path)
    if not ok_b:
        return {"ok": False, "error": f"baseline:{err_b}"}
    ok_c, cand, err_c = _load_json_safe(candidate_path)
    if not ok_c:
        return {"ok": False, "error": f"candidate:{err_c}"}
    if not isinstance(base, dict) or not isinstance(cand, dict):
        return {"ok": False, "error": "benchmark_json_must_be_object"}

    results: dict[str, Any] = {}
    regressions: list[str] = []
    missing: list[str] = []
    invalid: list[str] = []

    for metric, direction in sorted(directions.items()):
        if direction not in {"higher", "lower"}:
            return {"ok": False, "error": f"invalid_direction:{metric}:{direction}"}
        bv = base.get(metric)
        cv = cand.get(metric)
        if not _is_strict_number(bv) or not _is_strict_number(cv):
            invalid.append(metric) if (metric in base or metric in cand) else missing.append(metric)
            results[metric] = {"status": "missing_or_non_numeric", "baseline": bv, "candidate": cv}
            continue
        if not math.isfinite(bv) or not math.isfinite(cv):
            regressions.append(metric)
            results[metric] = {"status": "non_finite", "baseline": bv, "candidate": cv}
            continue

        delta = float(cv) - float(bv)
        zero_baseline = abs(float(bv)) == 0.0
        if zero_baseline:
            rel_delta: float | None = None
            regressed = (delta < 0.0) if direction == "higher" else (delta > 0.0)
            improved = (delta > 0.0) if direction == "higher" else (delta < 0.0)
        else:
            scale = abs(float(bv))
            rel_delta = round(delta / scale, 8)
            if direction == "higher":
                regressed = delta < -float(relative_tolerance) * scale
                improved = delta > float(relative_tolerance) * scale
            else:
                regressed = delta > float(relative_tolerance) * scale
                improved = delta < -float(relative_tolerance) * scale

        bn = base.get(f"{metric}_n")
        cn = cand.get(f"{metric}_n")
        b_ci = base.get(f"{metric}_ci95")
        c_ci = cand.get(f"{metric}_ci95")
        has_replicates = (
            _is_strict_int(bn) and bn >= min_replicates
            and _is_strict_int(cn) and cn >= min_replicates
        )
        ci_separated = (
            has_replicates
            and _is_strict_number(b_ci) and math.isfinite(b_ci) and b_ci >= 0
            and _is_strict_number(c_ci) and math.isfinite(c_ci) and c_ci >= 0
            and abs(delta) > (float(b_ci) + float(c_ci))
        )
        if regressed:
            status = "regression"
            regressions.append(metric)
        elif improved:
            status = "improvement_supported" if ci_separated else "inconclusive_single_or_overlapping_measurement"
        else:
            status = "within_tolerance"

        results[metric] = {
            "direction": direction,
            "baseline": bv,
            "candidate": cv,
            "delta": round(delta, 8),
            "relative_delta": rel_delta,
            "zero_baseline": zero_baseline,
            "replicates_baseline": bn if _is_strict_int(bn) else None,
            "replicates_candidate": cn if _is_strict_int(cn) else None,
            "statistically_supported": bool(ci_separated and (improved or regressed)),
            "status": status,
        }

    return {
        "ok": not regressions and not missing and not invalid,
        "baseline_path": str(baseline_path),
        "baseline_sha256": sha256_file(baseline_path),
        "candidate_path": str(candidate_path),
        "candidate_sha256": sha256_file(candidate_path),
        "relative_tolerance": float(relative_tolerance),
        "min_replicates": min_replicates,
        "regressions": regressions,
        "missing_metrics": missing,
        "invalid_metrics": invalid,
        "metrics": results,
    }
