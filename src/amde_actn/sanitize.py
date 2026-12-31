"""Privacy sanitization, safe path checks, and explicit sharing preview for ACTN."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import sys
from typing import Any

from amde_actn.constants import MAX_REPORT_BYTES, MAX_STRING_FIELD_CHARS, MAX_TRACEBACK_CHARS

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("win_user_path", re.compile(r"(?i)[A-Za-z]:\\Users\\[^\\/:*?\"<>|\r\n]+"), r"<HOME>"),
    ("posix_home_path", re.compile(r"/home/[A-Za-z0-9._-]+"), "<HOME>"),
    ("macos_user_path", re.compile(r"/Users/[^/:\"*?<>|\r\n]+"), "<HOME>"),
    ("wsl_win_user_path", re.compile(r"(?i)/mnt/[a-z]/Users/[^/:\"*?<>|\r\n]+"), "<HOME>"),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "<REDACTED_TOKEN>"),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "<REDACTED_TOKEN>"),
    ("pypi_token", re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}\b"), "<REDACTED_TOKEN>"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<REDACTED_KEY>"),
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "<REDACTED_KEY>"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "<REDACTED_KEY>"),
    ("bearer_header", re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-+/=]{12,}"), "Bearer <REDACTED_TOKEN>"),
    (
        "kv_secret",
        re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\s*([:=])\s*['\"]?[^\s'\",;}{]{4,}['\"]?"),
        r"\1\2<REDACTED>",
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<REDACTED_EMAIL>"),
    ("mac_address", re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"), "<REDACTED_MAC>"),
    ("ipv4_address", re.compile(r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b"), "<REDACTED_IP>"),
)

_FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset({
    "username",
    "user",
    "hostname",
    "computername",
    "home",
    "home_dir",
    "userprofile",
    "mac_address",
    "serial_number",
    "device_serial",
    "usb_serial",
    "env",
    "environ",
    "environment_variables",
    "api_key",
    "token",
    "secret",
    "password",
    "credentials",
    "browser_history",
})


def _ram_bucket_gb() -> str:
    """Return coarse RAM bucket without hardware serials or fingerprinting."""
    total_bytes: int | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        total_bytes = int(psutil.virtual_memory().total)
    except Exception:
        total_bytes = None
    if total_bytes is None or total_bytes <= 0:
        return "unknown"
    gb = total_bytes / (1024.0 ** 3)
    for limit, label in (
        (4.5, "<=4GB"),
        (8.5, "4-8GB"),
        (16.5, "8-16GB"),
        (32.5, "16-32GB"),
        (64.5, "32-64GB"),
        (128.5, "64-128GB"),
    ):
        if gb <= limit:
            return label
    return ">128GB"


def collect_minimal_environment() -> dict[str, Any]:
    """Collect privacy-minimal reproducibility metadata (no usernames, paths, hostnames, MACs, or env dumps)."""
    installed: dict[str, str] = {}
    import importlib.metadata as md

    for pkg in ("amde-automl", "numpy", "scipy", "scikit-learn", "psutil", "lightgbm", "xgboost", "catboost", "torch"):
        try:
            installed[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            continue
    return {
        "os_family": platform.system() or "unknown",
        "os_release": platform.release() or "unknown",
        "python_version": platform.python_version(),
        "architecture": platform.machine() or "unknown",
        "cpu_count_logical": max(1, int(os.cpu_count() or 1)),
        "ram_gb_bucket": _ram_bucket_gb(),
        "installed_packages": installed,
    }


def sanitize_text(text: str, *, max_chars: int = MAX_STRING_FIELD_CHARS) -> tuple[str, list[dict[str, Any]]]:
    """Redact home paths, usernames, hostnames, credentials, tokens, emails, MACs, and IPs."""
    out = str(text)
    redactions: list[dict[str, Any]] = []

    # Dynamic exact replacements for current runtime identifiers (never logged raw)
    dynamic_items: list[tuple[str, str]] = []
    home = str(Path.home())
    if len(home) >= 4:
        dynamic_items.append(("runtime_home_dir", home))
        dynamic_items.append(("runtime_home_dir_posix", home.replace("\\", "/")))
    for env_key, rule in (("USERNAME", "runtime_username"), ("USER", "runtime_username"), ("COMPUTERNAME", "runtime_hostname")):
        val = os.environ.get(env_key, "")
        if len(val) >= 4:
            dynamic_items.append((rule, val))
    try:
        hn = platform.node()
        if len(hn) >= 4:
            dynamic_items.append(("runtime_hostname", hn))
    except Exception:
        pass

    for rule, literal in dynamic_items:
        count = out.count(literal)
        if count > 0:
            replacement = "<HOST>" if "host" in rule else ("<USER>" if "user" in rule else "<HOME>")
            out = out.replace(literal, replacement)
            redactions.append({"rule": rule, "count": count})

    for rule, pattern, repl in _SENSITIVE_PATTERNS:
        out, count = pattern.subn(repl, out)
        if count > 0:
            redactions.append({"rule": rule, "count": count})

    if len(out) > max_chars:
        out = out[:max_chars] + "...<TRUNCATED>"
        redactions.append({"rule": "max_length_truncated", "count": 1})

    return out, redactions


def _sanitize_obj(obj: Any, path: str, audit: list[dict[str, Any]]) -> Any:
    if isinstance(obj, str):
        limit = MAX_TRACEBACK_CHARS if "traceback" in path.lower() else MAX_STRING_FIELD_CHARS
        cleaned, hits = sanitize_text(obj, max_chars=limit)
        for h in hits:
            audit.append({"field": path, "rule": h["rule"], "count": h["count"]})
        return cleaned
    if isinstance(obj, list):
        return [_sanitize_obj(item, f"{path}[{i}]", audit) for i, item in enumerate(obj)]
    if isinstance(obj, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            if key.lower() in _FORBIDDEN_ENV_KEYS:
                audit.append({"field": f"{path}.{key}" if path else key, "rule": "forbidden_key_removed", "count": 1})
                continue
            child_path = f"{path}.{key}" if path else key
            cleaned_dict[key] = _sanitize_obj(v, child_path, audit)
        return cleaned_dict
    return obj


def sanitize_report(report: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return a deep-copied sanitized report plus redaction summary (zero raw secrets)."""
    audit: list[dict[str, Any]] = []
    cleaned = _sanitize_obj(copy.deepcopy(report), "", audit)
    if not isinstance(cleaned, dict):
        raise ValueError("Report root must be a JSON object")
    cleaned.setdefault("privacy", {})
    if isinstance(cleaned["privacy"], dict):
        cleaned["privacy"]["sanitized"] = True
        cleaned["privacy"]["redactions_applied"] = audit
    repro = cleaned.setdefault("reproducibility_metadata", {})
    if isinstance(repro, dict):
        repro["automatic_upload"] = False
        repro["report_digest_sha256"] = compute_report_digest(cleaned)
    return cleaned, audit


def compute_report_digest(report: dict[str, Any]) -> str:
    """Compute canonical SHA-256 digest excluding volatile self-digest and privacy audit metadata."""
    clone = copy.deepcopy(report)
    repro = clone.get("reproducibility_metadata")
    if isinstance(repro, dict):
        repro.pop("report_digest_sha256", None)
    clone.pop("privacy", None)
    payload = json.dumps(clone, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_sharing_preview(report: dict[str, Any]) -> dict[str, Any]:
    """Produce an explicit user-review preview before any optional external sharing."""
    sanitized, audit = sanitize_report(report)
    encoded = json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_REPORT_BYTES:
        raise ValueError(f"Sanitized report exceeds maximum size cap ({len(encoded)} > {MAX_REPORT_BYTES} bytes)")
    return {
        "automatic_upload": False,
        "requires_explicit_consent": True,
        "consent_scopes_required": [
            "diagnostics_sharing_approved (if failure_details included)",
            "benchmark_sharing_approved (if task_results included)",
        ],
        "payload_bytes": len(encoded),
        "payload_sha256": hashlib.sha256(encoded).hexdigest(),
        "redactions_detected": audit,
        "sanitized_payload": sanitized,
    }


def _is_macos_system_root_alias(prefix: Path) -> bool:
    """Allow only Apple's immutable root symlinks (`/var`, `/tmp`, `/etc` -> `private/*`) on macOS."""
    if sys.platform != "darwin":
        return False
    p_str = str(prefix)
    if p_str not in ("/var", "/tmp", "/etc"):
        return False
    try:
        target = os.readlink(p_str)
    except OSError:
        return False
    expected = f"private/{p_str.lstrip('/')}"
    return target in (expected, f"/{expected}")


def _to_lexical_absolute(path_str: str | Path) -> Path:
    """Anchor relative paths against cwd WITHOUT resolving symlinks or collapsing `..`."""
    raw = str(path_str)
    if "\x00" in raw:
        raise ValueError("Null byte forbidden in path")
    candidate = Path(raw)
    if ".." in candidate.parts:
        raise ValueError(f"Path traversal forbidden: {raw}")
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return candidate


def _assert_no_symlink_in_ancestors(lexical_abs: Path, raw_display: str) -> None:
    """Walk every existing component prefix from anchor to leaf BEFORE any resolution."""
    parts = lexical_abs.parts
    if not parts:
        raise ValueError(f"Empty path forbidden: {raw_display}")
    current = Path(parts[0])
    # Check remaining segments one by one so symlinked parents/ancestors/leaf are all caught.
    for idx, part in enumerate(parts[1:], start=1):
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            # Non-existent tail is allowed for output paths; every existing ancestor above was checked.
            return
        except NotADirectoryError as exc:
            raise ValueError(f"Path component is not a directory: {current}") from exc
        if stat.S_ISLNK(st.st_mode):
            if _is_macos_system_root_alias(current):
                continue
            role = "leaf" if idx == len(parts) - 1 else "ancestor"
            raise ValueError(f"Symlink {role} path forbidden: {current} (from {raw_display})")


def _posix_supports_dir_fd() -> bool:
    return (
        os.name == "posix"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and os.open in os.supports_dir_fd
        and os.replace in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
    )


def _open_parent_dir_fd_nofollow(lexical_abs: Path, *, create_missing: bool) -> tuple[int, str]:
    """Open the parent directory component-by-component with O_DIRECTORY|O_NOFOLLOW on POSIX."""
    parts = lexical_abs.parts
    if len(parts) < 2:
        raise ValueError(f"Path has no parent directory: {lexical_abs}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    cur_fd = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY)
    try:
        prefix = Path(parts[0])
        for seg in parts[1:-1]:
            prefix = prefix / seg
            if seg in ("", "."):
                continue
            open_flags = os.O_RDONLY | os.O_DIRECTORY
            if not _is_macos_system_root_alias(prefix):
                open_flags |= os.O_NOFOLLOW
            try:
                next_fd = os.open(seg, open_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create_missing:
                    raise
                os.mkdir(seg, mode=0o700, dir_fd=cur_fd)
                next_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                raise ValueError(f"Symlink or unsafe ancestor directory rejected: {prefix} ({exc})") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd, parts[-1]
    except Exception:
        os.close(cur_fd)
        raise


def resolve_safe_path(path_str: str | Path, *, base_dir: Path | None = None, must_exist: bool = False) -> Path:
    """Reject traversal segments and symlinks at ANY existing ancestor, parent, or leaf BEFORE resolving."""
    raw = str(path_str)
    lexical_abs = _to_lexical_absolute(raw)
    _assert_no_symlink_in_ancestors(lexical_abs, raw)
    resolved = lexical_abs.resolve(strict=False)
    if base_dir is not None:
        base_lex = _to_lexical_absolute(base_dir)
        _assert_no_symlink_in_ancestors(base_lex, str(base_dir))
        base_resolved = base_lex.resolve(strict=False)
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise ValueError(f"Path escapes allowed base directory: {raw}") from exc
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found: {resolved}")
    return lexical_abs


def read_bytes_safe(path_str: str | Path, *, max_bytes: int = MAX_REPORT_BYTES) -> bytes:
    """Read a regular file safely, rejecting symlink ancestors/leaf and enforcing max_bytes.

    On POSIX, opens parent directories via dir_fd + O_DIRECTORY|O_NOFOLLOW and the leaf via O_NOFOLLOW
    to reduce TOCTOU exposure. On Windows, relies on pre-resolution lstat ancestor validation.
    """
    lexical_abs = resolve_safe_path(path_str, must_exist=True)
    if _posix_supports_dir_fd():
        parent_fd, leaf = _open_parent_dir_fd_nofollow(lexical_abs, create_missing=False)
        fd = -1
        try:
            try:
                fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
            except OSError as exc:
                raise ValueError(f"Symlink or unsafe input file rejected: {lexical_abs} ({exc})") from exc
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Report path is not a regular file: {lexical_abs}")
            if st.st_size > max_bytes:
                raise ValueError(f"Report exceeds max size ({st.st_size} > {max_bytes} bytes)")
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"Report exceeds max size ({len(data)} > {max_bytes} bytes)")
            return data
        finally:
            if fd >= 0:
                os.close(fd)
            os.close(parent_fd)

    st = os.lstat(lexical_abs)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Symlink input file forbidden: {lexical_abs}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Report path is not a regular file: {lexical_abs}")
    if st.st_size > max_bytes:
        raise ValueError(f"Report exceeds max size ({st.st_size} > {max_bytes} bytes)")
    with open(lexical_abs, "rb") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Report exceeds max size ({len(data)} > {max_bytes} bytes)")
    return data


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> int:
    """Write strict RFC 8259 JSON atomically with symlink-ancestor checks and O_CREAT|O_EXCL|O_NOFOLLOW.

    On POSIX, walks/opens the parent chain with dir_fd + O_DIRECTORY|O_NOFOLLOW and performs
    temp creation, fsync, and os.replace relative to that parent handle to reduce TOCTOU exposure.
    On Windows, performs pre-resolution ancestor lstat checks plus O_CREAT|O_EXCL and os.replace.
    """
    data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError(f"Report exceeds maximum size cap ({len(data)} > {MAX_REPORT_BYTES} bytes)")
    lexical_abs = resolve_safe_path(path)
    tmp_name = f".{lexical_abs.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"

    if _posix_supports_dir_fd():
        parent_fd, leaf = _open_parent_dir_fd_nofollow(lexical_abs, create_missing=True)
        fd = -1
        tmp_created = False
        try:
            # Reject an existing symlink destination explicitly before creating temp file.
            try:
                dst_st = os.lstat(leaf, dir_fd=parent_fd)
                if stat.S_ISLNK(dst_st.st_mode):
                    raise ValueError(f"Symlink destination forbidden: {lexical_abs}")
            except FileNotFoundError:
                pass
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            fd = os.open(tmp_name, flags, 0o600, dir_fd=parent_fd)
            tmp_created = True
            with os.fdopen(fd, "wb") as fh:
                fd = -1
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            tmp_created = False
        finally:
            if fd >= 0:
                os.close(fd)
            if tmp_created:
                try:
                    os.unlink(tmp_name, dir_fd=parent_fd)
                except OSError:
                    pass
            os.close(parent_fd)
        return len(data)

    lexical_abs.parent.mkdir(parents=True, exist_ok=True)
    # Re-check immediately prior to temp creation (best effort on Windows without dir_fd handles).
    _assert_no_symlink_in_ancestors(lexical_abs, str(path))
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    tmp_path = lexical_abs.with_name(tmp_name)
    fd = -1
    try:
        fd = os.open(str(tmp_path), flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, lexical_abs)
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path.exists() and not tmp_path.is_symlink():
            tmp_path.unlink(missing_ok=True)
    return len(data)
