"""Cross-platform symlink capability probing for AMDE tests.

Policy:
- On non-Windows platforms (`os.name != "nt"`, i.e., Linux and macOS), symlink
  tests are MANDATORY and MUST NOT skip.
- On Windows (`os.name == "nt"`), symlink creation requires either elevated
  privileges or Developer Mode (`SeCreateSymbolicLinkPrivilege`). Only
  `OSError` with `winerror == 1314` or `errno in (EPERM, EACCES)` during a
  dedicated temporary-directory probe is classified as unsupported capability.
  All other probe errors propagate immediately.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import tempfile

import pytest

_UNSUPPORTED_ERRNOS = frozenset({errno.EPERM, errno.EACCES})


def _is_privilege_error(exc: OSError) -> bool:
    """Return True only when an OSError represents missing symlink privilege."""
    return getattr(exc, "winerror", None) == 1314 or exc.errno in _UNSUPPORTED_ERRNOS


def probe_symlink_capability() -> tuple[bool, str]:
    """Probe whether both file and directory symlinks can be created here."""
    with tempfile.TemporaryDirectory(prefix="amde_sym_probe_") as td:
        root = Path(td)
        target_file = root / "target.txt"
        target_file.write_text("probe", encoding="utf-8")
        target_dir = root / "target_dir"
        target_dir.mkdir()
        link_file = root / "link.txt"
        link_dir = root / "link_dir"
        try:
            os.symlink(target_file, link_file)
            os.symlink(target_dir, link_dir, target_is_directory=True)
        except OSError as exc:
            if _is_privilege_error(exc):
                winerr = getattr(exc, "winerror", None)
                code = f"WinError {winerr}" if winerr is not None else f"errno={exc.errno}"
                return False, f"{code}: {exc.strerror or exc}"
            raise
    return True, "ok"


def can_create_symlinks() -> bool:
    """Return True if symlink creation works in the current environment."""
    ok, _ = probe_symlink_capability()
    return ok


def _is_windows() -> bool:
    """Indirection so unit tests can simulate Windows on POSIX without breaking Path()."""
    return os.name == "nt"


def symlink_skip_reason(feature: str) -> str | None:
    """Return skip reason on Windows lacking privilege, else None.

    Always returns None on Linux/macOS (`os.name != "nt"`) so symlink security
    and rejection tests remain strictly mandatory on POSIX hosts.
    """
    if not _is_windows():
        return None
    ok, detail = probe_symlink_capability()
    if ok:
        return None
    return f"SKIPPED_UNSUPPORTED_CAPABILITY: {feature} requires Windows symlink privilege ({detail})"


def require_symlink(feature: str) -> None:
    """Skip only on Windows lacking symlink privilege; never skip on POSIX."""
    reason = symlink_skip_reason(feature)
    if reason is not None:
        pytest.skip(reason)
