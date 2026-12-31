"""Unit tests for cross-platform symlink capability policy (`tests._symlink_support`)."""

from __future__ import annotations

import errno
import os
import pytest

import tests._symlink_support as sym_mod
from tests._symlink_support import (
    probe_symlink_capability,
    require_symlink,
    symlink_skip_reason,
)


def _winerror_1314() -> OSError:
    exc = OSError(errno.EPERM, "A required privilege is not held by the client")
    exc.winerror = 1314  # type: ignore[attr-defined]
    return exc


def test_posix_never_skips_even_if_symlink_raises_eperm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sym_mod, "_is_windows", lambda: False)

    def _boom(*args, **kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "symlink", _boom)
    assert symlink_skip_reason("POSIX mandatory symlink test") is None
    # require_symlink must be a strict no-op on POSIX so real test fails loudly.
    require_symlink("POSIX mandatory symlink test")


def test_windows_skips_only_for_winerror_1314_or_eperm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sym_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(os, "symlink", lambda *a, **k: (_ for _ in ()).throw(_winerror_1314()))
    ok, detail = probe_symlink_capability()
    assert ok is False and "WinError 1314" in detail
    reason = symlink_skip_reason("WAL symlink guard")
    assert reason is not None and reason.startswith("SKIPPED_UNSUPPORTED_CAPABILITY:")
    with pytest.raises(pytest.skip.Exception, match="SKIPPED_UNSUPPORTED_CAPABILITY"):
        require_symlink("WAL symlink guard")

    monkeypatch.setattr(
        os, "symlink", lambda *a, **k: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
    )
    ok2, detail2 = probe_symlink_capability()
    assert ok2 is False and f"errno={errno.EACCES}" in detail2


def test_windows_succeeds_when_symlink_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sym_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(os, "symlink", lambda *a, **k: None)
    assert probe_symlink_capability() == (True, "ok")
    assert symlink_skip_reason("WAL symlink guard") is None
    require_symlink("WAL symlink guard")


def test_unexpected_oserror_propagates_never_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sym_mod, "_is_windows", lambda: True)

    def _io_err(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "symlink", _io_err)
    with pytest.raises(OSError, match="No space left on device"):
        probe_symlink_capability()
