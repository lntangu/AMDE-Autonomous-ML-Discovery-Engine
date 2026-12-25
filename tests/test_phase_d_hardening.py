"""Phase D hardening integration & security regression tests (D2.B POSIX lifecycle, D2.C anti-DNS-rebinding, D2.D weakref cache)."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import socket
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from amde_v75 import NUMERIC_CONTRACT_VERSION
from amde_v75.compute import is_native_core_compatible, reset_native_core_cache
from amde_v75.core import SecurityBoundaryError
from amde_v75.sandbox import (
    BoundedSubprocessRunner,
    _is_public_ip,
    resolve_and_validate_public_ips,
    safe_https_fetch,
    validate_external_url,
)


def _fd_count() -> int:
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        return len(list(fd_dir.iterdir()))
    return -1


@pytest.mark.skipif(os.name != "posix", reason="POSIX pipe/signal lifecycle integration test")
def test_posix_large_output_truncation_no_deadlock_and_fd_hygiene() -> None:
    runner = BoundedSubprocessRunner()
    before_fds = _fd_count()
    # Emit 512 KiB stdout and 128 KiB stderr (far exceeding 64 KiB Linux pipe buffers)
    script = (
        "import sys; "
        "sys.stdout.write('A' * (512 * 1024)); sys.stdout.flush(); "
        "sys.stderr.write('B' * (128 * 1024)); sys.stderr.flush()"
    )
    for _ in range(3):
        out = runner.run([sys.executable, "-c", script], timeout_s=5.0, max_output_bytes=4096)
        assert out.returncode == 0
        assert not out.timed_out
        assert out.terminated_verified
        assert out.cleanup_errors == []
        assert len(out.stdout) == 4096 and out.stdout_truncated is True
        assert len(out.stderr) == 4096 and out.stderr_truncated is True
    after_fds = _fd_count()
    if before_fds >= 0:
        assert after_fds <= before_fds + 2, f"FD leak detected: before={before_fds}, after={after_fds}"


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM-ignoring child escalation test")
def test_posix_sigterm_ignoring_child_killed_by_sigkill_and_grandchild_reaped() -> None:
    runner = BoundedSubprocessRunner()
    script = (
        "import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print('ready', flush=True); time.sleep(60)"
    )
    out = runner.run([sys.executable, "-c", script], timeout_s=0.6, grace_s=0.3)
    assert out.timed_out is True
    assert out.terminated_verified is True
    assert out.elapsed_s < 4.0
    assert "ready" in out.stdout


@pytest.mark.skipif(os.name != "posix", reason="POSIX cancellation event test")
def test_posix_cancel_event_terminates_promptly() -> None:
    runner = BoundedSubprocessRunner()
    ev = threading.Event()
    timer = threading.Timer(0.25, ev.set)
    timer.start()
    try:
        out = runner.run(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_s=10.0,
            grace_s=0.5,
            cancel_event=ev,
        )
    finally:
        timer.cancel()
    assert out.cancelled is True
    assert out.timed_out is False
    assert out.terminated_verified is True
    assert out.elapsed_s < 3.0


@pytest.mark.parametrize(
    "addr,expected",
    [
        ("127.0.0.1", False),
        ("::1", False),
        ("::ffff:127.0.0.1", False),
        ("::ffff:169.254.169.254", False),
        ("10.0.0.1", False),
        ("172.16.5.4", False),
        ("192.168.1.1", False),
        ("100.64.0.1", False),
        ("198.18.0.1", False),
        ("0.0.0.0", False),
        ("169.254.169.254", False),
        ("93.184.216.34", True),
        ("2606:2800:220:1:248:1893:25c8:1946", True),
    ],
)
def test_public_ip_classification_ipv4_ipv6_mapped_cgnat(addr: str, expected: bool) -> None:
    assert _is_public_ip(addr) is expected


def test_resolve_rejects_mixed_dns_credentials_and_http() -> None:
    with pytest.raises(SecurityBoundaryError):
        validate_external_url("http://example.com")
    with pytest.raises(SecurityBoundaryError):
        validate_external_url("https://user:pass@example.com")
    # Mixed public + private DNS answer MUST fail closed
    mixed = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
    ]
    with patch("amde_v75.sandbox.socket.getaddrinfo", return_value=mixed):
        with pytest.raises(SecurityBoundaryError, match="non-public IP"):
            resolve_and_validate_public_ips("https://example.com/data")


def test_safe_https_fetch_pins_ip_blocks_rebinding_and_redirect_ssrf() -> None:
    calls: list[str] = []

    def fake_getaddrinfo(host: str, port: int, type: int = 0) -> list[tuple]:  # noqa: A002
        calls.append(host)
        if len(calls) == 1:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        # Second DNS answer simulates DNS rebinding attack!
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    fake_resp = MagicMock()
    fake_resp.status = 200
    fake_resp.getheaders.return_value = [("Content-Type", "application/json")]
    fake_resp.read.return_value = b'{"ok":true}'

    pinned_ips: list[str] = []

    class FakeConn:
        def __init__(self, orig_host: str, pinned_ip: str, port: int, timeout: float) -> None:
            pinned_ips.append(pinned_ip)

        def request(self, method: str, path: str, headers: dict[str, str]) -> None:
            assert method == "GET"

        def getresponse(self) -> MagicMock:
            return fake_resp

        def close(self) -> None:
            pass

    with (
        patch.dict(os.environ, {"HTTPS_PROXY": "http://127.0.0.1:9999"}, clear=False),
        patch("amde_v75.sandbox.socket.getaddrinfo", side_effect=fake_getaddrinfo),
        patch("amde_v75.sandbox._PinnedHTTPSConnection", FakeConn),
    ):
        status, hdrs, body = safe_https_fetch("https://example.com/ok", max_bytes=1024)
    assert status == 200 and body == b'{"ok":true}' and hdrs["content-type"] == "application/json"
    # Exactly one DNS lookup performed and exact validated IP pinned (no TOCTOU second lookup)
    assert calls == ["example.com"]
    assert pinned_ips == ["93.184.216.34"]

    # Oversized response blocked
    fake_resp.read.return_value = b"X" * 20
    calls.clear()
    with (
        patch("amde_v75.sandbox.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]),
        patch("amde_v75.sandbox._PinnedHTTPSConnection", FakeConn),
    ):
        with pytest.raises(SecurityBoundaryError, match="max_bytes"):
            safe_https_fetch("https://example.com/big", max_bytes=10)

    # Redirect to loopback IP / HTTP rejected
    redir_resp = MagicMock()
    redir_resp.status = 302
    redir_resp.getheaders.return_value = [("Location", "http://127.0.0.1/admin")]

    class FakeRedirConn(FakeConn):
        def getresponse(self) -> MagicMock:
            return redir_resp

    with (
        patch("amde_v75.sandbox.socket.getaddrinfo", return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]),
        patch("amde_v75.sandbox._PinnedHTTPSConnection", FakeRedirConn),
    ):
        with pytest.raises(SecurityBoundaryError, match="Non-HTTPS"):
            safe_https_fetch("https://example.com/redir")


def test_native_core_cache_uses_weakref_and_supports_reset() -> None:
    reset_native_core_cache()

    class _FakeMod:
        def __init__(self, ver: str | None) -> None:
            self._ver = ver

        def egraph_contract_version(self) -> str:
            if self._ver is None:
                raise RuntimeError("broken")
            return self._ver

    good = _FakeMod(NUMERIC_CONTRACT_VERSION)
    assert is_native_core_compatible(good) is True
    # Mutating object contract? Caller replaces module; GC of old object must not poison new object even at reused id.
    del good
    gc.collect()
    bad = _FakeMod("stale-v0")
    with pytest.warns(RuntimeWarning, match="failed contract check"):
        assert is_native_core_compatible(bad) is False
    reset_native_core_cache()
