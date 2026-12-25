"""Sandboxing, bounded subprocess execution, and anti-SSRF/DNS-rebinding boundaries (`PR-002`, `PR-016`, `PR-018`, `PR-023`, `PR-026`)."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import ipaddress
import os
import selectors
import signal
import socket
import ssl
import subprocess
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import ParseResult, urljoin, urlparse

from amde_v75.core import SecurityBoundaryError, ValidationError, redact_env

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_BENCHMARK_NET = ipaddress.ip_network("198.18.0.0/15")


@dataclass(frozen=True)
class SubprocessOutcome:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_s: float
    cleanup_errors: list[str]
    terminated_verified: bool
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    cancelled: bool = False


def _close_quietly(stream: Any) -> None:
    if stream is not None:
        try:
            stream.close()
        except OSError:
            pass


def _terminate_tree_posix(proc: subprocess.Popen[bytes], grace_s: float) -> tuple[bool, list[str]]:
    errs: list[str] = []
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError as exc:
        errs.append(f"sigterm:{exc}")
    deadline = time.monotonic() + grace_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            errs.append(f"sigkill:{exc}")
    try:
        proc.wait(timeout=max(1.0, grace_s))
    except subprocess.TimeoutExpired as exc:
        errs.append(f"wait_timeout:{exc}")
    return (proc.poll() is not None), errs


def _drain_posix_pipes(
    proc: subprocess.Popen[bytes],
    *,
    timeout_s: float,
    grace_s: float,
    max_output_bytes: int,
    cancel_event: threading.Event | None,
) -> tuple[bytes, bytes, bool, bool, bool, bool, bool, list[str]]:
    """Bounded non-blocking selector drain preventing pipe deadlock, OOM floods, and post-kill hangs."""
    out_buf = bytearray()
    err_buf = bytearray()
    out_trunc = False
    err_trunc = False
    timed_out = False
    cancelled = False
    cleanup_errors: list[str] = []
    terminated_verified = True

    sel = selectors.DefaultSelector()
    stream_meta: dict[int, str] = {}
    try:
        for stream, label in ((proc.stdout, "out"), (proc.stderr, "err")):
            if stream is not None:
                fd = stream.fileno()
                os.set_blocking(fd, False)
                sel.register(fd, selectors.EVENT_READ, data=label)
                stream_meta[fd] = label

        def _consume_ready(events: list[tuple[selectors.SelectorKey, int]]) -> None:
            nonlocal out_trunc, err_trunc
            for key, _ in events:
                fd = key.fd
                label = key.data
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    sel.unregister(fd)
                    stream_meta.pop(fd, None)
                    continue
                if label == "out":
                    rem = max(0, max_output_bytes - len(out_buf))
                    if rem:
                        out_buf.extend(chunk[:rem])
                    if len(chunk) > rem:
                        out_trunc = True
                else:
                    rem = max(0, max_output_bytes - len(err_buf))
                    if rem:
                        err_buf.extend(chunk[:rem])
                    if len(chunk) > rem:
                        err_trunc = True

        deadline = time.monotonic() + timeout_s
        while sel.get_map() or proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                timed_out = True
                break
            if sel.get_map():
                events = sel.select(timeout=min(0.05, remaining))
                _consume_ready(events)
            else:
                time.sleep(min(0.02, remaining))

        if timed_out or cancelled:
            terminated_verified, term_errs = _terminate_tree_posix(proc, grace_s)
            cleanup_errors.extend(term_errs)
            # Bounded post-kill drain: never call blocking .read() in case an escaped child holds an FD.
            post_deadline = time.monotonic() + min(1.0, max(0.2, grace_s))
            while sel.get_map():
                rem = post_deadline - time.monotonic()
                if rem <= 0.0:
                    cleanup_errors.append("drain_timeout:pipe_held_open_after_kill")
                    terminated_verified = False
                    break
                events = sel.select(timeout=min(0.05, rem))
                if not events:
                    continue
                _consume_ready(events)
        else:
            try:
                proc.wait(timeout=max(0.5, min(2.0, grace_s)))
            except subprocess.TimeoutExpired as exc:
                cleanup_errors.append(f"wait_timeout:{exc}")
                terminated_verified = False
    finally:
        for key in list(sel.get_map().values()):
            try:
                sel.unregister(key.fd)
            except (KeyError, ValueError):
                pass
        sel.close()
        _close_quietly(proc.stdout)
        _close_quietly(proc.stderr)

    return (
        bytes(out_buf),
        bytes(err_buf),
        timed_out,
        cancelled,
        out_trunc,
        err_trunc,
        terminated_verified,
        cleanup_errors,
    )


def _terminate_tree_windows(pid: int, timeout_s: float) -> tuple[bool, list[str]]:
    errs: list[str] = []
    bounded = min(10.0, max(2.0, float(timeout_s)))
    try:
        res = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            capture_output=True,
            text=True,
            timeout=bounded,
            shell=False,
        )
        if res.returncode not in (0, 128):
            errs.append(f"taskkill_rc:{res.returncode}")
    except (subprocess.TimeoutExpired, OSError) as exc:
        errs.append(f"taskkill_err:{type(exc).__name__}:{exc}")
    return (not errs), errs


class BoundedSubprocessRunner:
    """Execute external commands with mandatory finite timeout, sanitized env, shell=False, and verified cleanup.

    Note: This provides Tier-1 subprocess containment — NOT a hostile kernel sandbox.
    """

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        extra_env: Mapping[str, str] | None = None,
        max_output_bytes: int = 256 * 1024,
        grace_s: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> SubprocessOutcome:
        if not argv or not all(isinstance(a, str) and a for a in argv):
            raise ValidationError("argv must be a non-empty sequence of non-empty strings")
        if timeout_s <= 0.0 or timeout_s > 600.0:
            raise ValidationError("timeout_s must be in (0, 600]")
        if max_output_bytes < 0:
            raise ValidationError("max_output_bytes must be >= 0")
        clean_env = redact_env(os.environ)
        if extra_env:
            clean_env.update(extra_env)

        t0 = time.monotonic()
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": cwd,
            "env": clean_env,
            "shell": False,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(list(argv), **popen_kwargs)

        if os.name == "posix":
            out_b, err_b, timed_out, cancelled, out_trunc, err_trunc, verified, cleanup_errors = _drain_posix_pipes(
                proc,
                timeout_s=timeout_s,
                grace_s=grace_s,
                max_output_bytes=max_output_bytes,
                cancel_event=cancel_event,
            )
            return SubprocessOutcome(
                returncode=proc.returncode,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
                timed_out=timed_out,
                elapsed_s=round(time.monotonic() - t0, 4),
                cleanup_errors=cleanup_errors,
                terminated_verified=verified,
                stdout_truncated=out_trunc,
                stderr_truncated=err_trunc,
                cancelled=cancelled,
            )

        # Windows path: selectors cannot monitor pipes; use bounded communicate + taskkill /T /F.
        cleanup_errors = []
        timed_out = False
        verified = True
        out_b = b""
        err_b = b""
        try:
            out_b, err_b = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            verified, cleanup_errors = _terminate_tree_windows(proc.pid, grace_s)
            try:
                out_b, err_b = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                out_b, err_b = b"", b""
                cleanup_errors.append("communicate_timeout_after_taskkill")
                verified = False
        finally:
            _close_quietly(proc.stdout)
            _close_quietly(proc.stderr)
        out_trunc = len(out_b) > max_output_bytes
        err_trunc = len(err_b) > max_output_bytes
        return SubprocessOutcome(
            returncode=proc.returncode,
            stdout=out_b[:max_output_bytes].decode("utf-8", errors="replace"),
            stderr=err_b[:max_output_bytes].decode("utf-8", errors="replace"),
            timed_out=timed_out,
            elapsed_s=round(time.monotonic() - t0, 4),
            cleanup_errors=cleanup_errors,
            terminated_verified=verified,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
            cancelled=False,
        )


def _is_public_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    if isinstance(ip, ipaddress.IPv4Address) and (ip in _CGNAT_NET or ip in _BENCHMARK_NET):
        return False
    return True


def resolve_and_validate_public_ips(
    url: str,
    *,
    allowed_hosts: frozenset[str] | None = None,
) -> tuple[ParseResult, list[str]]:
    """Validate HTTPS URL and resolve public-only IPs (fails closed if any returned IP is non-public)."""
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise SecurityBoundaryError(f"Non-HTTPS scheme rejected: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise SecurityBoundaryError("Embedded URL credentials rejected")
    host = parsed.hostname
    if not host:
        raise SecurityBoundaryError("URL missing hostname")
    if allowed_hosts is not None and host.lower() not in allowed_hosts:
        raise SecurityBoundaryError(f"Host not in allowlist: {host!r}")
    port = parsed.port or 443
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SecurityBoundaryError(f"DNS lookup failed for {host!r}: {exc}") from exc
    if not infos:
        raise SecurityBoundaryError(f"DNS returned no addresses for {host!r}")
    ips: list[str] = []
    for info in infos:
        addr = str(info[4][0])
        if not _is_public_ip(addr):
            raise SecurityBoundaryError(f"Blocked non-public IP {addr} for host {host!r}")
        if addr not in ips:
            ips.append(addr)
    return parsed, ips


def validate_external_url(url: str, *, allowed_hosts: frozenset[str] | None = None) -> str:
    """Advisory HTTPS + public-IP pre-check (`PR-018`).

    WARNING: Calling this alone before a separate HTTP client (`urllib`/`requests`) is vulnerable to
    TOCTOU DNS rebinding and ambient proxy bypass. Use `safe_https_fetch()` for enforced transport.
    """
    resolve_and_validate_public_ips(url, allowed_hosts=allowed_hosts)
    return url


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connects directly to a pre-validated IP (zero re-resolution, zero proxy env usage) with full SNI/TLS check."""

    def __init__(self, orig_host: str, pinned_ip: str, port: int, timeout: float) -> None:
        ctx = ssl.create_default_context()
        super().__init__(host=orig_host, port=port, timeout=timeout, context=ctx)
        self._orig_host = orig_host
        self._pinned_ip = pinned_ip
        self._ssl_ctx = ctx

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), timeout=self.timeout)
        try:
            self.sock = self._ssl_ctx.wrap_socket(raw_sock, server_hostname=self._orig_host)
        except Exception:
            _close_quietly(raw_sock)
            raise


def safe_https_fetch(
    url: str,
    *,
    allowed_hosts: frozenset[str] | None = None,
    timeout_s: float = 15.0,
    max_bytes: int = 1024 * 1024,
    max_redirects: int = 3,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Anti-SSRF & anti-DNS-rebinding HTTPS GET transport.

    Enforces per-hop: HTTPS-only, optional host allowlist, zero ambient HTTP/HTTPS proxy usage,
    IPv4/IPv6/IPv4-mapped/CGNAT public-IP enforcement, direct IP pinning (eliminating DNS rebinding
    TOCTOU between validation and TCP connect), TLS SNI+hostname verification, and bounded body read.
    """
    if timeout_s <= 0.0 or timeout_s > 120.0:
        raise ValidationError("timeout_s must be in (0, 120]")
    if max_bytes < 0:
        raise ValidationError("max_bytes must be >= 0")

    current_url = url
    for hop in range(max_redirects + 1):
        parsed, ips = resolve_and_validate_public_ips(current_url, allowed_hosts=allowed_hosts)
        orig_host = parsed.hostname or ""
        port = parsed.port or 443
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = {"Host": orig_host if port == 443 else f"{orig_host}:{port}", "Connection": "close"}
        if headers:
            req_headers.update(headers)

        conn = _PinnedHTTPSConnection(orig_host, ips[0], port, timeout=timeout_s)
        try:
            conn.request("GET", path, headers=req_headers)
            resp = conn.getresponse()
            status = resp.status
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            if status in (301, 302, 303, 307, 308):
                if hop >= max_redirects:
                    raise SecurityBoundaryError(f"Exceeded max_redirects={max_redirects}")
                loc = resp_headers.get("location")
                if not loc:
                    raise SecurityBoundaryError(f"Redirect status {status} missing Location header")
                current_url = urljoin(current_url, loc)
                continue
            data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise SecurityBoundaryError(f"Response exceeded max_bytes={max_bytes}")
            return status, resp_headers, data
        finally:
            conn.close()
    raise SecurityBoundaryError("Redirect loop terminated unexpectedly")
