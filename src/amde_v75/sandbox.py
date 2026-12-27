"""Sandboxing, bounded subprocess execution, and anti-SSRF/DNS-rebinding boundaries (`PR-002`, `PR-016`, `PR-018`, `PR-023`, `PR-026`)."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import ipaddress
import math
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
    # start_new_session=True guarantees pgid == proc.pid even after leader exits while grandchildren live.
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError as exc:
        errs.append(f"sigterm:{exc}")
    deadline = time.monotonic() + grace_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        # Always attempt SIGKILL on the process group in case an escaped grandchild survived leader exit.
        os.killpg(pgid, signal.SIGKILL)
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


def _drain_windows_pipes(
    proc: subprocess.Popen[bytes],
    *,
    timeout_s: float,
    grace_s: float,
    max_output_bytes: int,
    cancel_event: threading.Event | None,
) -> tuple[bytes, bytes, bool, bool, bool, bool, bool, list[str]]:
    out_buf = bytearray()
    err_buf = bytearray()
    trunc = [False, False]

    def _reader(stream: Any, buf: bytearray, idx: int) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                rem = max(0, max_output_bytes - len(buf))
                if rem:
                    buf.extend(chunk[:rem])
                if len(chunk) > rem:
                    trunc[idx] = True
        except OSError:
            pass

    t_out = threading.Thread(target=_reader, args=(proc.stdout, out_buf, 0), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, err_buf, 1), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    cleanup_errors: list[str] = []
    verified = True
    deadline = time.monotonic() + timeout_s
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            timed_out = True
            break
        time.sleep(min(0.05, remaining))

    if timed_out or cancelled:
        verified, term_errs = _terminate_tree_windows(proc.pid, grace_s)
        cleanup_errors.extend(term_errs)
        try:
            proc.wait(timeout=max(1.0, min(5.0, grace_s)))
        except subprocess.TimeoutExpired as exc:
            cleanup_errors.append(f"wait_timeout:{exc}")
            verified = False

    join_to = min(1.0, max(0.2, grace_s))
    t_out.join(timeout=join_to)
    t_err.join(timeout=join_to)
    if t_out.is_alive() or t_err.is_alive():
        cleanup_errors.append("drain_timeout:pipe_held_open_after_exit")
        verified = False
    if not t_out.is_alive():
        try:
            _close_quietly(proc.stdout)
        except (OSError, ValueError, RuntimeError):
            pass
    if not t_err.is_alive():
        try:
            _close_quietly(proc.stderr)
        except (OSError, ValueError, RuntimeError):
            pass
    return bytes(out_buf), bytes(err_buf), timed_out, cancelled, trunc[0], trunc[1], verified, cleanup_errors


class BoundedSubprocessRunner:
    """Execute external commands with mandatory finite timeout, sanitized env, shell=False, and verified cleanup.

    Note: This provides Tier-1 subprocess containment — NOT a hostile kernel sandbox.
    """

    def _run_raw(
        self,
        argv: Sequence[str],
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        extra_env: Mapping[str, str] | None = None,
        max_output_bytes: int = 256 * 1024,
        grace_s: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> tuple[int | None, bytes, bytes, bool, float, list[str], bool, bool, bool, bool]:
        if not argv or not all(isinstance(a, str) and a for a in argv):
            raise ValidationError("argv must be a non-empty sequence of non-empty strings")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0.0 or timeout_s > 600.0:
            raise ValidationError("timeout_s must be finite in (0, 600]")
        if isinstance(grace_s, bool) or not isinstance(grace_s, (int, float)) or not math.isfinite(grace_s) or grace_s < 0.0 or grace_s > 60.0:
            raise ValidationError("grace_s must be finite in [0, 60]")
        if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes < 0:
            raise ValidationError("max_output_bytes must be an integer >= 0")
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
                timeout_s=float(timeout_s),
                grace_s=float(grace_s),
                max_output_bytes=max_output_bytes,
                cancel_event=cancel_event,
            )
        else:
            out_b, err_b, timed_out, cancelled, out_trunc, err_trunc, verified, cleanup_errors = _drain_windows_pipes(
                proc,
                timeout_s=float(timeout_s),
                grace_s=float(grace_s),
                max_output_bytes=max_output_bytes,
                cancel_event=cancel_event,
            )
        return (
            proc.returncode,
            out_b,
            err_b,
            timed_out,
            round(time.monotonic() - t0, 4),
            cleanup_errors,
            verified,
            out_trunc,
            err_trunc,
            cancelled,
        )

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
        rc, out_b, err_b, timed_out, elapsed, errs, verified, out_trunc, err_trunc, cancelled = self._run_raw(
            argv,
            timeout_s=timeout_s,
            cwd=cwd,
            extra_env=extra_env,
            max_output_bytes=max_output_bytes,
            grace_s=grace_s,
            cancel_event=cancel_event,
        )
        return SubprocessOutcome(
            returncode=rc,
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            elapsed_s=elapsed,
            cleanup_errors=errs,
            terminated_verified=verified,
            stdout_truncated=out_trunc,
            stderr_truncated=err_trunc,
            cancelled=cancelled,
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
    if allowed_hosts is not None and host.lower() not in {h.lower() for h in allowed_hosts}:
        raise SecurityBoundaryError(f"Host not in allowlist: {host!r}")
    port = parsed.port if parsed.port is not None else 443
    if port < 1 or port > 65535:
        raise SecurityBoundaryError(f"Invalid URL port rejected: {port}")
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
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0.0 or timeout_s > 120.0:
        raise ValidationError("timeout_s must be finite in (0, 120]")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValidationError("max_bytes must be an integer >= 0")
    if isinstance(max_redirects, bool) or not isinstance(max_redirects, int) or max_redirects < 0:
        raise ValidationError("max_redirects must be an integer >= 0")

    safe_caller_headers: dict[str, str] = {}
    if headers:
        for hk, hv in headers.items():
            low = hk.lower()
            if low in ("host", "connection"):
                raise SecurityBoundaryError(f"Caller override of HTTP header {hk!r} rejected")
            safe_caller_headers[hk] = hv

    current_url = url
    origin_key: tuple[str, str, int] | None = None
    for hop in range(max_redirects + 1):
        parsed, ips = resolve_and_validate_public_ips(current_url, allowed_hosts=allowed_hosts)
        orig_host = parsed.hostname or ""
        port = parsed.port if parsed.port is not None else 443
        cur_origin = (parsed.scheme.lower(), orig_host.lower(), port)
        cross_origin = origin_key is not None and cur_origin != origin_key
        if origin_key is None:
            origin_key = cur_origin
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        req_headers = {"Host": orig_host if port == 443 else f"{orig_host}:{port}", "Connection": "close"}
        for hk, hv in safe_caller_headers.items():
            if cross_origin and hk.lower() in ("authorization", "cookie", "proxy-authorization"):
                continue
            req_headers[hk] = hv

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
