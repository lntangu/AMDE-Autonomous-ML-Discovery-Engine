"""Remote prediction artifact transport and trusted referee evaluation client for GC2."""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from ..artifacts.hashing import safe_json_loads
from .canonical import (
    canonical_ecmascript_json_bytes,
    canonical_ecmascript_sha256,
    raw_bytes_sha256,
)
from .datasets import load_staged_dataset_splits
from .protocol import (
    APPROVED_STAGE_C_CONDITION_IDS,
    APPROVED_STAGE_D_REPLAY_CASES,
    GC2_PROTOCOL_VERSION,
    REQUIRED_STAGE_C_PROVENANCE_FIELDS,
    DataOfficiality,
    FailureClass,
    RunLifecycleState,
    StageCConditionContract,
    StageDReplayContract,
)
from .runner import (
    compute_prediction_artifact_sha256,
    referee_score_prediction_artifact,
)
from .store import scrub_secrets

MAX_INLINE_ARTIFACT_BYTES = 32 * 1024
MAX_CONTROL_JSON_BYTES = 1 * 1024 * 1024
MAX_REMOTE_ARTIFACT_BYTES = 64 * 1024 * 1024
_HTTP_CHUNK_BYTES = 64 * 1024
_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_FORBIDDEN_WORKER_ARTIFACT_KEYS = frozenset(
    {"score", "skill_score", "baseline_score", "referee_evaluated", "y_test", "y_train"}
)
_SAFE_PRESIGNED_UPLOAD_HEADERS = frozenset(
    {
        "content-type",
        "content-md5",
        "x-amz-checksum-sha256",
        "x-amz-content-sha256",
        "x-amz-meta-attempt-number",
        "x-amz-meta-task-id",
        "x-gc2-artifact-sha256",
    }
)
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_DIGEST_RE = re.compile(r"^sha256:[a-f0-9]{64}$")
_IDEM_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,128}$")


class RemoteArtifactIntegrityError(ValueError):
    """Raised when retrieved artifact bytes, digest, size, or binding fail verification."""


class RemoteLeakageViolationError(RuntimeError):
    """Raised when worker artifact or dataset hash check fails holdout integrity."""


class RemoteTransportError(RuntimeError):
    """Raised when control-plane or object-store HTTP transport fails or times out."""


def _scrub_url(url: str) -> str:
    """Return scheme://host[:port]/path with userinfo, query strings, and fragments stripped."""
    try:
        sp = urllib.parse.urlsplit(str(url))
    except Exception:
        return "[INVALID_URL]"
    host = sp.hostname or ""
    if ":" in host and not host.startswith("["):
        host_fmt = f"[{host}]"
    else:
        host_fmt = host
    port_part = f":{sp.port}" if sp.port is not None else ""
    return f"{sp.scheme}://{host_fmt}{port_part}{sp.path}"


def _scrub_text_and_urls(text: str, *, extra_secrets: Collection[str] = ()) -> str:
    """Scrub secrets, paths, Bearer tokens, and query-bearing URLs from log/error text."""
    out = scrub_secrets(str(text))
    for secret in extra_secrets:
        s = str(secret or "").strip()
        if s and len(s) >= 4:
            out = out.replace(s, "[REDACTED_TOKEN]")
    out = re.sub(r"Bearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED_TOKEN]", out, flags=re.IGNORECASE)
    out = re.sub(r"(https?://[^\s?\"'#]+)\?[^\s\"'#]+", r"\1?[REDACTED_QUERY]", out, flags=re.IGNORECASE)
    return out


def _is_loopback_host(hostname: str | None) -> bool:
    return bool(hostname and hostname.lower() in _LOCALHOST_HOSTS)


def _validate_https_or_test_url(
    raw_url: str,
    *,
    allow_insecure_http: bool = False,
    context: str = "URL",
) -> urllib.parse.SplitResult:
    try:
        sp = urllib.parse.urlsplit(str(raw_url).strip())
    except Exception as exc:
        raise ValueError(f"Malformed {context}.") from exc
    if not sp.scheme or not sp.hostname:
        raise ValueError(f"Invalid {context}: scheme and hostname are required.")
    if sp.username is not None or sp.password is not None:
        raise PermissionError(f"Refusing {context} with embedded URL credentials ({_scrub_url(raw_url)}).")
    if sp.fragment:
        raise PermissionError(f"Refusing {context} with URL fragment ({_scrub_url(raw_url)}).")
    scheme = sp.scheme.lower()
    if scheme == "https":
        return sp
    if scheme == "http" and allow_insecure_http and _is_loopback_host(sp.hostname):
        return sp
    raise PermissionError(
        f"Refusing insecure non-HTTPS {context} ({_scrub_url(raw_url)})."
    )


def _resolve_allowed_r2_hosts(explicit_hosts: Collection[str] | None) -> frozenset[str]:
    if explicit_hosts is not None:
        return frozenset(h.strip().lower() for h in explicit_hosts if h and h.strip())
    env_hosts = os.environ.get("GC2_ALLOWED_R2_HOSTS", "")
    return frozenset(h.strip().lower() for h in env_hosts.split(",") if h.strip())


def _validate_upload_destination(
    rel_or_abs: str,
    *,
    base_url: str,
    allow_insecure_http: bool = False,
    allowed_r2_hosts: Collection[str] | None = None,
    expected_task_id: str,
    expected_attempt: int,
    expected_upload_id: str | None = None,
    expected_object_key: str | None = None,
) -> tuple[str, bool]:
    """Validate upload destination; return ``(resolved_url, is_same_origin_control_plane)``."""
    candidate = str(rel_or_abs or "").strip()
    if not candidate:
        raise ValueError("Missing upload destination URL/path.")
    if candidate.startswith("//"):
        raise PermissionError("Refusing protocol-relative upload_url.")
    base_sp = _validate_https_or_test_url(base_url, allow_insecure_http=allow_insecure_http, context="control_plane_url")
    if "://" in candidate or candidate.startswith(("http:", "https:")):
        put_url = candidate
    elif candidate.startswith("/"):
        put_url = f"{base_url.rstrip('/')}/{candidate.lstrip('/')}"
    else:
        raise PermissionError(f"Unsupported upload destination format: {_scrub_url(candidate)}")

    put_sp = _validate_https_or_test_url(put_url, allow_insecure_http=allow_insecure_http, context="upload_url")
    same_origin = (
        put_sp.scheme.lower() == base_sp.scheme.lower()
        and put_sp.netloc.lower() == base_sp.netloc.lower()
    )
    if same_origin:
        if expected_upload_id and expected_upload_id not in put_sp.path:
            raise RemoteArtifactIntegrityError(
                f"Same-origin upload_url does not match declared upload_id ({_scrub_url(put_url)})."
            )
        return put_url, True

    # Cross-origin destination: strict HTTPS presigned R2 policy (never receives worker/referee Bearer token)
    if put_sp.scheme.lower() != "https" and not (
        allow_insecure_http and _is_loopback_host(put_sp.hostname)
    ):
        raise PermissionError(
            f"Refusing non-HTTPS cross-origin upload_url ({_scrub_url(put_url)})."
        )
    host_lower = (put_sp.hostname or "").lower()
    allowlist = _resolve_allowed_r2_hosts(allowed_r2_hosts)
    if host_lower not in allowlist:
        raise PermissionError(
            f"Untrusted cross-origin upload host {_scrub_url(put_url)} is not in allowed R2 hosts."
        )
    qs = urllib.parse.parse_qs(put_sp.query, keep_blank_values=False)
    if "X-Amz-Signature" not in qs or "X-Amz-Expires" not in qs:
        raise PermissionError(
            f"Cross-origin R2 upload_url missing required presigned signature/expiry parameters ({_scrub_url(put_url)})."
        )
    path_clean = put_sp.path.lstrip("/")
    if expected_object_key:
        exp_key = str(expected_object_key).lstrip("/")
        if exp_key not in path_clean:
            raise RemoteArtifactIntegrityError(
                f"Presigned upload_url path not bound to expected object key ({_scrub_url(put_url)})."
            )
    elif expected_upload_id:
        if expected_upload_id not in path_clean and expected_task_id not in path_clean:
            raise RemoteArtifactIntegrityError(
                f"Presigned upload_url path not bound to upload/task identity ({_scrub_url(put_url)})."
            )
    elif expected_task_id not in path_clean or f"{int(expected_attempt)}" not in path_clean:
        raise RemoteArtifactIntegrityError(
            f"Presigned upload_url path not bound to task/attempt ({_scrub_url(put_url)})."
        )
    return put_url, False


def _parse_content_length(headers_map: Mapping[str, str], *, max_bytes: int, safe_url: str) -> int | None:
    raw_len = headers_map.get("content-length")
    if raw_len is None or raw_len == "":
        return None
    try:
        val = int(str(raw_len).strip())
    except ValueError as exc:
        raise RemoteArtifactIntegrityError(f"Malformed Content-Length header from {safe_url}.") from exc
    if val < 0 or val > max_bytes:
        raise RemoteArtifactIntegrityError(
            f"Response Content-Length {val} exceeds allowed limit ({max_bytes} bytes) from {safe_url}."
        )
    return val


def _wrap_http_fn(http_fn: Any, *, allow_insecure_http: bool, default_max_bytes: int = MAX_CONTROL_JSON_BYTES) -> Any:
    """Bind transport options cleanly only when invoking the built-in ``_http_call``."""
    if http_fn is _http_call:
        def _bound_http(
            method: str,
            url: str,
            *,
            headers: Mapping[str, str],
            json_body: Mapping[str, Any] | None = None,
            raw_bytes: bytes | None = None,
            timeout_s: float = 30.0,
            max_response_bytes: int | None = None,
        ) -> tuple[int, bytes, dict[str, str]]:
            return _http_call(
                method,
                url,
                headers=headers,
                json_body=json_body,
                raw_bytes=raw_bytes,
                timeout_s=timeout_s,
                max_response_bytes=max_response_bytes or default_max_bytes,
                allow_insecure_http=allow_insecure_http,
            )

        return _bound_http

    def _bound_custom(
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        json_body: Mapping[str, Any] | None = None,
        raw_bytes: bytes | None = None,
        timeout_s: float = 30.0,
        max_response_bytes: int | None = None,
    ) -> tuple[int, bytes, dict[str, str]]:
        del max_response_bytes
        return http_fn(
            method,
            url,
            headers=headers,
            json_body=json_body,
            raw_bytes=raw_bytes,
            timeout_s=timeout_s,
        )

    return _bound_custom


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all 3xx HTTP redirects cleanly without forwarding headers."""

    def _reject(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any) -> Any:
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise PermissionError(f"HTTP redirect ({int(code)}) refused for {_scrub_url(req.full_url)}.")

    redirect_request = lambda self, req, fp, code, msg, headers, newurl: None  # noqa: E731
    http_error_301 = _reject
    http_error_302 = _reject
    http_error_303 = _reject
    http_error_307 = _reject
    http_error_308 = _reject


def _read_bounded_http_body(
    chunks: Any,
    *,
    status: int,
    resp_headers: Mapping[str, str],
    max_bytes: int,
    safe_url: str,
) -> bytes:
    """Read HTTP body with independent bounds on wire bytes and decompressed payload size."""
    ce = str(resp_headers.get("content-encoding") or "").strip().lower()
    is_identity = ce in ("", "identity")
    is_gzip = ce in ("gzip", "x-gzip")
    is_deflate = ce == "deflate"
    if not (is_identity or is_gzip or is_deflate):
        if status >= 400:
            # Consume up to error cap only so control-plane error text/codes surface cleanly.
            err_raw = bytearray()
            cap = min(max_bytes, 65536)
            for ch in chunks:
                if not ch:
                    continue
                take = min(len(ch), cap - len(err_raw))
                err_raw.extend(ch[:take])
                if len(err_raw) >= cap:
                    break
            return bytes(err_raw)
        raise RemoteArtifactIntegrityError(
            f"Unsupported HTTP Content-Encoding {ce!r} from {safe_url}."
        )

    limit = max_bytes if status < 400 else min(max_bytes, 65536)
    declared_wire_len = (
        _parse_content_length(resp_headers, max_bytes=limit, safe_url=safe_url)
        if status < 400
        else None
    )

    decomp: Any = None
    deflate_fallback_allowed = is_deflate
    if is_gzip:
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif is_deflate:
        decomp = zlib.decompressobj(zlib.MAX_WBITS)

    wire_total = 0
    decoded_buf = bytearray()

    for chunk in chunks:
        if not chunk:
            continue
        wire_total += len(chunk)
        if wire_total > limit:
            if status >= 400:
                break
            raise RemoteArtifactIntegrityError(
                f"HTTP wire response exceeded max bound ({max_bytes} bytes) from {safe_url}."
            )
        if decomp is None:
            decoded_buf.extend(chunk)
            continue

        remaining = limit - len(decoded_buf)
        if remaining < 0:
            raise RemoteArtifactIntegrityError(
                f"Decompressed HTTP response exceeded max bound ({max_bytes} bytes) from {safe_url}."
            )
        try:
            out = decomp.decompress(chunk, remaining + 1)
        except zlib.error as exc:
            if deflate_fallback_allowed and not decoded_buf:
                deflate_fallback_allowed = False
                try:
                    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                    out = decomp.decompress(chunk, remaining + 1)
                except zlib.error as exc2:
                    if status >= 400:
                        return bytes(decoded_buf)
                    raise RemoteArtifactIntegrityError(
                        f"Malformed compressed HTTP response ({ce}) from {safe_url}: {exc2}"
                    ) from exc2
            else:
                if status >= 400:
                    return bytes(decoded_buf)
                raise RemoteArtifactIntegrityError(
                    f"Malformed compressed HTTP response ({ce}) from {safe_url}: {exc}"
                ) from exc
        deflate_fallback_allowed = False
        decoded_buf.extend(out)
        if len(decoded_buf) > limit or decomp.unconsumed_tail:
            if status >= 400:
                del decoded_buf[limit:]
                break
            raise RemoteArtifactIntegrityError(
                f"Decompressed HTTP response exceeded max bound ({max_bytes} bytes) from {safe_url}."
            )

    if status < 400 and declared_wire_len is not None and wire_total != declared_wire_len:
        raise RemoteArtifactIntegrityError(
            f"HTTP wire response truncated ({wire_total} of {declared_wire_len} bytes) from {safe_url}."
        )

    if decomp is not None and status < 400:
        remaining = limit - len(decoded_buf)
        try:
            tail = decomp.flush(remaining + 1)
        except zlib.error as exc:
            raise RemoteArtifactIntegrityError(
                f"Malformed compressed HTTP response ({ce}) from {safe_url}: {exc}"
            ) from exc
        decoded_buf.extend(tail)
        if len(decoded_buf) > limit or not decomp.eof:
            if len(decoded_buf) > limit:
                raise RemoteArtifactIntegrityError(
                    f"Decompressed HTTP response exceeded max bound ({max_bytes} bytes) from {safe_url}."
                )
            raise RemoteArtifactIntegrityError(
                f"Truncated compressed HTTP response ({ce}) from {safe_url}."
            )

    return bytes(decoded_buf)


def _http_call(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    json_body: Mapping[str, Any] | None = None,
    raw_bytes: bytes | None = None,
    timeout_s: float = 30.0,
    max_response_bytes: int = MAX_CONTROL_JSON_BYTES,
    allow_insecure_http: bool = False,
    _transport: str | None = None,
) -> tuple[int, bytes, dict[str, str]]:
    """Execute bounded HTTP request via httpx (if installed) or stdlib urllib with redirects disabled."""
    if json_body is not None and raw_bytes is not None:
        raise ValueError("Specify at most one of json_body or raw_bytes.")
    _validate_https_or_test_url(url, allow_insecure_http=allow_insecure_http, context="HTTP URL")
    safe_url = _scrub_url(url)
    max_bytes = max(1, int(max_response_bytes))
    body_bytes = canonical_ecmascript_json_bytes(json_body) if json_body is not None else raw_bytes
    req_headers = dict(headers)
    if not any(k.lower() == "accept-encoding" for k in req_headers):
        req_headers["Accept-Encoding"] = "identity"
    if json_body is not None:
        req_headers.setdefault("Content-Type", "application/json")
    secret_hints = [
        req_headers.get("Authorization", "").removeprefix("Bearer ").strip(),
    ]

    if _transport in (None, "httpx"):
        try:
            import httpx

            try:
                with httpx.Client(timeout=timeout_s, follow_redirects=False) as client:
                    with client.stream(
                        method.upper(),
                        url,
                        headers=req_headers,
                        content=body_bytes,
                    ) as resp:
                        status = int(resp.status_code)
                        if 300 <= status < 400:
                            raise PermissionError(f"HTTP redirect ({status}) refused for {safe_url}.")
                        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                        payload = _read_bounded_http_body(
                            resp.iter_raw(chunk_size=_HTTP_CHUNK_BYTES),
                            status=status,
                            resp_headers=resp_headers,
                            max_bytes=max_bytes,
                            safe_url=safe_url,
                        )
                        return status, payload, resp_headers
            except (httpx.RemoteProtocolError, httpx.DecodingError) as exc:
                raise RemoteArtifactIntegrityError(
                    f"Malformed or truncated HTTP response from {safe_url}: {_scrub_text_and_urls(str(exc), extra_secrets=secret_hints)}"
                ) from exc
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise RemoteTransportError(
                    f"HTTP transport failure calling {safe_url}: {_scrub_text_and_urls(str(exc), extra_secrets=secret_hints)}"
                ) from exc
        except ImportError:
            if _transport == "httpx":
                raise

    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method.upper())
    try:
        resp = opener.open(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        try:
            code = int(exc.code)
            if 300 <= code < 400:
                raise PermissionError(f"HTTP redirect ({code}) refused for {safe_url}.") from exc
            resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else ())}
            err_fp = exc.fp

            def _err_chunks(fp: Any = err_fp):
                if fp is None:
                    return
                while True:
                    part = fp.read(_HTTP_CHUNK_BYTES)
                    if not part:
                        break
                    yield part

            err_body = _read_bounded_http_body(
                _err_chunks(),
                status=code,
                resp_headers=resp_headers,
                max_bytes=max_bytes,
                safe_url=safe_url,
            )
            return code, err_body, resp_headers
        finally:
            try:
                exc.close()
            except Exception:
                pass
    except PermissionError:
        raise
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise RemoteTransportError(
            f"HTTP transport failure calling {safe_url}: {_scrub_text_and_urls(str(exc), extra_secrets=secret_hints)}"
        ) from exc

    try:
        status = int(resp.status)
        if 300 <= status < 400:
            raise PermissionError(f"HTTP redirect ({status}) refused for {safe_url}.")
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}

        def _resp_chunks():
            while True:
                part = resp.read(_HTTP_CHUNK_BYTES)
                if not part:
                    break
                yield part

        payload = _read_bounded_http_body(
            _resp_chunks(),
            status=status,
            resp_headers=resp_headers,
            max_bytes=max_bytes,
            safe_url=safe_url,
        )
        return status, payload, resp_headers
    except PermissionError:
        raise
    except http.client.IncompleteRead as exc:
        raise RemoteArtifactIntegrityError(
            f"HTTP stream truncated while reading {safe_url}."
        ) from exc
    except (TimeoutError, socket.timeout, OSError) as exc:
        raise RemoteTransportError(
            f"HTTP stream failure reading {safe_url}: {_scrub_text_and_urls(str(exc), extra_secrets=secret_hints)}"
        ) from exc
    finally:
        try:
            resp.close()
        except Exception:
            pass


def _raise_for_control_status(status: int, raw: bytes) -> dict[str, Any]:
    from .cluster import DuplicateSubmissionError, WorkerAuthorizationError

    text = _scrub_text_and_urls(raw.decode("utf-8", errors="replace"))
    if status == 409:
        raise DuplicateSubmissionError(text)
    if status in (401, 403):
        raise WorkerAuthorizationError(text)
    if status >= 400:
        raise RemoteTransportError(f"Control plane HTTP {status}: {text}")
    if not raw:
        return {}
    try:
        parsed = safe_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RemoteArtifactIntegrityError(f"Malformed JSON response from control plane: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RemoteArtifactIntegrityError("Expected JSON object response from control plane.")
    return parsed


def build_canonical_prediction_artifact_bytes(
    artifact: Mapping[str, Any],
    *,
    officiality: str | None = None,
    strip_forbidden_keys: bool = False,
) -> tuple[bytes, str, str, dict[str, Any]]:
    """Serialize artifact deterministically using ECMAScript canonical JSON & compute digests.

    Returns ``(artifact_bytes, artifact_sha256, prediction_artifact_sha256, clean_artifact)``.
    """
    raw_dict = dict(artifact)
    present_forbidden = sorted(_FORBIDDEN_WORKER_ARTIFACT_KEYS & set(raw_dict.keys()))
    if present_forbidden and not strip_forbidden_keys:
        raise ValueError(
            f"Worker prediction artifact contains forbidden referee/label keys: {present_forbidden}"
        )
    if strip_forbidden_keys:
        for fk in _FORBIDDEN_WORKER_ARTIFACT_KEYS:
            raw_dict.pop(fk, None)
    clean_art = scrub_secrets(raw_dict)
    if str(officiality or clean_art.get("officiality") or "") == DataOfficiality.OFFICIAL_SANDBOXED.value:
        if clean_art.get("execution_kind") == "SYNTHETIC_CONNECTIVITY_PING" or clean_art.get("synthetic_demo_only"):
            raise PermissionError("Synthetic telemetry cannot be serialized as an official prediction artifact.")

    pred_art_sha = compute_prediction_artifact_sha256(clean_art)
    clean_art["prediction_artifact_sha256"] = pred_art_sha
    artifact_bytes = canonical_ecmascript_json_bytes(clean_art)
    if len(artifact_bytes) > MAX_REMOTE_ARTIFACT_BYTES:
        raise ValueError(
            f"Prediction artifact ({len(artifact_bytes)} bytes) exceeds max allowed {MAX_REMOTE_ARTIFACT_BYTES} bytes."
        )
    return artifact_bytes, raw_bytes_sha256(artifact_bytes), pred_art_sha, clean_art


def upload_prediction_artifact_remote(
    *,
    control_plane_url: str,
    worker_token: str | None,
    worker_id: str,
    task_id: str,
    attempt_number: int,
    artifact: Mapping[str, Any],
    transport: str = "auto",
    http_fn: Any = _http_call,
    allow_insecure_http: bool = False,
    allowed_r2_hosts: Collection[str] | None = None,
) -> dict[str, Any]:
    """Upload prediction artifact via verified two-step R2/Worker flow or bounded inline fallback."""
    _validate_https_or_test_url(control_plane_url, allow_insecure_http=allow_insecure_http, context="control_plane_url")
    bound_http = _wrap_http_fn(http_fn, allow_insecure_http=allow_insecure_http, default_max_bytes=MAX_CONTROL_JSON_BYTES)
    base_url = control_plane_url.rstrip("/")
    officiality = str(artifact.get("officiality") or "")
    art_bytes, art_sha256, pred_sha256, clean_art = build_canonical_prediction_artifact_bytes(
        artifact,
        officiality=officiality,
        strip_forbidden_keys=False,
    )
    size_bytes = len(art_bytes)
    lease_id = str(clean_art.get("lease_id") or "")
    if not lease_id:
        raise ValueError("Prediction artifact missing lease_id.")

    headers: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
    if worker_token:
        headers["Authorization"] = f"Bearer {worker_token.strip()}"

    decl_body: dict[str, Any] = {
        "task_id": task_id,
        "worker_id": worker_id,
        "lease_id": lease_id,
        "attempt_number": int(attempt_number),
        "artifact_format": "application/json",
        "size_bytes": size_bytes,
        "artifact_sha256": art_sha256,
        "prediction_artifact_sha256": pred_sha256,
        "artifact_metadata": {
            "entrant_id": clean_art.get("entrant_id"),
            "dataset_id": clean_art.get("dataset_id"),
            "dataset_content_sha256": clean_art.get("dataset_content_sha256"),
            "seed": clean_art.get("seed"),
            "execution_kind": clean_art.get("execution_kind"),
            "docker_runtime": clean_art.get("docker_runtime"),
            "image_digest": clean_art.get("image_digest"),
            "y_test_absent_verified": clean_art.get("y_test_absent_verified"),
        },
    }
    if clean_art.get("image_digest") is not None:
        decl_body["approved_image_digest"] = clean_art.get("image_digest")

    include_inline = transport == "inline" or (transport == "auto" and size_bytes <= MAX_INLINE_ARTIFACT_BYTES)
    if transport == "inline" and size_bytes > MAX_INLINE_ARTIFACT_BYTES:
        raise ValueError(
            f"Inline artifact exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes ({size_bytes} bytes); two-step R2 upload required."
        )
    if include_inline:
        decl_body["artifact"] = clean_art

    st, raw, _ = bound_http(
        "POST",
        f"{base_url}/api/v2/control/tasks/artifact",
        headers=headers,
        json_body=decl_body,
        timeout_s=30.0,
    )
    if st == 413 or (transport == "r2" and st >= 400):
        _raise_for_control_status(st, raw)
    resp = _raise_for_control_status(st, raw)

    upload_url = resp.get("upload_url") or resp.get("upload_path")
    upload_id = str(resp.get("upload_id") or "") or None
    object_key = str(resp.get("object_key") or "") or None
    if upload_url or upload_id:
        rel_or_abs = str(upload_url or f"/api/v2/control/tasks/artifact/{upload_id}")
        put_url, is_same_origin = _validate_upload_destination(
            rel_or_abs,
            base_url=base_url,
            allow_insecure_http=allow_insecure_http,
            allowed_r2_hosts=allowed_r2_hosts,
            expected_task_id=task_id,
            expected_attempt=int(attempt_number),
            expected_upload_id=upload_id,
            expected_object_key=object_key,
        )
        put_headers: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
        if is_same_origin:
            put_headers["X-GC2-Artifact-SHA256"] = art_sha256
            if worker_token:
                put_headers["Authorization"] = f"Bearer {worker_token.strip()}"
        else:
            # Presigned R2 destination: never attach worker/referee Bearer Authorization.
            extra_headers = resp.get("upload_headers")
            if isinstance(extra_headers, Mapping):
                for hk, hv in extra_headers.items():
                    h_low = str(hk).strip().lower()
                    if h_low in _SAFE_PRESIGNED_UPLOAD_HEADERS and hv is not None:
                        put_headers[str(hk).strip()] = str(hv)
        try:
            p_st, p_raw, _ = bound_http("PUT", put_url, headers=put_headers, raw_bytes=art_bytes, timeout_s=60.0)
        except PermissionError:
            raise
        except Exception as exc:
            raise RemoteTransportError(
                f"Upload failed to {_scrub_url(put_url)}: {_scrub_text_and_urls(str(exc), extra_secrets=[worker_token or ''])}"
            ) from exc

        if is_same_origin:
            final_resp = _raise_for_control_status(p_st, p_raw)
        else:
            if p_st >= 400:
                raise RemoteTransportError(
                    f"Presigned R2 PUT HTTP {p_st} at {_scrub_url(put_url)}"
                )
            commit_body: dict[str, Any] = {
                "task_id": task_id,
                "worker_id": worker_id,
                "lease_id": lease_id,
                "attempt_number": int(attempt_number),
                "upload_id": upload_id,
                "object_key": object_key,
                "artifact_sha256": art_sha256,
                "prediction_artifact_sha256": pred_sha256,
                "size_bytes": size_bytes,
            }
            c_st, c_raw, _ = bound_http(
                "POST",
                f"{base_url}/api/v2/control/tasks/artifact/commit",
                headers=headers,
                json_body=commit_body,
                timeout_s=30.0,
            )
            final_resp = _raise_for_control_status(c_st, c_raw)

        if final_resp.get("artifact_sha256") and str(final_resp["artifact_sha256"]).lower() != art_sha256:
            raise RemoteArtifactIntegrityError(
                f"Uploaded R2 artifact SHA-256 mismatch: expected={art_sha256}, got={final_resp.get('artifact_sha256')!r}"
            )
        if final_resp.get("size_bytes") is not None and int(final_resp["size_bytes"]) != size_bytes:
            raise RemoteArtifactIntegrityError(
                f"Uploaded R2 size mismatch: expected={size_bytes}, got={final_resp.get('size_bytes')!r}"
            )
        return final_resp

    if size_bytes > MAX_INLINE_ARTIFACT_BYTES:
        raise RemoteArtifactIntegrityError(
            "Server did not issue two-step upload_url for >32 KiB prediction artifact; failing closed."
        )
    return resp


def _disallowed_non_referee_secrets() -> list[str]:
    out: list[str] = []
    for env_name in (
        "GC2_WORKER_TOKEN",
        "GC2_ADMIN_TOKEN",
        "GC2_CONTROL_TOKEN",
        "GC2_OFFICIAL_CONTROL_TOKEN",
    ):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            out.append(val)
    return out


def resolve_referee_token(*, explicit_token: str | None = None, env_var: str = "GC2_REFEREE_TOKEN") -> str:
    """Resolve referee session credential without accepting whitespace, worker, or admin tokens."""
    raw = explicit_token if explicit_token is not None else os.environ.get(env_var)
    tok = str(raw or "").strip()
    if not tok:
        raise PermissionError(
            f"Referee session credential missing or whitespace-only; set {env_var!r} or exchange 'GC2_REFEREE_OIDC_TOKEN' via /api/v2/control/referee/session. Worker/admin tokens are not accepted."
        )
    if tok in _disallowed_non_referee_secrets():
        raise PermissionError("Refusing referee execution with worker, control, or admin token.")
    return tok


def exchange_referee_oidc_session(
    *,
    control_plane_url: str,
    oidc_token: str,
    referee_id: str = "gc2_remote_referee",
    campaign_id: str | None = None,
    officiality: str | None = None,
    http_fn: Any = _http_call,
    allow_insecure_http: bool = False,
) -> dict[str, Any]:
    """One-time exchange of single-use GitHub OIDC JWT for a scoped short-lived referee session token."""
    _validate_https_or_test_url(control_plane_url, allow_insecure_http=allow_insecure_http, context="control_plane_url")
    bound_http = _wrap_http_fn(http_fn, allow_insecure_http=allow_insecure_http, default_max_bytes=MAX_CONTROL_JSON_BYTES)
    oidc = str(oidc_token or "").strip()
    if not oidc:
        raise PermissionError("Referee OIDC token missing or whitespace-only.")
    if oidc in _disallowed_non_referee_secrets():
        raise PermissionError("Refusing referee OIDC exchange using worker or admin token.")

    base_url = control_plane_url.rstrip("/")
    body: dict[str, Any] = {"referee_id": str(referee_id)}
    if campaign_id:
        body["campaign_id"] = str(campaign_id)
    if officiality:
        body["officiality"] = DataOfficiality(officiality).value

    st, raw, _ = bound_http(
        "POST",
        f"{base_url}/api/v2/control/referee/session",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {oidc}",
        },
        json_body=body,
        timeout_s=30.0,
    )
    data = _raise_for_control_status(st, raw)
    session_tok = str(data.get("referee_token") or data.get("token") or "").strip()
    if not session_tok:
        raise PermissionError("Control plane referee session exchange returned an empty token.")
    if session_tok == oidc:
        raise PermissionError("Control plane referee session exchange echoed the raw single-use OIDC JWT.")
    if session_tok in _disallowed_non_referee_secrets():
        raise PermissionError("Control plane referee session token collided with worker/admin credential.")
    return {**data, "referee_token": session_tok}


def resolve_referee_session_token(
    *,
    control_plane_url: str,
    explicit_token: str | None = None,
    env_var: str = "GC2_REFEREE_TOKEN",
    oidc_env_var: str = "GC2_REFEREE_OIDC_TOKEN",
    referee_id: str = "gc2_remote_referee",
    campaign_id: str | None = None,
    officiality: str | None = None,
    http_fn: Any = _http_call,
    allow_insecure_http: bool = False,
) -> str:
    """Resolve pre-issued session token or perform a one-time OIDC-to-session exchange."""
    candidate = explicit_token if explicit_token is not None else os.environ.get(env_var)
    if str(candidate or "").strip():
        return resolve_referee_token(explicit_token=candidate, env_var=env_var)
    oidc_raw = (os.environ.get(oidc_env_var) or "").strip()
    if oidc_raw:
        exchanged = exchange_referee_oidc_session(
            control_plane_url=control_plane_url,
            oidc_token=oidc_raw,
            referee_id=referee_id,
            campaign_id=campaign_id,
            officiality=officiality,
            http_fn=http_fn,
            allow_insecure_http=allow_insecure_http,
        )
        return str(exchanged["referee_token"])
    raise PermissionError(
        f"Referee credential missing or whitespace-only; set {env_var!r} or {oidc_env_var!r}. Worker/admin tokens are not accepted."
    )


class RemoteRefereeClient:
    """Trusted remote referee client pulling staged artifacts, scoring against protected y_test, and submitting referee results."""

    def __init__(
        self,
        *,
        control_plane_url: str,
        referee_token: str,
        repo_root: Path,
        staging_dir: Path | None = None,
        evidence_root: Path | None = None,
        referee_id: str = "gc2_remote_referee",
        http_fn: Any = _http_call,
        allow_insecure_http: bool = False,
        stage_c_verifiers: Mapping[Any, Any] | None = None,
    ) -> None:
        self.allow_insecure_http = bool(allow_insecure_http)
        _validate_https_or_test_url(
            control_plane_url,
            allow_insecure_http=self.allow_insecure_http,
            context="control_plane_url",
        )
        self.control_plane_url = control_plane_url.rstrip("/")
        self.referee_token = resolve_referee_token(explicit_token=referee_token)
        self.repo_root = Path(repo_root).resolve()
        self.staging_dir = Path(staging_dir) if staging_dir is not None else None
        self.evidence_root = Path(evidence_root) if evidence_root is not None else None
        self.referee_id = referee_id
        self._http_fn = _wrap_http_fn(http_fn, allow_insecure_http=self.allow_insecure_http, default_max_bytes=MAX_CONTROL_JSON_BYTES)
        # Empty by default: Stage C conditions fail closed until an independent deterministic verifier is registered.
        self._stage_c_verifiers: dict[Any, Any] = dict(stage_c_verifiers) if stage_c_verifiers else {}

    @classmethod
    def from_oidc_token(
        cls,
        *,
        control_plane_url: str,
        oidc_token: str,
        repo_root: Path,
        staging_dir: Path | None = None,
        evidence_root: Path | None = None,
        referee_id: str = "gc2_remote_referee",
        campaign_id: str | None = None,
        officiality: str | None = None,
        http_fn: Any = _http_call,
        allow_insecure_http: bool = False,
    ) -> RemoteRefereeClient:
        session = exchange_referee_oidc_session(
            control_plane_url=control_plane_url,
            oidc_token=oidc_token,
            referee_id=referee_id,
            campaign_id=campaign_id,
            officiality=officiality,
            http_fn=http_fn,
            allow_insecure_http=allow_insecure_http,
        )
        return cls(
            control_plane_url=control_plane_url,
            referee_token=str(session["referee_token"]),
            repo_root=repo_root,
            staging_dir=staging_dir,
            evidence_root=evidence_root,
            referee_id=referee_id,
            http_fn=http_fn,
            allow_insecure_http=allow_insecure_http,
        )

    def _auth_headers(self, *, content_type: str | None = "application/json") -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.referee_token}",
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def claim_next_task(
        self,
        *,
        task_id: str | None = None,
        campaign_id: str | None = None,
        officiality: str | None = None,
        lease_ttl_s: float = 300.0,
    ) -> dict[str, Any] | None:
        body: dict[str, Any] = {
            "referee_id": self.referee_id,
            "lease_ttl_s": float(lease_ttl_s),
        }
        if task_id:
            body["task_id"] = task_id
        if campaign_id:
            body["campaign_id"] = campaign_id
        if officiality:
            body["officiality"] = DataOfficiality(officiality).value
        st, raw, _ = self._http_fn(
            "POST",
            f"{self.control_plane_url}/api/v2/control/referee/claim",
            headers=self._auth_headers(),
            json_body=body,
            timeout_s=30.0,
        )
        data = _raise_for_control_status(st, raw)
        task = data.get("task") if "task" in data else (data if data.get("task_id") else None)
        if not task:
            return None
        required = (
            "task_id",
            "campaign_id",
            "officiality",
            "stage",
            "entrant_id",
            "dataset_id",
            "task_type",
            "primary_metric",
            "seed",
            "worker_id",
            "lease_id",
            "attempt_number",
            "prediction_artifact_sha256",
        )
        missing = [k for k in required if task.get(k) is None or task.get(k) == ""]
        if missing:
            raise RemoteArtifactIntegrityError(f"Referee claim missing required fields: {missing}")
        pred_sha = str(task.get("prediction_artifact_sha256") or "").lower()
        if not _HEX64_RE.match(pred_sha):
            raise RemoteArtifactIntegrityError(
                f"Referee claim has invalid prediction_artifact_sha256: {pred_sha!r}"
            )
        off = str(task["officiality"])
        if off == DataOfficiality.OFFICIAL_SANDBOXED.value:
            digest = str(task.get("approved_image_digest") or "").lower()
            if not _DIGEST_RE.match(digest):
                raise RemoteArtifactIntegrityError(
                    f"OFFICIAL_SANDBOXED referee claim missing canonical approved_image_digest: {digest!r}"
                )
            art_sha = str(task.get("artifact_sha256") or "").lower()
            if not _HEX64_RE.match(art_sha):
                raise RemoteArtifactIntegrityError(
                    f"OFFICIAL_SANDBOXED referee claim missing canonical artifact_sha256: {art_sha!r}"
                )
            if task.get("size_bytes") is None or int(task["size_bytes"]) <= 0:
                raise RemoteArtifactIntegrityError("OFFICIAL_SANDBOXED referee claim missing valid size_bytes.")
        return dict(task)

    def fetch_prediction_artifact(self, *, task: Mapping[str, Any]) -> tuple[bytes, dict[str, Any], str]:
        tid = str(task["task_id"])
        officiality = str(task.get("officiality") or "")
        claimed_bytes_sha = str(task.get("artifact_sha256") or "").lower()
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value and not _HEX64_RE.match(claimed_bytes_sha):
            raise RemoteArtifactIntegrityError("Claimed OFFICIAL_SANDBOXED task missing canonical artifact_sha256.")

        params: dict[str, str] = {
            "attempt_number": str(int(task["attempt_number"])),
            "lease_id": str(task["lease_id"]),
        }
        if task.get("referee_claim_id"):
            params["referee_claim_id"] = str(task["referee_claim_id"])
        if task.get("artifact_id"):
            params["artifact_id"] = str(task["artifact_id"])
        qs = urllib.parse.urlencode(params)
        url = f"{self.control_plane_url}/api/v2/control/referee/artifacts/{urllib.parse.quote(tid)}?{qs}"

        st, raw_bytes, _ = self._http_fn(
            "GET",
            url,
            headers=self._auth_headers(content_type=None),
            timeout_s=60.0,
            max_response_bytes=MAX_REMOTE_ARTIFACT_BYTES,
        )
        if st >= 400:
            _raise_for_control_status(st, raw_bytes)
        if not raw_bytes or len(raw_bytes) > MAX_REMOTE_ARTIFACT_BYTES:
            raise RemoteArtifactIntegrityError(
                f"Retrieved artifact byte length out of bounds: {len(raw_bytes)} bytes."
            )

        actual_bytes_sha = raw_bytes_sha256(raw_bytes)
        if claimed_bytes_sha:
            if not _HEX64_RE.match(claimed_bytes_sha) or actual_bytes_sha != claimed_bytes_sha:
                raise RemoteArtifactIntegrityError(
                    f"Artifact byte SHA-256 mismatch: expected={claimed_bytes_sha}, actual={actual_bytes_sha}"
                )
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value and task.get("size_bytes") is None:
            raise RemoteArtifactIntegrityError("Claimed OFFICIAL_SANDBOXED task missing size_bytes.")
        if task.get("size_bytes") is not None and int(task["size_bytes"]) != len(raw_bytes):
            raise RemoteArtifactIntegrityError(
                f"Artifact size mismatch: expected={task['size_bytes']}, actual={len(raw_bytes)}"
            )

        try:
            parsed = safe_json_loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RemoteArtifactIntegrityError(f"Malformed artifact JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RemoteArtifactIntegrityError("Prediction artifact payload must decode to a JSON object.")

        return raw_bytes, parsed, actual_bytes_sha

    def _build_fail_closed_result(
        self,
        *,
        task: Mapping[str, Any],
        error_class: str,
        error_summary: str,
        artifact_sha256: str | None,
        prediction_artifact_sha256: str | None,
        leakage_audit_passed: bool,
    ) -> dict[str, Any]:
        err = _scrub_text_and_urls(error_summary, extra_secrets=[self.referee_token])
        pred_sha = str(prediction_artifact_sha256 or "").lower()
        if not _HEX64_RE.match(pred_sha):
            raise RemoteArtifactIntegrityError(
                "Refusing fail-closed submission without a valid claimed prediction_artifact_sha256."
            )
        art_sha = str(artifact_sha256 or "").lower()
        if not _HEX64_RE.match(art_sha):
            raise RemoteArtifactIntegrityError(
                "Refusing fail-closed submission without a valid raw artifact_sha256 (never substituting prediction_artifact_sha256)."
            )
        if art_sha == pred_sha:
            raise RemoteArtifactIntegrityError(
                "Invalid artifact provenance: raw artifact_sha256 must not equal pre-hash prediction_artifact_sha256."
            )
        ev_payload = scrub_secrets(
            {
                "task_id": str(task["task_id"]),
                "campaign_id": str(task["campaign_id"]),
                "worker_id": str(task["worker_id"]),
                "lease_id": str(task["lease_id"]),
                "attempt_number": int(task["attempt_number"]),
                "entrant_id": str(task["entrant_id"]),
                "dataset_id": str(task["dataset_id"]),
                "task_type": str(task["task_type"]),
                "primary_metric": str(task["primary_metric"]),
                "stage": str(task["stage"]),
                "seed": int(task["seed"]),
                "state": RunLifecycleState.FAILED.value,
                "error_class": error_class,
                "error_summary": err,
                "leakage_audit_passed": leakage_audit_passed,
                "artifact_sha256": art_sha,
                "prediction_artifact_sha256": pred_sha,
                "referee_evaluated": True,
                "referee_id": self.referee_id,
                "protocol_version": GC2_PROTOCOL_VERSION,
            }
        )
        bundle_sha = canonical_ecmascript_sha256(ev_payload)
        idem = f"ref_{task['task_id']}_a{int(task['attempt_number'])}_{pred_sha[:12]}_fail"
        idem = re.sub(r"[^A-Za-z0-9_.:-]", "_", idem)[:128]
        if not _IDEM_RE.match(idem):
            idem = f"ref_{hashlib.sha256(idem.encode()).hexdigest()[:24]}"
        return {
            "task_id": str(task["task_id"]),
            "worker_id": str(task["worker_id"]),
            "lease_id": str(task["lease_id"]),
            "attempt_number": int(task["attempt_number"]),
            "referee_claim_id": task.get("referee_claim_id"),
            "prediction_artifact_sha256": pred_sha,
            "artifact_sha256": art_sha,
            "idempotency_key": idem,
            "state": RunLifecycleState.FAILED.value,
            "score": None,
            "skill_score": None,
            "baseline_score": None,
            "metric": str(task["primary_metric"]),
            "metric_version": GC2_PROTOCOL_VERSION,
            "train_time_s": 0.0,
            "peak_rss_mb": 0.0,
            "cpu_pct": 0.0,
            "error_class": error_class,
            "error_summary": err,
            "bundle_sha256": bundle_sha,
            "evidence_payload": ev_payload,
        }

    def validate_and_score_claimed_artifact(
        self,
        *,
        task: Mapping[str, Any],
        artifact: Mapping[str, Any],
        artifact_bytes_sha256: str,
    ) -> dict[str, Any]:
        """Validate full identity/provenance/schema, load protected staged labels, and score authoritatively."""
        for fk in _FORBIDDEN_WORKER_ARTIFACT_KEYS:
            if fk in artifact:
                raise RemoteLeakageViolationError(
                    f"Worker artifact illegally supplied protected key {fk!r}."
                )

        checks = [
            ("task_id", str(task["task_id"]), str(artifact.get("task_id") or "")),
            ("campaign_id", str(task["campaign_id"]), str(artifact.get("campaign_id") or "")),
            ("officiality", str(task["officiality"]), str(artifact.get("officiality") or "")),
            ("stage", str(task["stage"]), str(artifact.get("stage") or "")),
            ("worker_id", str(task["worker_id"]), str(artifact.get("worker_id") or "")),
            ("lease_id", str(task["lease_id"]), str(artifact.get("lease_id") or "")),
            ("entrant_id", str(task["entrant_id"]), str(artifact.get("entrant_id") or "")),
            ("dataset_id", str(task["dataset_id"]), str(artifact.get("dataset_id") or "")),
            ("task_type", str(task["task_type"]), str(artifact.get("task_type") or "")),
            ("primary_metric", str(task["primary_metric"]), str(artifact.get("primary_metric") or "")),
            ("attempt_number", str(int(task["attempt_number"])), str(artifact.get("attempt_number") or "")),
            ("seed", str(int(task["seed"])), str(artifact.get("seed") or "")),
        ]
        for field_name, exp_v, got_v in checks:
            if not got_v or got_v != exp_v:
                raise RemoteArtifactIntegrityError(
                    f"Artifact {field_name} binding mismatch: expected={exp_v!r}, got={got_v!r}"
                )

        declared_pred_sha = str(artifact.get("prediction_artifact_sha256") or "").lower()
        try:
            computed_pred_sha = compute_prediction_artifact_sha256(artifact)
        except (TypeError, ValueError) as exc:
            raise RemoteArtifactIntegrityError(f"Artifact cannot be canonicalized cleanly: {exc}") from exc
        if not _HEX64_RE.match(declared_pred_sha) or declared_pred_sha != computed_pred_sha:
            raise RemoteArtifactIntegrityError(
                f"Internal prediction_artifact_sha256 mismatch: declared={declared_pred_sha!r}, computed={computed_pred_sha!r}"
            )
        claimed_pred_sha = str(task.get("prediction_artifact_sha256") or "").lower()
        if not _HEX64_RE.match(claimed_pred_sha):
            raise RemoteArtifactIntegrityError(
                f"Claimed task missing valid prediction_artifact_sha256: {claimed_pred_sha!r}"
            )
        if declared_pred_sha != claimed_pred_sha:
            raise RemoteArtifactIntegrityError(
                f"Claimed prediction_artifact_sha256 mismatch: claim={claimed_pred_sha!r}, artifact={declared_pred_sha!r}"
            )

        bytes_sha_norm = str(artifact_bytes_sha256 or "").lower()
        if not _HEX64_RE.match(bytes_sha_norm):
            raise RemoteArtifactIntegrityError(
                f"Missing or invalid raw artifact_bytes_sha256: {bytes_sha_norm!r}"
            )
        claimed_art_sha = str(task.get("artifact_sha256") or "").lower()
        if str(task["officiality"]) == DataOfficiality.OFFICIAL_SANDBOXED.value and not _HEX64_RE.match(claimed_art_sha):
            raise RemoteArtifactIntegrityError(
                f"Claimed OFFICIAL_SANDBOXED task missing valid artifact_sha256: {claimed_art_sha!r}"
            )
        if claimed_art_sha:
            if not _HEX64_RE.match(claimed_art_sha) or bytes_sha_norm != claimed_art_sha:
                raise RemoteArtifactIntegrityError(
                    f"Artifact raw byte SHA-256 mismatch: claim={claimed_art_sha!r}, actual={bytes_sha_norm!r}"
                )
        if bytes_sha_norm == declared_pred_sha:
            raise RemoteArtifactIntegrityError(
                "Invalid artifact provenance: raw artifact_sha256 must not be identical to pre-hash prediction_artifact_sha256."
            )

        officiality = str(task["officiality"])
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value:
            if artifact.get("synthetic_demo_only") is True:
                raise RemoteLeakageViolationError("Synthetic telemetry rejected in OFFICIAL_SANDBOXED.")
            if artifact.get("execution_kind") != "REAL_GVISOR_CONTAINER" or artifact.get("docker_runtime") != "runsc":
                raise RemoteArtifactIntegrityError(
                    f"Official artifact must use REAL_GVISOR_CONTAINER + runsc, got {artifact.get('execution_kind')!r}/{artifact.get('docker_runtime')!r}"
                )
            if artifact.get("y_test_absent_verified") is not True:
                raise RemoteLeakageViolationError("Official artifact failed y_test_absent_verified=True check.")
            exp_img = str(task.get("approved_image_digest") or "").lower()
            got_img = str(artifact.get("image_digest") or "").lower()
            if not _DIGEST_RE.match(exp_img) or got_img != exp_img:
                raise RemoteArtifactIntegrityError(
                    f"Official image_digest mismatch: expected={exp_img!r}, got={got_img!r}"
                )

        ds_manifest = self.repo_root / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
        try:
            ds_data = load_staged_dataset_splits(
                str(task["dataset_id"]),
                staging_dir=self.staging_dir,
                manifest_path=ds_manifest if ds_manifest.is_file() else None,
                seed=int(task["seed"]),
                verify_hash=True,
            )
        except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
            raise RemoteLeakageViolationError(
                f"Protected staged dataset/manifest integrity verification failed: {exc}"
            ) from exc

        auth_task_type = str(ds_data["task_type"])
        auth_primary_metric = str(ds_data["primary_metric"])
        auth_stage = str(ds_data["stage"])
        if str(task["task_type"]) != auth_task_type:
            raise RemoteLeakageViolationError(
                f"Task task_type {task['task_type']!r} contradicts authoritative dataset manifest {auth_task_type!r}."
            )
        if str(task["primary_metric"]) != auth_primary_metric:
            raise RemoteLeakageViolationError(
                f"Task primary_metric {task['primary_metric']!r} contradicts authoritative dataset manifest {auth_primary_metric!r}."
            )
        task_stage = str(task["stage"])
        if task_stage in ("stage_c_robustness", "stage_d_independent_replay"):
            if auth_stage != "stage_a_screening":
                raise RemoteLeakageViolationError(
                    f"Task stage {task_stage!r} may only reuse stage_a_screening datasets, got authoritative manifest {auth_stage!r}."
                )
        elif task_stage != auth_stage:
            raise RemoteLeakageViolationError(
                f"Task stage {task_stage!r} contradicts authoritative dataset manifest {auth_stage!r}."
            )

        staged_source_sha = str(ds_data["content_sha256"]).lower()
        ds_art_sha = str(artifact.get("dataset_content_sha256") or "").lower()
        if officiality == DataOfficiality.OFFICIAL_SANDBOXED.value and not _HEX64_RE.match(ds_art_sha):
            raise RemoteLeakageViolationError(
                "OFFICIAL_SANDBOXED artifact missing mandatory dataset_content_sha256."
            )
        if ds_art_sha and ds_art_sha != staged_source_sha:
            raise RemoteLeakageViolationError(
                f"Dataset split content SHA-256 mismatch: staged={ds_data['content_sha256']}, artifact={ds_art_sha}"
            )

        score_y_test = ds_data["y_test"]
        score_y_train = ds_data["y_train"]
        stage_c_prov_record: dict[str, Any] | None = None
        stage_d_prov_record: dict[str, Any] | None = None

        if task_stage == "stage_c_robustness":
            # Separate source-data identity from transformed-data identity and fail closed on any missing/unverified provenance.
            missing_task_fields = [f for f in REQUIRED_STAGE_C_PROVENANCE_FIELDS if task.get(f) is None or str(task.get(f)).strip() == ""]
            if missing_task_fields:
                raise RemoteArtifactIntegrityError(
                    f"Stage C task manifest missing required perturbation provenance fields: {missing_task_fields}"
                )
            missing_art_fields = [f for f in REQUIRED_STAGE_C_PROVENANCE_FIELDS if artifact.get(f) is None or str(artifact.get(f)).strip() == ""]
            if missing_art_fields:
                raise RemoteArtifactIntegrityError(
                    f"Stage C worker artifact missing required perturbation provenance fields: {missing_art_fields}"
                )
            if isinstance(task.get("perturbation_seed"), bool) or not isinstance(task.get("perturbation_seed"), int):
                raise RemoteArtifactIntegrityError(
                    f"Stage C task manifest invalid perturbation_seed: {task.get('perturbation_seed')!r}"
                )
            if isinstance(artifact.get("perturbation_seed"), bool) or not isinstance(artifact.get("perturbation_seed"), int):
                raise RemoteArtifactIntegrityError(
                    f"Stage C worker artifact invalid perturbation_seed: {artifact.get('perturbation_seed')!r}"
                )

            task_contract = StageCConditionContract(
                condition_id=str(task["condition_id"]).strip(),
                perturbation_id=str(task["perturbation_id"]).strip(),
                perturbation_version=str(task["perturbation_version"]).strip(),
                perturbation_seed=int(task["perturbation_seed"]),
                source_dataset_sha256=str(task["source_dataset_sha256"]).lower(),
                perturbed_content_sha256=str(task["perturbed_content_sha256"]).lower(),
                transformation_scope=str(task["transformation_scope"]).strip(),
                transformation_config_digest=str(task["transformation_config_digest"]).lower(),
            )
            art_contract = StageCConditionContract(
                condition_id=str(artifact["condition_id"]).strip(),
                perturbation_id=str(artifact["perturbation_id"]).strip(),
                perturbation_version=str(artifact["perturbation_version"]).strip(),
                perturbation_seed=int(artifact["perturbation_seed"]),
                source_dataset_sha256=str(artifact["source_dataset_sha256"]).lower(),
                perturbed_content_sha256=str(artifact["perturbed_content_sha256"]).lower(),
                transformation_scope=str(artifact["transformation_scope"]).strip(),
                transformation_config_digest=str(artifact["transformation_config_digest"]).lower(),
            )
            c_errs = task_contract.validate()
            if c_errs:
                raise RemoteArtifactIntegrityError(f"Invalid Stage C task contract: {'; '.join(c_errs)}")
            a_errs = art_contract.validate()
            if a_errs:
                raise RemoteArtifactIntegrityError(f"Invalid Stage C worker artifact contract: {'; '.join(a_errs)}")
            if art_contract.source_dataset_sha256 != staged_source_sha or task_contract.source_dataset_sha256 != staged_source_sha:
                raise RemoteLeakageViolationError(
                    f"Stage C source_dataset_sha256 mismatch against staged Stage A source {staged_source_sha}."
                )
            if art_contract != task_contract:
                mismatches = [
                    f for f in REQUIRED_STAGE_C_PROVENANCE_FIELDS
                    if getattr(art_contract, f) != getattr(task_contract, f)
                ]
                raise RemoteArtifactIntegrityError(
                    f"Stage C artifact provenance mismatch against frozen task manifest on fields: {mismatches}"
                )

            verifier = self._stage_c_verifiers.get((task_contract.condition_id, task_contract.perturbation_version))
            if verifier is None:
                verifier = self._stage_c_verifiers.get(task_contract.condition_id)
            if verifier is None or not callable(verifier):
                raise RemoteArtifactIntegrityError(
                    f"Stage C condition {task_contract.condition_id!r} (version {task_contract.perturbation_version!r}) "
                    "is not registered with an independent deterministic Referee verifier."
                )
            verified = verifier(
                ds_data=ds_data,
                condition_id=task_contract.condition_id,
                perturbation_id=task_contract.perturbation_id,
                perturbation_version=task_contract.perturbation_version,
                perturbation_seed=task_contract.perturbation_seed,
                transformation_config_digest=task_contract.transformation_config_digest,
            )
            if not isinstance(verified, Mapping):
                raise RemoteArtifactIntegrityError("Stage C verifier returned invalid non-mapping payload.")
            for fld in (
                "condition_id",
                "perturbation_id",
                "perturbation_version",
                "transformation_scope",
                "transformation_config_digest",
                "perturbed_content_sha256",
            ):
                got_v = str(verified.get(fld) or "")
                if fld.endswith("_sha256") or fld.endswith("_digest"):
                    got_v = got_v.lower()
                exp_v = getattr(task_contract, fld)
                if got_v != exp_v:
                    raise RemoteArtifactIntegrityError(
                        f"Independent Stage C verifier mismatch for {fld}: expected={exp_v!r}, recomputed={got_v!r}"
                    )
            if str(verified.get("perturbed_content_sha256") or "").lower() == staged_source_sha:
                raise RemoteArtifactIntegrityError(
                    "Independent Stage C verifier produced unchanged source dataset hash; refusing unperturbed dataset."
                )
            if "y_test" in verified and verified["y_test"] is not None:
                score_y_test = verified["y_test"]
            if "y_train" in verified and verified["y_train"] is not None:
                score_y_train = verified["y_train"]
            stage_c_prov_record = {
                "condition_id": task_contract.condition_id,
                "perturbation_id": task_contract.perturbation_id,
                "perturbation_version": task_contract.perturbation_version,
                "perturbation_seed": task_contract.perturbation_seed,
                "source_dataset_sha256": task_contract.source_dataset_sha256,
                "perturbed_content_sha256": task_contract.perturbed_content_sha256,
                "transformation_scope": task_contract.transformation_scope,
                "transformation_config_digest": task_contract.transformation_config_digest,
                "independently_verified": True,
            }

        elif task_stage == "stage_d_independent_replay":
            task_case = str(task.get("replay_case_id") or "").strip()
            art_case = str(artifact.get("replay_case_id") or "").strip()
            if not task_case or not art_case:
                raise RemoteArtifactIntegrityError(
                    "Stage D replay requires replay_case_id on both task manifest and worker artifact."
                )
            if task_case != art_case:
                raise RemoteArtifactIntegrityError(
                    f"Stage D replay_case_id mismatch: expected={task_case!r}, got={art_case!r}"
                )
            src_task_sha = str(task.get("source_dataset_sha256") or staged_source_sha).lower()
            src_art_sha = str(artifact.get("source_dataset_sha256") or ds_art_sha).lower()
            if src_task_sha != staged_source_sha or src_art_sha != staged_source_sha:
                raise RemoteLeakageViolationError(
                    f"Stage D source_dataset_sha256 mismatch against staged Stage A source {staged_source_sha}."
                )
            clean_ok = artifact.get("replay_clean_worker_verified") is True
            d_contract = StageDReplayContract(
                replay_case_id=art_case,
                source_dataset_sha256=src_art_sha,
                seed=int(artifact["seed"]),
                clean_worker_verified=clean_ok,
            )
            d_errs = d_contract.validate()
            if d_errs:
                raise RemoteArtifactIntegrityError(f"Invalid Stage D replay contract: {'; '.join(d_errs)}")
            stage_d_prov_record = {
                "replay_case_id": d_contract.replay_case_id,
                "source_dataset_sha256": d_contract.source_dataset_sha256,
                "seed": d_contract.seed,
                "clean_worker_verified": d_contract.clean_worker_verified,
            }

        try:
            scored = referee_score_prediction_artifact(
                artifact,
                y_test=score_y_test,
                y_train=score_y_train,
                repo_root=self.repo_root,
                evidence_root=self.evidence_root,
                referee_id=self.referee_id,
                expected_task_type=auth_task_type,
                expected_primary_metric=auth_primary_metric,
                expected_dataset_id=str(task["dataset_id"]),
                expected_campaign_id=str(task["campaign_id"]),
                expected_stage=task_stage,
                expected_officiality=officiality,
                expected_seed=int(task["seed"]),
                expected_entrant_id=str(task["entrant_id"]),
            )
        except PermissionError as exc:
            msg = str(exc)
            if "y_test" in msg or "leakage" in msg.lower() or "protected key" in msg.lower():
                raise RemoteLeakageViolationError(msg) from exc
            raise RemoteArtifactIntegrityError(msg) from exc
        except (ValueError, KeyError, FileNotFoundError, TypeError) as exc:
            raise RemoteArtifactIntegrityError(f"Referee scoring rejected artifact: {exc}") from exc

        # Recompute canonical ECMAScript SHA-256 over evidence_payload (without embedded expected_sha256)
        raw_ev = dict(scored.get("evidence_payload") or {})
        raw_ev.pop("expected_sha256", None)
        raw_ev["artifact_sha256"] = artifact_bytes_sha256
        raw_ev["dataset_content_sha256"] = ds_data["content_sha256"]
        raw_ev["task_type"] = auth_task_type
        raw_ev["primary_metric"] = auth_primary_metric
        if stage_c_prov_record is not None:
            raw_ev["stage_c_provenance"] = stage_c_prov_record
        if stage_d_prov_record is not None:
            raw_ev["stage_d_provenance"] = stage_d_prov_record
        if task.get("referee_claim_id"):
            raw_ev["referee_claim_id"] = str(task["referee_claim_id"])
        clean_ev = scrub_secrets(raw_ev)
        ev_bytes = canonical_ecmascript_json_bytes(clean_ev)
        if len(ev_bytes) > MAX_INLINE_ARTIFACT_BYTES:
            raise RemoteArtifactIntegrityError(
                f"Referee evidence payload exceeds {MAX_INLINE_ARTIFACT_BYTES} bytes."
            )
        bundle_sha = raw_bytes_sha256(ev_bytes)

        if scored["state"] == RunLifecycleState.COMPLETED.value:
            ev_metric = str(((clean_ev.get("metrics") or {}).get("primary_metric_name")) or "")
            if ev_metric != auth_primary_metric:
                raise RemoteArtifactIntegrityError(
                    f"Evidence metric mismatch: expected={auth_primary_metric!r}, got={ev_metric!r}"
                )

        idem = f"ref_{task['task_id']}_a{int(task['attempt_number'])}_{declared_pred_sha[:12]}"
        idem = re.sub(r"[^A-Za-z0-9_.:-]", "_", idem)[:128]
        if not _IDEM_RE.match(idem):
            idem = f"ref_{hashlib.sha256(idem.encode()).hexdigest()[:24]}"

        return {
            "task_id": str(task["task_id"]),
            "worker_id": str(task["worker_id"]),
            "lease_id": str(task["lease_id"]),
            "attempt_number": int(task["attempt_number"]),
            "referee_claim_id": task.get("referee_claim_id"),
            "prediction_artifact_sha256": declared_pred_sha,
            "artifact_sha256": artifact_bytes_sha256,
            "idempotency_key": idem,
            "state": scored["state"],
            "score": scored.get("score"),
            "skill_score": scored.get("skill_score"),
            "baseline_score": scored.get("baseline_score"),
            "metric": auth_primary_metric,
            "metric_version": GC2_PROTOCOL_VERSION,
            "train_time_s": float(scored.get("train_time_s", 0.0)),
            "peak_rss_mb": float(scored.get("peak_rss_mb", 0.0)),
            "cpu_pct": float(scored.get("cpu_pct", 0.0)),
            "error_class": scored.get("error_class"),
            "error_summary": scored.get("error_summary"),
            "bundle_sha256": bundle_sha,
            "evidence_payload": clean_ev,
        }

    def submit_referee_result(self, *, evaluation_result: Mapping[str, Any]) -> dict[str, Any]:
        payload = {
            k: v
            for k, v in evaluation_result.items()
            if v is not None or k in ("score", "skill_score", "baseline_score", "error_class", "error_summary")
        }
        payload.pop("officiality", None)
        st, raw, _ = self._http_fn(
            "POST",
            f"{self.control_plane_url}/api/v2/control/tasks/referee-evaluate",
            headers=self._auth_headers(),
            json_body=payload,
            timeout_s=30.0,
        )
        return _raise_for_control_status(st, raw)

    def evaluate_claimed_task(self, *, task: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch artifact, verify & score against protected labels, and submit referee decision (failing closed)."""
        claimed_art_sha = str(task.get("artifact_sha256") or "").lower() or None
        claimed_pred_sha = str(task.get("prediction_artifact_sha256") or "").lower() or None
        try:
            raw_bytes, artifact, bytes_sha = self.fetch_prediction_artifact(task=task)
            del raw_bytes
            eval_res = self.validate_and_score_claimed_artifact(
                task=task,
                artifact=artifact,
                artifact_bytes_sha256=bytes_sha,
            )
        except RemoteLeakageViolationError as exc:
            eval_res = self._build_fail_closed_result(
                task=task,
                error_class=FailureClass.LEAKAGE_VIOLATION.value,
                error_summary=str(exc),
                artifact_sha256=claimed_art_sha,
                prediction_artifact_sha256=claimed_pred_sha,
                leakage_audit_passed=False,
            )
        except RemoteArtifactIntegrityError as exc:
            eval_res = self._build_fail_closed_result(
                task=task,
                error_class=FailureClass.INVALID_ARTIFACT.value,
                error_summary=str(exc),
                artifact_sha256=claimed_art_sha,
                prediction_artifact_sha256=claimed_pred_sha,
                leakage_audit_passed=True,
            )
        return self.submit_referee_result(evaluation_result=eval_res)

    def run_until_empty(
        self,
        *,
        task_id: str | None = None,
        campaign_id: str | None = None,
        officiality: str | None = None,
        max_tasks: int = 10,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        limit = 1 if task_id else max(1, int(max_tasks))
        for _ in range(limit):
            task = self.claim_next_task(
                task_id=task_id,
                campaign_id=campaign_id,
                officiality=officiality,
            )
            if task is None:
                break
            results.append(self.evaluate_claimed_task(task=task))
        return results
