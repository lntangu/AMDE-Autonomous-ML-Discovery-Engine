"""Concrete provider-neutral external connectors (EXT-001: HuggingFace, OpenML, GitHub, MCP).

Architecture A & security invariants:
- Zero mandatory third-party cloud/HTTP SDK dependencies (pure Python stdlib).
- Zero network calls or eager `torch` imports on module import.
- Presence-only authentication inspection (`inspect_auth_status`): NEVER reads, logs,
  stores, or returns token/key values or credential file contents.
- Strict HTTPS-only transport enforcement, slug/query injection validation, and
  `contracts.validate_safe_relpath` containment for all materialized artifacts.
- Fail-closed SHA-256 verification (`TamperDetectedError` on digest mismatch) and
  permissive SPDX license enforcement on `DatasetGovernanceRecord`.
- Advisory-only MCP connector: explicit tool allowlist and `allow_mutation=False` default
  (`ProviderApprovalRequiredError` on mutating tool invocations).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import os
import re
import shutil
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from ..contracts import (
    ContractValidationError,
    TamperDetectedError,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    strict_json_loads,
    validate_safe_relpath,
)
from .base import (
    ArtifactDownloadRecord,
    DatasetGovernanceRecord,
    ExternalProviderAdapter,
    ProviderApprovalRequiredError,
    ProviderAuthError,
    ProviderAuthStatus,
    ProviderError,
    ProviderJobStatus,
    ProviderQuotaError,
    ProviderUnavailableError,
)
from .kaggle import KaggleProviderAdapter

# Permissive SPDX identifiers aligned with AMDE data/model governance.
PERMISSIVE_EXTERNAL_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc0-1.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "unlicense",
        "public-domain",
    }
)

_SAFE_QUERY_RE = re.compile(r"^[A-Za-z0-9 ._:/+\-]{1,160}$")
_SAFE_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*){0,2}$")
_SAFE_GH_RUN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)/runs/([0-9]{1,20})$")
_SAFE_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_MUTATING_TOOL_PREFIXES: tuple[str, ...] = (
    "write",
    "create",
    "update",
    "delete",
    "remove",
    "push",
    "publish",
    "deploy",
    "execute",
    "run",
    "mutate",
    "commit",
    "merge",
)

# Transport signature: (url, headers, timeout_s) -> (status_code, body_bytes, response_headers)
HttpTransport = Callable[[str, Mapping[str, str], float], tuple[int, bytes, Mapping[str, str]]]
# MCP JSON-RPC read-only transport signature: (server_name, method, params, timeout_s) -> payload dict
McpTransport = Callable[[str, str, Mapping[str, Any], float], Mapping[str, Any]]


def _validate_https_url(url: str) -> str:
    s = require_non_empty_str(url, "url", max_len=2048)
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ContractValidationError(f"Only HTTPS URLs with a host are permitted, got {s!r}")
    return s


def _validate_query(query: str) -> str:
    q = require_non_empty_str(query, "query", max_len=160).strip()
    if not _SAFE_QUERY_RE.match(q):
        raise ContractValidationError(f"Unsafe discovery query: {q!r}")
    return q


def _validate_limit(limit: int, *, max_limit: int = 100) -> int:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > max_limit:
        raise ContractValidationError(f"limit must be an int in [1, {max_limit}], got {limit!r}")
    return limit


def _validate_repo_id(repo_id: str, field_name: str = "target_ref") -> str:
    s = require_non_empty_str(repo_id, field_name, max_len=256)
    if ".." in s or not _SAFE_REPO_ID_RE.match(s):
        raise ContractValidationError(f"Unsafe {field_name}: {s!r}")
    return s


def _normalize_license_id(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return "unknown"
    text = raw.strip().lower()
    if text.startswith("license:"):
        text = text.split(":", 1)[1].strip()
    return text


def _classify_http_failure(provider: str, status_code: int, body: bytes) -> ProviderError:
    snippet = body.decode("utf-8", errors="replace").strip()[:300]
    if status_code in (401, 403):
        return ProviderAuthError(f"{provider} HTTP {status_code} auth/permission error: {snippet}", retryable=False)
    if status_code == 429:
        return ProviderQuotaError(f"{provider} HTTP 429 rate-limit/quota exceeded: {snippet}", retryable=False)
    if 500 <= status_code <= 599:
        return ProviderError(f"{provider} HTTP {status_code} transient server error: {snippet}", retryable=True)
    return ProviderError(f"{provider} HTTP {status_code} request failed: {snippet}", retryable=False)


_MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects that downgrade HTTPS to HTTP or omit a valid host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        safe_new = _validate_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, safe_new)


def _read_bounded_bytes(stream: Any, max_bytes: int, url: str, *, chunk_size: int = 65536) -> bytes:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError(f"max_bytes must be a non-negative int, got {max_bytes!r}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")
    buf = bytearray()
    while True:
        remaining = max_bytes - len(buf) + 1
        chunk = stream.read(min(chunk_size, remaining))
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ProviderError(
                f"HTTP response from {url} exceeded bounded cap of {max_bytes} bytes",
                retryable=False,
            )
    return bytes(buf)


def _default_https_transport(
    url: str,
    headers: Mapping[str, str],
    timeout_s: float,
    *,
    max_bytes: int = _MAX_HTTP_RESPONSE_BYTES,
) -> tuple[int, bytes, Mapping[str, str]]:
    safe_url = _validate_https_url(url)
    req = urllib.request.Request(safe_url, headers=dict(headers), method="GET")
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            body = _read_bounded_bytes(resp, max_bytes, safe_url)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return status, body, resp_headers
    except urllib.error.HTTPError as exc:
        body = _read_bounded_bytes(exc, min(max_bytes, 1024 * 1024), safe_url) if hasattr(exc, "read") else b""
        resp_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return int(exc.code), body, resp_headers
    except ContractValidationError:
        raise
    except urllib.error.URLError as exc:
        raise ProviderUnavailableError(f"Network transport unavailable for {safe_url}: {exc.reason}", retryable=True) from exc


def _materialize_verified_files(
    *,
    provider: str,
    target_ref: str,
    dest_dir: Path,
    files_payload: Mapping[str, bytes],
    expected_sha256_map: Mapping[str, str] | None = None,
) -> ArtifactDownloadRecord:
    """Verify SHA-256 before writing payloads under dest_dir with symlink-safe atomic temp files."""
    import tempfile

    raw_dest = Path(dest_dir)
    if raw_dest.is_symlink():
        raise ContractValidationError(f"Destination directory must not be a symlink: {raw_dest}")
    dest_root = raw_dest.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    normalized_expected: dict[str, str] = {}
    if expected_sha256_map is not None:
        for rel, digest in expected_sha256_map.items():
            safe_rel = validate_safe_relpath(rel).as_posix()
            normalized_expected[safe_rel] = require_sha256(digest, f"expected_sha256[{safe_rel}]")

    # Verify ALL payloads in memory BEFORE committing any file to disk (prevents partial tampered writes, G-07).
    staged: list[tuple[str, bytes, str]] = []
    files_sha256: dict[str, str] = {}
    for rel, raw_bytes in sorted(files_payload.items()):
        safe_rel = validate_safe_relpath(rel).as_posix()
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ContractValidationError(f"Downloaded payload for {safe_rel!r} must be bytes")
        data = bytes(raw_bytes)
        actual_sha = sha256_bytes(data)
        staged.append((safe_rel, data, actual_sha))
        files_sha256[safe_rel] = actual_sha

    verified = False
    if expected_sha256_map is not None:
        missing = sorted(set(normalized_expected.keys()) - set(files_sha256.keys()))
        if missing:
            raise TamperDetectedError(f"{provider} missing expected files for {target_ref}: {missing}")
        for rel, exp_sha in normalized_expected.items():
            act_sha = files_sha256[rel]
            if act_sha != exp_sha:
                raise TamperDetectedError(
                    f"{provider} SHA-256 mismatch for {rel!r}: expected={exp_sha}, actual={act_sha}"
                )
        verified = True

    for safe_rel, data, _ in staged:
        out_path = dest_root / Path(*safe_rel.split("/"))
        cur = dest_root
        for part in safe_rel.split("/")[:-1]:
            cur = cur / part
            if cur.exists() and cur.is_symlink():
                raise ContractValidationError(f"Ancestor symlink rejected: {safe_rel!r}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and out_path.is_symlink():
            raise ContractValidationError(f"Target symlink rejected: {safe_rel!r}")
        resolved_out = out_path.resolve()
        try:
            resolved_out.relative_to(dest_root)
        except ValueError as exc:
            raise ContractValidationError(f"Path escapes destination root: {safe_rel!r}") from exc

        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=".dl_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, out_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    return ArtifactDownloadRecord(
        provider=provider,
        target_ref=target_ref,
        local_dir=str(dest_root),
        files_sha256=dict(sorted(files_sha256.items())),
        verified_against_expected=verified,
    )


def build_governed_dataset_record(
    *,
    provider: str,
    resource_id: str,
    version: str,
    license_id: str,
    files_sha256: Mapping[str, str],
    permitted_usage: Sequence[str] = ("research", "evaluation"),
    attribution: str = "",
    allowed_licenses: frozenset[str] = PERMISSIVE_EXTERNAL_LICENSES,
) -> DatasetGovernanceRecord:
    """Create a validated DatasetGovernanceRecord enforcing permissive SPDX licensing."""
    norm_license = _normalize_license_id(license_id)
    if norm_license not in allowed_licenses:
        raise ContractValidationError(
            f"Disallowed dataset license {license_id!r} for {provider}:{resource_id}; "
            f"permitted={sorted(allowed_licenses)}"
        )
    if not files_sha256:
        raise ContractValidationError("DatasetGovernanceRecord requires at least one materialized SHA-256 digest")
    safe_map: dict[str, str] = {}
    for rel, dig in sorted(files_sha256.items()):
        safe_rel = validate_safe_relpath(rel).as_posix()
        safe_map[safe_rel] = require_sha256(dig, f"files_sha256[{safe_rel}]")
    return DatasetGovernanceRecord(
        provider=provider,
        resource_id=resource_id,
        version=version,
        license_id=norm_license,
        permitted_usage=tuple(permitted_usage),
        file_manifest_sha256=safe_map,
        attribution=attribution,
    )


class HuggingFaceHubAdapter:
    """Read-only Hugging Face Hub connector (EXT-001) implementing ExternalProviderAdapter."""

    provider_name: str = "huggingface"

    def __init__(
        self,
        *,
        transport: HttpTransport | None = None,
        timeout_s: float = 20.0,
        api_base: str = "https://huggingface.co",
        env: Mapping[str, str] | None = None,
        home_dir: Path | None = None,
    ) -> None:
        self._transport = transport or _default_https_transport
        self._timeout_s = float(timeout_s)
        self._api_base = _validate_https_url(api_base).rstrip("/")
        self._env = env
        self._home_dir = home_dir

    def _current_env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def inspect_auth_status(self) -> ProviderAuthStatus:
        env = self._current_env()
        methods: list[str] = []
        if bool(env.get("HF_TOKEN", "").strip()):
            methods.append("env:HF_TOKEN")
        if bool(env.get("HUGGING_FACE_HUB_TOKEN", "").strip()):
            methods.append("env:HUGGING_FACE_HUB_TOKEN")
        home = self._home_dir if self._home_dir is not None else Path.home()
        token_file = home / ".cache" / "huggingface" / "token"
        if token_file.is_file() and not token_file.is_symlink():
            methods.append("file:~/.cache/huggingface/token")
        cli_avail = bool(shutil.which("hf") or shutil.which("huggingface-cli"))
        sdk_avail = importlib.util.find_spec("huggingface_hub") is not None
        configured = len(methods) > 0
        detail = (
            "Hugging Face token presence detected (value never read/logged)."
            if configured
            else "Unauthenticated read-only public Hub access only; no HF token detected."
        )
        return ProviderAuthStatus(
            provider=self.provider_name,
            configured=configured,
            methods_detected=tuple(methods),
            cli_available=cli_avail,
            sdk_available=sdk_avail,
            detail=detail,
        )

    def _get_json(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        qs = f"?{urllib.parse.urlencode(dict(params))}" if params else ""
        url = _validate_https_url(f"{self._api_base}{path}{qs}")
        headers = {"Accept": "application/json", "User-Agent": "amde-aim-ultra/ext-001"}
        status, body, _ = self._transport(url, headers, self._timeout_s)
        if status < 200 or status >= 300:
            raise _classify_http_failure(self.provider_name, status, body)
        return strict_json_loads(body.decode("utf-8"))

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = _validate_query(query)
        lim = _validate_limit(limit)
        raw = self._get_json("/api/datasets", {"search": q, "limit": lim})
        if not isinstance(raw, list):
            raise ProviderError("HuggingFace datasets API returned non-list JSON payload")
        results: list[dict[str, Any]] = []
        for item in raw[:lim]:
            if not isinstance(item, Mapping):
                continue
            tags = [str(t) for t in item.get("tags", []) if isinstance(t, str)]
            lic_tags = [_normalize_license_id(t) for t in tags if t.lower().startswith("license:")]
            license_id = lic_tags[0] if lic_tags else _normalize_license_id(item.get("license"))
            results.append(
                {
                    "provider": self.provider_name,
                    "resource_id": str(item.get("id") or item.get("_id") or ""),
                    "sha": item.get("sha"),
                    "license_id": license_id,
                    "permissive_license": license_id in PERMISSIVE_EXTERNAL_LICENSES,
                    "downloads": int(item.get("downloads", 0) or 0),
                    "gated": bool(item.get("gated", False)),
                }
            )
        return results

    def discover_models(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = _validate_query(query)
        lim = _validate_limit(limit)
        raw = self._get_json("/api/models", {"search": q, "limit": lim})
        if not isinstance(raw, list):
            raise ProviderError("HuggingFace models API returned non-list JSON payload")
        results: list[dict[str, Any]] = []
        for item in raw[:lim]:
            if not isinstance(item, Mapping):
                continue
            tags = [str(t) for t in item.get("tags", []) if isinstance(t, str)]
            lic_tags = [_normalize_license_id(t) for t in tags if t.lower().startswith("license:")]
            license_id = lic_tags[0] if lic_tags else _normalize_license_id(item.get("license"))
            results.append(
                {
                    "provider": self.provider_name,
                    "resource_id": str(item.get("id") or item.get("modelId") or ""),
                    "sha": item.get("sha"),
                    "license_id": license_id,
                    "permissive_license": license_id in PERMISSIVE_EXTERNAL_LICENSES,
                    "downloads": int(item.get("downloads", 0) or 0),
                    "gated": bool(item.get("gated", False)),
                }
            )
        return results

    def get_job_status(self, target_ref: str) -> ProviderJobStatus:
        ref = _validate_repo_id(target_ref, "target_ref")
        return ProviderJobStatus(
            provider=self.provider_name,
            target_ref=ref,
            state="unknown",
            raw_status="registry_only_no_compute_jobs",
            failure_reason="Hugging Face Hub adapter is a read-only artifact/dataset registry.",
        )

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
        filenames: Sequence[str] | None = None,
        revision: str = "main",
        repo_type: str = "datasets",
    ) -> ArtifactDownloadRecord:
        ref = _validate_repo_id(target_ref, "target_ref")
        if repo_type not in ("datasets", "models"):
            raise ContractValidationError(f"Unsupported repo_type: {repo_type!r}")
        rev = require_non_empty_str(revision, "revision", max_len=128)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}", rev) or ".." in rev:
            raise ContractValidationError(f"Unsafe revision: {rev!r}")
        requested = list(filenames) if filenames is not None else list((expected_sha256_map or {}).keys())
        if not requested:
            raise ContractValidationError("HuggingFace download requires explicit filenames or expected_sha256_map")

        payloads: dict[str, bytes] = {}
        prefix = "/datasets/" if repo_type == "datasets" else "/"
        for rel in requested:
            safe_rel = validate_safe_relpath(rel).as_posix()
            url = _validate_https_url(f"{self._api_base}{prefix}{ref}/resolve/{rev}/{safe_rel}")
            status, body, _ = self._transport(url, {"User-Agent": "amde-aim-ultra/ext-001"}, self._timeout_s)
            if status < 200 or status >= 300:
                raise _classify_http_failure(self.provider_name, status, body)
            payloads[safe_rel] = body

        return _materialize_verified_files(
            provider=self.provider_name,
            target_ref=ref,
            dest_dir=dest_dir,
            files_payload=payloads,
            expected_sha256_map=expected_sha256_map,
        )


class OpenMLProviderAdapter:
    """Read-only OpenML dataset & run metadata connector (EXT-001)."""

    provider_name: str = "openml"

    def __init__(
        self,
        *,
        transport: HttpTransport | None = None,
        timeout_s: float = 20.0,
        api_base: str = "https://www.openml.org/api/v1/json",
        env: Mapping[str, str] | None = None,
        home_dir: Path | None = None,
    ) -> None:
        self._transport = transport or _default_https_transport
        self._timeout_s = float(timeout_s)
        self._api_base = _validate_https_url(api_base).rstrip("/")
        self._env = env
        self._home_dir = home_dir

    def _current_env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def inspect_auth_status(self) -> ProviderAuthStatus:
        env = self._current_env()
        methods: list[str] = []
        if bool(env.get("OPENML_API_KEY", "").strip()):
            methods.append("env:OPENML_API_KEY")
        home = self._home_dir if self._home_dir is not None else Path.home()
        cfg = home / ".config" / "openml" / "config"
        if cfg.is_file() and not cfg.is_symlink():
            methods.append("file:~/.config/openml/config")
        sdk_avail = importlib.util.find_spec("openml") is not None
        configured = len(methods) > 0
        return ProviderAuthStatus(
            provider=self.provider_name,
            configured=configured,
            methods_detected=tuple(methods),
            cli_available=False,
            sdk_available=sdk_avail,
            detail=(
                "OpenML API key presence detected (value never read/logged)."
                if configured
                else "Public read-only OpenML metadata access only; no OPENML_API_KEY detected."
            ),
        )

    def _get_json(self, path: str) -> Any:
        url = _validate_https_url(f"{self._api_base}{path}")
        status, body, _ = self._transport(
            url, {"Accept": "application/json", "User-Agent": "amde-aim-ultra/ext-001"}, self._timeout_s
        )
        if status < 200 or status >= 300:
            raise _classify_http_failure(self.provider_name, status, body)
        return strict_json_loads(body.decode("utf-8"))

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = _validate_query(query).lower()
        lim = _validate_limit(limit)
        path = f"/data/list/data_name/{urllib.parse.quote(q, safe='')}/limit/{lim}"
        try:
            raw = self._get_json(path)
        except ProviderError as exc:
            # OpenML returns HTTP 412 with error code 372 when a data_name query matches zero datasets.
            if "HTTP 412" in str(exc) and '"code":"372"' in str(exc).replace(" ", ""):
                return []
            raise
        datasets = raw.get("data", {}).get("dataset", []) if isinstance(raw, Mapping) else []
        if not isinstance(datasets, list):
            raise ProviderError("OpenML data list payload missing data.dataset list")
        results: list[dict[str, Any]] = []
        for item in datasets:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name", ""))
            if q and q not in name.lower():
                continue
            lic = _normalize_license_id(item.get("licence") or item.get("license"))
            results.append(
                {
                    "provider": self.provider_name,
                    "resource_id": f"openml/{item.get('did')}",
                    "did": item.get("did"),
                    "name": name,
                    "version": str(item.get("version", "1")),
                    "status": str(item.get("status", "unknown")),
                    "license_id": lic,
                    "permissive_license": lic in PERMISSIVE_EXTERNAL_LICENSES,
                }
            )
            if len(results) >= lim:
                break
        return results

    def get_job_status(self, target_ref: str) -> ProviderJobStatus:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=64)
        if not re.match(r"^[0-9]{1,12}$", ref):
            raise ContractValidationError(f"OpenML run ID must be numeric, got {ref!r}")
        raw = self._get_json(f"/run/{ref}")
        run_obj = raw.get("run", {}) if isinstance(raw, Mapping) else {}
        if not isinstance(run_obj, Mapping):
            raise ProviderError("OpenML run response missing 'run' object")
        err_msg = str(run_obj.get("error_message") or "")
        state = "error" if err_msg else "complete"
        return ProviderJobStatus(
            provider=self.provider_name,
            target_ref=ref,
            state=state,
            raw_status="error" if err_msg else "recorded",
            failure_reason=err_msg,
        )

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=64)
        if not re.match(r"^[0-9]{1,12}$", ref):
            raise ContractValidationError(f"OpenML dataset/run ID must be numeric, got {ref!r}")
        url = _validate_https_url(f"{self._api_base}/data/{ref}")
        status, body, _ = self._transport(
            url, {"Accept": "application/json", "User-Agent": "amde-aim-ultra/ext-001"}, self._timeout_s
        )
        if status < 200 or status >= 300:
            raise _classify_http_failure(self.provider_name, status, body)
        filename = f"openml_{ref}_metadata.json"
        return _materialize_verified_files(
            provider=self.provider_name,
            target_ref=ref,
            dest_dir=dest_dir,
            files_payload={filename: body},
            expected_sha256_map=expected_sha256_map,
        )


class GitHubProviderAdapter:
    """Read-only GitHub repository discovery & Actions run status connector (EXT-001)."""

    provider_name: str = "github"

    def __init__(
        self,
        *,
        transport: HttpTransport | None = None,
        timeout_s: float = 20.0,
        api_base: str = "https://api.github.com",
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._transport = transport or _default_https_transport
        self._timeout_s = float(timeout_s)
        self._api_base = _validate_https_url(api_base).rstrip("/")
        self._env = env

    def _current_env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def inspect_auth_status(self) -> ProviderAuthStatus:
        env = self._current_env()
        methods: list[str] = []
        if bool(env.get("GITHUB_TOKEN", "").strip()):
            methods.append("env:GITHUB_TOKEN")
        if bool(env.get("GH_TOKEN", "").strip()):
            methods.append("env:GH_TOKEN")
        cli_avail = shutil.which("gh") is not None
        sdk_avail = importlib.util.find_spec("github") is not None
        configured = len(methods) > 0
        return ProviderAuthStatus(
            provider=self.provider_name,
            configured=configured,
            methods_detected=tuple(methods),
            cli_available=cli_avail,
            sdk_available=sdk_avail,
            detail=(
                "GitHub token presence detected (value never read/logged)."
                if configured
                else "Public unauthenticated GitHub REST access only; no GITHUB_TOKEN/GH_TOKEN detected."
            ),
        )

    def _get_json(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        qs = f"?{urllib.parse.urlencode(dict(params))}" if params else ""
        url = _validate_https_url(f"{self._api_base}{path}{qs}")
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "amde-aim-ultra/ext-001",
        }
        status, body, _ = self._transport(url, headers, self._timeout_s)
        if status < 200 or status >= 300:
            raise _classify_http_failure(self.provider_name, status, body)
        return strict_json_loads(body.decode("utf-8"))

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = _validate_query(query)
        lim = _validate_limit(limit)
        raw = self._get_json("/search/repositories", {"q": q, "per_page": lim})
        items = raw.get("items", []) if isinstance(raw, Mapping) else []
        if not isinstance(items, list):
            raise ProviderError("GitHub search API returned invalid items payload")
        results: list[dict[str, Any]] = []
        for item in items[:lim]:
            if not isinstance(item, Mapping):
                continue
            lic_obj = item.get("license")
            spdx = _normalize_license_id(lic_obj.get("spdx_id") if isinstance(lic_obj, Mapping) else None)
            results.append(
                {
                    "provider": self.provider_name,
                    "resource_id": str(item.get("full_name", "")),
                    "default_branch": str(item.get("default_branch", "main")),
                    "license_id": spdx,
                    "permissive_license": spdx in PERMISSIVE_EXTERNAL_LICENSES,
                    "stars": int(item.get("stargazers_count", 0) or 0),
                }
            )
        return results

    def get_job_status(self, target_ref: str) -> ProviderJobStatus:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=256)
        match = _SAFE_GH_RUN_RE.match(ref)
        if not match:
            raise ContractValidationError(
                f"GitHub target_ref must match 'owner/repo/runs/<numeric_id>', got {ref!r}"
            )
        owner, repo, run_id = match.groups()
        raw = self._get_json(f"/repos/{owner}/{repo}/actions/runs/{run_id}")
        if not isinstance(raw, Mapping):
            raise ProviderError("GitHub Actions run API returned non-object payload")
        gh_status = str(raw.get("status", "unknown")).lower()
        conclusion = str(raw.get("conclusion") or "").lower()
        if gh_status in ("queued", "waiting", "requested", "pending"):
            state = "queued"
        elif gh_status == "in_progress":
            state = "running"
        elif gh_status == "completed":
            if conclusion == "success":
                state = "complete"
            elif conclusion == "cancelled":
                state = "cancel_acknowledged"
            else:
                state = "error"
        else:
            state = "unknown"
        return ProviderJobStatus(
            provider=self.provider_name,
            target_ref=ref,
            state=state,
            raw_status=f"{gh_status}:{conclusion}" if conclusion else gh_status,
            failure_reason="" if state != "error" else f"GitHub Actions conclusion={conclusion or 'unknown'}",
        )

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=256)
        match = _SAFE_GH_RUN_RE.match(ref)
        if not match:
            raise ContractValidationError(
                f"GitHub target_ref must match 'owner/repo/runs/<numeric_id>', got {ref!r}"
            )
        owner, repo, run_id = match.groups()
        url = _validate_https_url(f"{self._api_base}/repos/{owner}/{repo}/actions/runs/{run_id}/artifacts")
        status, body, _ = self._transport(
            url,
            {"Accept": "application/vnd.github+json", "User-Agent": "amde-aim-ultra/ext-001"},
            self._timeout_s,
        )
        if status < 200 or status >= 300:
            raise _classify_http_failure(self.provider_name, status, body)
        filename = f"gh_run_{run_id}_artifacts.json"
        return _materialize_verified_files(
            provider=self.provider_name,
            target_ref=ref,
            dest_dir=dest_dir,
            files_payload={filename: body},
            expected_sha256_map=expected_sha256_map,
        )


@dataclass(frozen=True)
class McpServerSpec:
    """Secret-free allowlisted MCP server registration."""

    server_name: str
    allowed_tools: tuple[str, ...]
    read_only: bool = True

    def __post_init__(self) -> None:
        require_non_empty_str(self.server_name, "server_name", max_len=64)
        for tool in self.allowed_tools:
            if not _SAFE_TOOL_NAME_RE.match(tool):
                raise ContractValidationError(f"Unsafe MCP tool name in allowlist: {tool!r}")


class McpProviderAdapter:
    """Advisory, fail-closed MCP connector (EXT-001) with explicit allowlist & mutation guard."""

    provider_name: str = "mcp"

    def __init__(
        self,
        *,
        servers: Sequence[McpServerSpec] = (),
        transport: McpTransport | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self._servers: dict[str, McpServerSpec] = {}
        for spec in servers:
            self._servers[spec.server_name] = spec
        self._transport = transport
        self._timeout_s = float(timeout_s)

    def inspect_auth_status(self) -> ProviderAuthStatus:
        names = tuple(sorted(self._servers.keys()))
        configured = bool(names and self._transport is not None)
        return ProviderAuthStatus(
            provider=self.provider_name,
            configured=configured,
            methods_detected=tuple(f"mcp_server:{n}" for n in names),
            cli_available=False,
            sdk_available=importlib.util.find_spec("mcp") is not None,
            detail=(
                f"{len(names)} allowlisted MCP server(s) registered (read-only default, advisory only)."
                if configured
                else "No active MCP transport/servers configured."
            ),
        )

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        allow_mutation: bool = False,
    ) -> dict[str, Any]:
        if server_name not in self._servers:
            raise ContractValidationError(f"MCP server not in allowlist: {server_name!r}")
        spec = self._servers[server_name]
        if tool_name not in spec.allowed_tools:
            raise ContractValidationError(f"MCP tool {tool_name!r} not in allowlist for server {server_name!r}")
        tokens = [
            tok.lower()
            for tok in re.split(r"[:._/\-\s]+|(?<=[a-z0-9])(?=[A-Z])", tool_name)
            if tok
        ]
        mutating_verbs = set(_MUTATING_TOOL_PREFIXES) | {
            "write", "push", "delete", "del", "rm", "remove", "put", "post", "patch",
            "drop", "truncate", "set", "edit", "modify", "update", "save", "upload",
            "send", "submit", "install", "apply", "reset", "create", "exec", "run",
            "kill", "cancel", "merge", "deploy", "publish",
        }
        looks_mutating = any(tok in mutating_verbs for tok in tokens) or any(
            tool_name.lower().startswith(prefix) for prefix in _MUTATING_TOOL_PREFIXES
        )
        if looks_mutating and (spec.read_only or not allow_mutation):
            raise ProviderApprovalRequiredError(
                f"MCP tool {server_name}:{tool_name} is blocked: mutating calls require read_only=False and allow_mutation=True."
            )
        if self._transport is None:
            raise ProviderUnavailableError(f"No MCP transport attached for server {server_name!r}")
        raw = self._transport(server_name, tool_name, dict(arguments or {}), self._timeout_s)
        if not isinstance(raw, Mapping):
            raise ProviderError("MCP transport returned non-mapping response")
        return {
            "provider": self.provider_name,
            "server": server_name,
            "tool": tool_name,
            "advisory_only": True,
            "result": dict(raw),
        }

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        q = _validate_query(query)
        lim = _validate_limit(limit)
        if self._transport is None or not self._servers:
            raise ProviderUnavailableError("No MCP server/transport configured for dataset discovery")
        first_server = sorted(self._servers.keys())[0]
        resp = self.call_tool(first_server, "discover_datasets", {"query": q, "limit": lim})
        items = resp["result"].get("datasets", [])
        if not isinstance(items, list):
            raise ProviderError("MCP discover_datasets response missing 'datasets' list")
        return [dict(x) for x in items[:lim] if isinstance(x, Mapping)]

    def get_job_status(self, target_ref: str) -> ProviderJobStatus:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=256)
        if self._transport is None or not self._servers:
            raise ProviderUnavailableError("No MCP server/transport configured for job status")
        first_server = sorted(self._servers.keys())[0]
        resp = self.call_tool(first_server, "get_job_status", {"target_ref": ref})
        res = resp["result"]
        return ProviderJobStatus(
            provider=self.provider_name,
            target_ref=ref,
            state=str(res.get("state", "unknown")),
            raw_status=str(res.get("raw_status", "unknown")),
            failure_reason=str(res.get("failure_reason", "")),
        )

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord:
        ref = require_non_empty_str(target_ref, "target_ref", max_len=256)
        if self._transport is None or not self._servers:
            raise ProviderUnavailableError("No MCP server/transport configured for artifact download")
        first_server = sorted(self._servers.keys())[0]
        resp = self.call_tool(first_server, "fetch_job_outputs", {"target_ref": ref})
        raw_files = resp["result"].get("files", {})
        if not isinstance(raw_files, Mapping) or not raw_files:
            raise ProviderError("MCP fetch_job_outputs response missing non-empty 'files' mapping")
        payloads: dict[str, bytes] = {}
        for rel, content in raw_files.items():
            if isinstance(content, bytes):
                payloads[str(rel)] = content
            elif isinstance(content, str):
                payloads[str(rel)] = content.encode("utf-8")
            else:
                raise ContractValidationError(f"Unsupported MCP file payload type for {rel!r}")
        return _materialize_verified_files(
            provider=self.provider_name,
            target_ref=ref,
            dest_dir=dest_dir,
            files_payload=payloads,
            expected_sha256_map=expected_sha256_map,
        )


class ExternalProviderRegistry:
    """Canonical single registry for all ExternalProviderAdapter implementations."""

    def __init__(self) -> None:
        self._adapters: dict[str, ExternalProviderAdapter] = {}

    def register(self, adapter: ExternalProviderAdapter) -> None:
        name = require_non_empty_str(getattr(adapter, "provider_name", ""), "provider_name", max_len=64).lower()
        self._adapters[name] = adapter

    def get(self, provider_name: str) -> ExternalProviderAdapter:
        key = require_non_empty_str(provider_name, "provider_name", max_len=64).lower()
        if key not in self._adapters:
            raise ProviderUnavailableError(f"External provider not registered: {key!r}")
        return self._adapters[key]

    def list_providers(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters.keys()))

    def inspect_all_auth_status(self) -> dict[str, dict[str, Any]]:
        return {
            name: self._adapters[name].inspect_auth_status().to_dict()
            for name in self.list_providers()
        }


def create_default_provider_registry() -> ExternalProviderRegistry:
    """Create the canonical AIM ULTRA registry covering Kaggle, HF, OpenML, GitHub, and MCP."""
    reg = ExternalProviderRegistry()
    reg.register(KaggleProviderAdapter())
    reg.register(HuggingFaceHubAdapter())
    reg.register(OpenMLProviderAdapter())
    reg.register(GitHubProviderAdapter())
    reg.register(McpProviderAdapter())
    return reg


__all__ = [
    "ExternalProviderRegistry",
    "GitHubProviderAdapter",
    "HttpTransport",
    "HuggingFaceHubAdapter",
    "McpProviderAdapter",
    "McpServerSpec",
    "McpTransport",
    "OpenMLProviderAdapter",
    "PERMISSIVE_EXTERNAL_LICENSES",
    "build_governed_dataset_record",
    "create_default_provider_registry",
]
