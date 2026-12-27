"""First-class optional Kaggle Cloud integration adapter (official CLI + optional kagglehub).

Security & honesty guarantees:
- Zero mandatory dependencies (`kaggle` CLI and `kagglehub` are optional runtime integrations).
- Never reads, stores, prints, or forwards secret credential file contents or token strings.
- Uses `shell=False` argument lists with strict slug/flag-injection validation.
- Default kernel bundles enforce `is_private=True` and `enable_internet=False`.
- Mutating operations (`push_kernel`) require explicit `allow_mutation=True`.
- Competition submissions (`submit_competition`) require BOTH `allow_mutation=True` AND
  `explicit_user_approval=True`.
- Keeps each GPU device (`gpu_0`, `gpu_1`) separate — never pools VRAM, disables BF16 on
  Turing `sm_75` (T4), and never reports GPU execution when `device_count == 0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import importlib.util
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

_logger = logging.getLogger(__name__)

from ..contracts import (
    AuthorityRole,
    CanonicalRecord,
    ContractValidationError,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_non_empty_str,
    require_sha256,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    utc_now_iso,
    validate_safe_relpath,
)
from ..failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from ..ledger_wal import WalEventLedger
from .base import (
    ArtifactDownloadRecord,
    ExecutionBackendId,
    ProviderApprovalRequiredError,
    ProviderAuthError,
    ProviderAuthStatus,
    ProviderError,
    ProviderJobStatus,
    ProviderQuotaError,
    ProviderUnavailableError,
)

# Strict allowlist: no leading `-` (prevents CLI flag injection), no `..`, whitespace, or shell chars.
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*$")
_MODEL_INSTANCE_VERSION_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*/[0-9]+$"
)
_ACCELERATOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_CLI_RESULT = tuple[int, str, str]
CommandRunner = Callable[[Sequence[str], float], _CLI_RESULT]


def _default_cli_runner(argv: Sequence[str], timeout_s: float) -> _CLI_RESULT:
    """Invoke official CLI with `shell=False` and bounded timeout."""
    proc = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        shell=False,
    )
    return int(proc.returncode), str(proc.stdout or ""), str(proc.stderr or "")


def _validate_slug(slug: str, field_name: str, *, require_slash: bool = True) -> str:
    s = require_non_empty_str(slug, field_name, max_len=256)
    if ".." in s or not _SLUG_RE.match(s):
        raise ContractValidationError(f"Unsafe Kaggle {field_name}: {s!r}")
    if require_slash and "/" not in s:
        raise ContractValidationError(f"Kaggle {field_name} must be 'owner/slug', got {s!r}")
    return s


def _validate_model_source(model_ref: str) -> str:
    """Validate Kaggle CLI 2.x model_sources entry: owner/model/framework/variation/version."""
    s = require_non_empty_str(model_ref, "model_source", max_len=256)
    if ".." in s or not _MODEL_INSTANCE_VERSION_RE.match(s):
        raise ContractValidationError(
            "Kaggle model_source must be 'owner/model-slug/framework/instance-slug/version-number', "
            f"got {s!r}"
        )
    return s


def _validate_cli_arg_no_flag(value: str, field_name: str, *, max_len: int = 256) -> str:
    s = require_non_empty_str(value, field_name, max_len=max_len)
    if s.startswith("-") or any(ord(ch) < 32 for ch in s):
        raise ContractValidationError(f"Unsafe CLI argument for {field_name}: {s!r}")
    return s


def _classify_cli_failure(returncode: int, stdout: str, stderr: str) -> ProviderError:
    """Map Kaggle CLI errors to typed retryability-aware exceptions (no infinite quota retries)."""
    combined = f"{stdout}\n{stderr}".lower()
    summary = (stderr.strip() or stdout.strip() or f"exit_code={returncode}")[:400]
    if any(tok in combined for tok in ("401", "unauthorized", "credentials", "api token", "kaggle.json", "forbidden", "403")):
        return ProviderAuthError(f"Kaggle auth/permission failure: {summary}", retryable=False)
    if any(tok in combined for tok in ("429", "too many requests", "rate limit", "quota", "limit exceeded", "maximum")):
        return ProviderQuotaError(f"Kaggle quota/rate-limit failure: {summary}", retryable=False)
    if any(tok in combined for tok in ("timeout", "temporarily unavailable", "502", "503", "504", "connection reset")):
        return ProviderError(f"Kaggle transient failure: {summary}", retryable=True)
    return ProviderError(f"Kaggle CLI failure (rc={returncode}): {summary}", retryable=False)


def inspect_gpu_environment_snippet() -> str:
    """Return a standalone Python snippet for Kaggle notebooks to probe separate GPUs honestly."""
    return (
        "import json, os, platform, shutil, subprocess\n"
        "def _probe():\n"
        "    out = {'host_os': platform.platform(), 'python': platform.python_version(), 'gpus': [], 'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES')}\n"
        "    if shutil.which('nvidia-smi'):\n"
        "        p = subprocess.run(['nvidia-smi', '--query-gpu=index,name,compute_cap,memory.total,memory.used,utilization.gpu,driver_version', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=False)\n"
        "        if p.returncode == 0:\n"
        "            for line in p.stdout.splitlines():\n"
        "                parts = [x.strip() for x in line.split(',')]\n"
        "                if len(parts) == 7:\n"
        "                    out['gpus'].append({'index': int(parts[0]), 'name': parts[1], 'compute_cap': parts[2], 'memory_total_mib': float(parts[3]), 'memory_used_mib': float(parts[4]), 'utilization_pct': float(parts[5]), 'driver_version': parts[6]})\n"
        "    print(json.dumps(out, sort_keys=True))\n"
        "_probe()\n"
    )


@dataclass(frozen=True)
class KaggleGpuProbeReport(CanonicalRecord):
    """Per-device GPU probe report (NEVER pools two GPUs into one fictitious device)."""

    device_count: int
    devices: tuple[dict[str, Any], ...]
    accelerator_verified: bool
    execution_backend: ExecutionBackendId
    warnings: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION


def parse_gpu_probe_output(raw_json_text: str) -> KaggleGpuProbeReport:
    """Parse output from `inspect_gpu_environment_snippet()` without pooling VRAM."""
    payload = strict_json_loads(raw_json_text)
    if not isinstance(payload, Mapping):
        raise ContractValidationError("GPU probe output must be a JSON object")
    raw_gpus = payload.get("gpus", [])
    if not isinstance(raw_gpus, list):
        raise ContractValidationError("GPU probe 'gpus' field must be a list")

    parsed_devices: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen: set[int] = set()
    for entry in raw_gpus:
        if not isinstance(entry, Mapping):
            continue
        idx = int(entry["index"])
        if idx in seen:
            raise ContractValidationError(f"Duplicate GPU index {idx} in probe output")
        seen.add(idx)
        cap = str(entry.get("compute_cap", "")).strip()
        # Turing sm_75 (T4) and Pascal sm_61 (P2000) lack native BF16 Tensor Cores.
        allow_bf16 = False
        if cap:
            try:
                major = int(cap.split(".", 1)[0])
                allow_bf16 = major >= 8
            except ValueError:
                allow_bf16 = False
        name = str(entry.get("name", "unknown"))
        if "p2000" in name.lower():
            warnings.append(f"gpu_{idx} ({name}) is NOT a substitute for NVIDIA T4 sm_75 qualification")
        if cap.startswith("7.5"):
            warnings.append(f"gpu_{idx} (sm_75) has no native BF16 Tensor Cores; keep allow_bf16=False")
        parsed_devices.append(
            {
                "device_key": f"gpu_{idx}",
                "device_index": idx,
                "name": name,
                "compute_cap": cap,
                "memory_total_mib": float(entry.get("memory_total_mib", 0.0)),
                "memory_used_mib": float(entry.get("memory_used_mib", 0.0)),
                "utilization_pct": float(entry.get("utilization_pct", 0.0)),
                "driver_version": str(entry.get("driver_version", "")),
                "allow_bf16": allow_bf16,
            }
        )
    parsed_devices.sort(key=lambda d: d["device_index"])
    count = len(parsed_devices)
    return KaggleGpuProbeReport(
        device_count=count,
        devices=tuple(parsed_devices),
        accelerator_verified=count > 0,
        execution_backend=(
            ExecutionBackendId.KAGGLE_CLOUD_GPU if count > 0 else ExecutionBackendId.KAGGLE_CLOUD_CPU
        ),
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class KaggleKernelBundle(CanonicalRecord):
    bundle_dir: str
    kernel_id: str
    code_file: str
    kernel_type: str
    metadata_sha256: str
    files_sha256: dict[str, str]
    bundle_sha256: str
    is_private: bool
    enable_internet: bool
    enable_gpu: bool
    accelerator_id: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    schema_version: str = SCHEMA_VERSION


class KaggleProviderAdapter:
    """Official Kaggle CLI + optional kagglehub adapter with strict safety and provenance."""

    provider_name = "kaggle"

    def __init__(
        self,
        *,
        command_runner: CommandRunner | None = None,
        cli_executable: str | None = None,
        env: Mapping[str, str] | None = None,
        kaggle_config_dir: Path | None = None,
        state_path: Path | None = None,
        ledger: WalEventLedger | None = None,
        failure_atlas: FailureAtlas | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self._runner: CommandRunner = command_runner or _default_cli_runner
        self._cli_override = cli_executable
        self._env = os.environ if env is None else env
        self._config_dir = Path(kaggle_config_dir) if kaggle_config_dir is not None else (Path.home() / ".kaggle")
        self._state_path = Path(state_path) if state_path is not None else None
        self.ledger = ledger
        self.failure_atlas = failure_atlas
        self.timeout_s = max(1.0, float(timeout_s))

    def _resolve_cli(self) -> str:
        if self._cli_override is not None:
            return self._cli_override
        found = shutil.which("kaggle")
        if not found:
            raise ProviderUnavailableError(
                "Official Kaggle CLI ('kaggle') is not installed on PATH. "
                "Install optionally via `pip install kaggle` (not required for core AMDE AIM ULTRA).",
                retryable=False,
            )
        return found

    def _run_cli(self, args: Sequence[str], *, timeout_s: float | None = None) -> tuple[str, str]:
        exe = self._resolve_cli()
        rc, out, err = self._runner([exe, *args], self.timeout_s if timeout_s is None else float(timeout_s))
        if rc != 0:
            exc = _classify_cli_failure(rc, out, err)
            if self.failure_atlas is not None:
                try:
                    self.failure_atlas.record(
                        FailureRecord(
                            failure_id=f"kaggle_cli_{sha256_canonical({'args': list(args), 'rc': rc, 'err': err[:200]})[:16]}",
                            category=(
                                FailureCategory.BLOCKED_PLATFORM
                                if isinstance(exc, (ProviderAuthError, ProviderQuotaError))
                                else FailureCategory.FAILED
                            ),
                            component="providers.kaggle",
                            error_type=type(exc).__name__,
                            summary=str(exc)[:1000],
                        )
                    )
                except Exception as atlas_exc:
                    _logger.warning("Failed to record Kaggle CLI failure in FailureAtlas: %s", atlas_exc)
            raise exc
        return out, err

    def inspect_auth_status(self) -> ProviderAuthStatus:
        """Inspect credential presence ONLY — NEVER reads secret files or logs token values."""
        methods: list[str] = []
        if bool(self._env.get("KAGGLE_API_TOKEN")):
            methods.append("env:KAGGLE_API_TOKEN")
        if bool(self._env.get("KAGGLE_USERNAME")) and bool(self._env.get("KAGGLE_KEY")):
            methods.append("env:KAGGLE_USERNAME+KAGGLE_KEY")
        if (self._config_dir / "access_token").is_file():
            methods.append("file:access_token")
        if (self._config_dir / "kaggle.json").is_file():
            methods.append("file:kaggle.json")
        if (self._config_dir / "credentials.json").is_file():
            methods.append("file:credentials.json")
        cli_ok = (self._cli_override is not None) or bool(shutil.which("kaggle"))
        sdk_ok = bool(importlib.util.find_spec("kagglehub"))
        configured = len(methods) > 0
        detail = (
            "Credentials detected by presence only (contents NOT read)."
            if configured
            else "No Kaggle credentials detected. See docs/aim-ultra/KAGGLE_INTEGRATION_RUNBOOK.md."
        )
        return ProviderAuthStatus(
            provider=self.provider_name,
            configured=configured,
            methods_detected=tuple(methods),
            cli_available=cli_ok,
            sdk_available=sdk_ok,
            detail=detail,
        )

    def discover_datasets(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        import csv
        import io

        from ..contracts import require_int_not_bool

        lim = require_int_not_bool(limit, "limit", min_value=1, max_value=1000)
        q = _validate_cli_arg_no_flag(query, "query", max_len=200)
        out, _ = self._run_cli(["datasets", "list", "-s", q, "--csv"])
        parsed = [row for row in csv.reader(io.StringIO(out)) if any(cell.strip() for cell in row)]
        if len(parsed) <= 1:
            return []
        headers = [h.strip() for h in parsed[0]]
        rows: list[dict[str, Any]] = []
        for cols in parsed[1 : lim + 1]:
            rows.append({headers[i]: (cols[i].strip() if i < len(cols) else "") for i in range(len(headers))})
        return rows

    def list_dataset_files(self, dataset_slug: str) -> list[str]:
        slug = _validate_slug(dataset_slug, "dataset_slug", require_slash=True)
        out, _ = self._run_cli(["datasets", "files", slug, "--csv"])
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return [ln.split(",", 1)[0].strip() for ln in lines[1:] if ln.strip()]

    def build_kernel_bundle(
        self,
        bundle_dir: str | Path,
        *,
        kernel_id: str,
        title: str,
        code_source_path: str | Path,
        kernel_type: str = "notebook",
        language: str = "python",
        dataset_sources: Sequence[str] = (),
        competition_sources: Sequence[str] = (),
        kernel_sources: Sequence[str] = (),
        model_sources: Sequence[str] = (),
        is_private: bool = True,
        enable_gpu: bool = False,
        enable_internet: bool = False,
        accelerator_id: str | None = None,
    ) -> KaggleKernelBundle:
        """Package a reproducible local Kaggle kernel bundle with SHA-256 manifest."""
        kid = _validate_slug(kernel_id, "kernel_id", require_slash=True)
        title_s = require_non_empty_str(title, "title", max_len=128)
        if kernel_type not in ("notebook", "script"):
            raise ContractValidationError(f"kernel_type must be 'notebook' or 'script', got {kernel_type!r}")
        if language not in ("python", "r"):
            raise ContractValidationError(f"Unsupported Kaggle language: {language!r}")
        if accelerator_id is not None and not _ACCELERATOR_RE.match(accelerator_id):
            raise ContractValidationError(f"Unsafe accelerator_id: {accelerator_id!r}")

        src = Path(code_source_path)
        if src.is_symlink() or not src.is_file():
            raise ContractValidationError(f"Code source must be a regular non-symlink file: {src}")
        dest = Path(bundle_dir)
        if dest.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at bundle_dir: {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        code_name = validate_safe_relpath(src.name).as_posix()
        target_code = dest / code_name
        if target_code.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at bundle code file: {target_code}")
        target_code.write_bytes(src.read_bytes())

        ds_clean = [_validate_slug(s, "dataset_source", require_slash=True) for s in dataset_sources]
        comp_clean = [_validate_slug(s, "competition_source", require_slash=False) for s in competition_sources]
        kern_clean = [_validate_slug(s, "kernel_source", require_slash=True) for s in kernel_sources]
        model_clean = [_validate_model_source(s) for s in model_sources]

        metadata: dict[str, Any] = {
            "id": kid,
            "title": title_s,
            "code_file": code_name,
            "language": language,
            "kernel_type": kernel_type,
            "is_private": bool(is_private),
            "enable_gpu": bool(enable_gpu),
            "enable_internet": bool(enable_internet),
            "dataset_sources": ds_clean,
            "competition_sources": comp_clean,
            "kernel_sources": kern_clean,
        }
        if model_clean:
            metadata["model_sources"] = model_clean
        meta_path = dest / "kernel-metadata.json"
        if meta_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at metadata file: {meta_path}")
        meta_text = strict_canonical_json(metadata) + "\n"
        meta_path.write_text(meta_text, encoding="utf-8", newline="\n")

        files_sha = {
            code_name: sha256_file(target_code),
            "kernel-metadata.json": sha256_file(meta_path),
        }
        bundle_sha = sha256_canonical(
            {
                "kernel_id": kid,
                "files_sha256": files_sha,
                "accelerator_id": accelerator_id,
            }
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "kernel_id": kid,
            "accelerator_id": accelerator_id,
            "files_sha256": files_sha,
            "bundle_sha256": bundle_sha,
        }
        (dest / "bundle_manifest.json").write_text(
            strict_canonical_json(manifest) + "\n", encoding="utf-8", newline="\n"
        )
        return KaggleKernelBundle(
            bundle_dir=str(dest),
            kernel_id=kid,
            code_file=code_name,
            kernel_type=kernel_type,
            metadata_sha256=files_sha["kernel-metadata.json"],
            files_sha256=files_sha,
            bundle_sha256=bundle_sha,
            is_private=bool(is_private),
            enable_internet=bool(enable_internet),
            enable_gpu=bool(enable_gpu),
            accelerator_id=accelerator_id,
        )

    def _load_submissions(self) -> dict[str, dict[str, Any]]:
        if self._state_path is None:
            return {}
        if self._state_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at Kaggle state path: {self._state_path}")
        if not self._state_path.exists():
            return {}
        import stat

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(str(self._state_path), flags)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise TamperDetectedError(f"Kaggle state path is not a regular file: {self._state_path}")
            chunks: list[bytes] = []
            while True:
                blk = os.read(fd, 65536)
                if not blk:
                    break
                chunks.append(blk)
            raw_text = b"".join(chunks).decode("utf-8")
        finally:
            os.close(fd)
        data = strict_json_loads(raw_text)
        return dict(data) if isinstance(data, Mapping) else {}

    def _save_submissions(self, state: Mapping[str, Any]) -> None:
        if self._state_path is None:
            return
        if self._state_path.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at Kaggle state path: {self._state_path}")
        import tempfile

        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = strict_canonical_json(dict(state)) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._state_path.name}.", suffix=".tmp", dir=str(self._state_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self._state_path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def _acquire_state_lock(self) -> Any:
        from contextlib import contextmanager

        @contextmanager
        def _lock_ctx() -> Any:
            if self._state_path is None:
                yield
                return
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self._state_path.with_suffix(self._state_path.suffix + ".lock")
            if lock_path.is_symlink():
                raise TamperDetectedError(f"Symlink rejected at Kaggle lock path: {lock_path}")
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(str(lock_path), flags, 0o600)
            try:
                if os.name == "nt":
                    import msvcrt
                    import time as _time

                    os.lseek(fd, 0, os.SEEK_SET)
                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                    deadline = _time.monotonic() + max(30.0, self.timeout_s)
                    while True:
                        os.lseek(fd, 0, os.SEEK_SET)
                        try:
                            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            if _time.monotonic() >= deadline:
                                raise TimeoutError(f"Timed out acquiring Kaggle state lock: {lock_path}") from None
                            _time.sleep(0.05)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

        return _lock_ctx()

    def push_kernel(
        self,
        bundle: KaggleKernelBundle,
        *,
        allow_mutation: bool = False,
        run: bool = True,
        force_resubmit: bool = False,
    ) -> dict[str, Any]:
        """Upload (and optionally execute) a Kaggle kernel — strictly opt-in, locked & staged!"""
        if not allow_mutation:
            raise ProviderApprovalRequiredError(
                "push_kernel mutates your Kaggle account / may consume quota; pass allow_mutation=True explicitly."
            )
        if bundle.accelerator_id is not None and not _ACCELERATOR_RE.match(bundle.accelerator_id):
            raise ContractValidationError(f"Unsafe accelerator_id: {bundle.accelerator_id!r}")

        import hashlib
        import tempfile

        with self._acquire_state_lock():
            subs = self._load_submissions()
            if not force_resubmit and bundle.bundle_sha256 in subs:
                prev = subs[bundle.bundle_sha256]
                return {
                    "status": "DUPLICATE_PREVENTED",
                    "bundle_sha256": bundle.bundle_sha256,
                    "kernel_id": bundle.kernel_id,
                    "previous_submission": prev,
                }
            # Read, hash, and copy verified bytes via O_NOFOLLOW into an immutable temp dir (eliminates TOCTOU, G-16).
            b_dir = Path(bundle.bundle_dir)
            if b_dir.is_symlink() or not b_dir.is_dir():
                raise TamperDetectedError(f"Kaggle bundle directory invalid or symlinked: {b_dir}")
            b_root = b_dir.resolve()
            with tempfile.TemporaryDirectory(prefix="amde_kaggle_stage_") as stage_dir:
                stage_root = Path(stage_dir)
                for rel_name, expected_sha in sorted(bundle.files_sha256.items()):
                    safe_rel = validate_safe_relpath(rel_name)
                    cur_check = b_dir
                    for part in safe_rel.parts:
                        cur_check = cur_check / part
                        if cur_check.is_symlink():
                            raise TamperDetectedError(f"Symlink rejected in Kaggle bundle path: {rel_name}")
                    fpath = cur_check
                    if not fpath.is_file() or not fpath.resolve().is_relative_to(b_root):
                        raise TamperDetectedError(f"Kaggle bundle file missing or escapes bundle_dir: {rel_name}")
                    import stat

                    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                    fd = os.open(str(fpath), flags)
                    try:
                        if not stat.S_ISREG(os.fstat(fd).st_mode):
                            raise TamperDetectedError(f"Kaggle bundle entry is not a regular file: {rel_name}")
                        chunks: list[bytes] = []
                        h = hashlib.sha256()
                        while True:
                            chunk = os.read(fd, 65536)
                            if not chunk:
                                break
                            h.update(chunk)
                            chunks.append(chunk)
                        actual_sha = h.hexdigest()
                        data = b"".join(chunks)
                    finally:
                        os.close(fd)
                    if actual_sha != expected_sha:
                        raise TamperDetectedError(
                            f"Kaggle bundle tampered for {rel_name!r}: expected={expected_sha}, actual={actual_sha}"
                        )
                    dst = stage_root / safe_rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)

                args = ["kernels", "push", "-p", str(stage_root)]
                if not run:
                    args.append("--no-run")
                if bundle.accelerator_id is not None:
                    args.extend(["--accelerator", bundle.accelerator_id])
                out, _ = self._run_cli(args)

            record = {
                "status": "SUBMITTED" if run else "UPLOADED_NO_RUN",
                "kernel_id": bundle.kernel_id,
                "bundle_sha256": bundle.bundle_sha256,
                "accelerator_id": bundle.accelerator_id,
                "run_requested": bool(run),
                "submitted_at": utc_now_iso(),
                "provider_output": out.strip()[:500],
            }
            subs[bundle.bundle_sha256] = record
            self._save_submissions(subs)
            if self.ledger is not None:
                self.ledger.append(
                    "KAGGLE_KERNEL_PUSHED",
                    {
                        "kernel_id": bundle.kernel_id,
                        "bundle_sha256": bundle.bundle_sha256,
                        "run_requested": bool(run),
                        "accelerator_id": bundle.accelerator_id,
                    },
                    actor_role=AuthorityRole.CANDIDATE_RUNNER,
                    event_id=f"kaggle_push:{bundle.bundle_sha256}",
                )
            return record

    def get_job_status(self, target_ref: str) -> ProviderJobStatus:
        kid = _validate_slug(target_ref, "kernel_id", require_slash=True)
        out, _ = self._run_cli(["kernels", "status", kid])
        raw = out.strip()
        low = raw.lower()
        if "complete" in low:
            state = "complete"
        elif "running" in low:
            state = "running"
        elif "queued" in low or "pending" in low:
            state = "queued"
        elif "cancel" in low:
            state = "cancel_acknowledged"
        elif "error" in low or "failed" in low:
            state = "error"
        else:
            state = "unknown"
        return ProviderJobStatus(
            provider=self.provider_name,
            target_ref=kid,
            state=state,
            raw_status=raw[:400],
            failure_reason=(raw[:400] if state == "error" else ""),
        )

    def download_job_outputs(
        self,
        target_ref: str,
        dest_dir: Path,
        *,
        expected_sha256_map: Mapping[str, str] | None = None,
    ) -> ArtifactDownloadRecord:
        kid = _validate_slug(target_ref, "kernel_id", require_slash=True)
        dest = Path(dest_dir)
        if dest.is_symlink():
            raise TamperDetectedError(f"Symlink rejected at output dest_dir: {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        self._run_cli(["kernels", "output", kid, "-p", str(dest)])

        files_sha: dict[str, str] = {}
        for p in sorted(dest.rglob("*")):
            if p.is_symlink():
                raise TamperDetectedError(f"Symlink rejected in downloaded Kaggle output: {p}")
            if p.is_file():
                rel = p.relative_to(dest).as_posix()
                files_sha[rel] = sha256_file(p)

        verified_expected = False
        if expected_sha256_map is not None:
            for rel, exp_sha in sorted(expected_sha256_map.items()):
                exp = require_sha256(exp_sha, f"expected_sha256[{rel}]")
                act = files_sha.get(rel)
                if act != exp:
                    if self.failure_atlas is not None:
                        self.failure_atlas.record(
                            FailureRecord(
                                failure_id=f"kaggle_sha_{sha256_canonical({'kid': kid, 'rel': rel, 'exp': exp})[:16]}",
                                category=FailureCategory.CORRUPT_CACHE,
                                component="providers.kaggle",
                                error_type="TamperDetectedError",
                                summary=f"Downloaded artifact {rel!r} SHA-256 mismatch (expected={exp}, actual={act})",
                            )
                        )
                    raise TamperDetectedError(
                        f"Downloaded Kaggle artifact {rel!r} SHA-256 mismatch: expected={exp} != actual={act}"
                    )
            verified_expected = True

        rec = ArtifactDownloadRecord(
            provider=self.provider_name,
            target_ref=kid,
            local_dir=str(dest),
            files_sha256=files_sha,
            verified_against_expected=verified_expected,
        )
        if self.ledger is not None:
            self.ledger.append(
                "KAGGLE_ARTIFACTS_DOWNLOADED",
                {
                    "kernel_id": kid,
                    "files_sha256": files_sha,
                    "verified_against_expected": verified_expected,
                },
                actor_role=AuthorityRole.CANDIDATE_RUNNER,
            )
        return rec

    def submit_competition(
        self,
        competition_slug: str,
        file_path: Path,
        message: str,
        *,
        allow_mutation: bool = False,
        explicit_user_approval: bool = False,
    ) -> dict[str, Any]:
        """Irreversible competition submission — ALWAYS requires explicit user approval."""
        if not allow_mutation or not explicit_user_approval:
            raise ProviderApprovalRequiredError(
                "Competition submission requires BOTH allow_mutation=True AND explicit_user_approval=True."
            )
        comp = _validate_slug(competition_slug, "competition_slug", require_slash=False)
        msg = _validate_cli_arg_no_flag(message, "message", max_len=256)
        fp = Path(file_path)
        if fp.is_symlink() or not fp.is_file():
            raise ContractValidationError(f"Submission file must be a regular non-symlink file: {fp}")
        fsha = sha256_file(fp)
        out, _ = self._run_cli(["competitions", "submit", "-c", comp, "-f", str(fp), "-m", msg])
        if self.ledger is not None:
            self.ledger.append(
                "KAGGLE_COMPETITION_SUBMITTED",
                {"competition": comp, "file_sha256": fsha, "message": msg},
                actor_role=AuthorityRole.PROMOTION_GATE,
            )
        return {"status": "SUBMITTED", "competition": comp, "file_sha256": fsha, "provider_output": out.strip()[:400]}

    def download_via_kagglehub(
        self,
        resource_kind: str,
        handle: str,
        *,
        path: str | None = None,
        output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Optional lazy kagglehub download for datasets or models (never a hard dependency)."""
        if resource_kind not in ("dataset", "model"):
            raise ContractValidationError(f"resource_kind must be 'dataset' or 'model', got {resource_kind!r}")
        h_clean = _validate_slug(handle, "kagglehub_handle", require_slash=True)
        try:
            kh = importlib.import_module("kagglehub")
        except ImportError as exc:
            raise ProviderUnavailableError(
                "Optional package 'kagglehub' is not installed. Install via `pip install kagglehub` when needed.",
                retryable=False,
            ) from exc
        fn = kh.dataset_download if resource_kind == "dataset" else kh.model_download
        kwargs: dict[str, Any] = {}
        if path is not None:
            kwargs["path"] = validate_safe_relpath(path).as_posix()
        if output_dir is not None:
            kwargs["output_dir"] = str(output_dir)
        local_path = fn(h_clean, **kwargs)
        return {"resource_kind": resource_kind, "handle": h_clean, "local_path": str(local_path)}
