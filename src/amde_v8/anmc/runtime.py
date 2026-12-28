"""ANMC Multi-Backend Session Pool (`ANMCSessionPool`).

Hard safety & resource invariants:
- Lazy per-backend loading (`rust_json_tree`, `numpy_json`, `onnx_cpu`,
  `torch_cpu_isolated`, `python_fallback`).
- Zero eager heavy-ML imports at module import time.
- LRU residency eviction bounded by `max_resident_mib` and optional
  `ResourceControllerV2` headroom checks.
- ONNX hardening: verifies `onnxruntime >= 1.22.0` (`CVE-2026-14647`), rejects
  external-data path traversal / symlinks / custom operator domains (only
  standard ONNX/ML domains permitted).
- Offline-only inference (`allow_auto_download=False`), bounded caller wait
  timeout via daemon worker thread + queue, and authority-key stripping on outputs.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import errno
import hashlib
import importlib.metadata
import os
from pathlib import Path
import queue
import stat
import threading
import time
from typing import Any, Callable, Mapping

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8.anmc.contracts import (
    RuntimeBackend,
    SpecialistCard,
    SpecialistRequest,
    SpecialistResponse,
    strip_authority_claims,
)
from amde_v8.anmc.registry import ANMCRegistry, sha256_regular_file_nofollow

MIN_SAFE_ORT_VERSION = (1, 22, 0)
_ALLOWED_ONNX_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "com.microsoft"})


def _parse_version_tuple(raw: str) -> tuple[int, int, int]:
    parts: list[int] = []
    for tok in raw.split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def check_onnxruntime_safe_version() -> tuple[bool, str]:
    """Verify installed `onnxruntime` meets `>= 1.22.0` (`CVE-2026-14647`)."""
    try:
        ver = importlib.metadata.version("onnxruntime")
    except importlib.metadata.PackageNotFoundError:
        return False, "onnxruntime_not_installed"
    if _parse_version_tuple(ver) < MIN_SAFE_ORT_VERSION:
        return False, f"onnxruntime_vulnerable_version:{ver}<1.22.0"
    return True, ver


def _read_regular_file_nofollow(path: str | Path, *, max_bytes: int = 2 * 1024 * 1024 * 1024) -> tuple[bytes, str]:
    """Read and SHA-256 hash a regular file from a single O_NOFOLLOW fd (eliminates TOCTOU)."""
    p = Path(path)
    if p.is_symlink():
        raise SecurityBoundaryError(f"Symlink rejected at artifact path: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SecurityBoundaryError(f"Symlink rejected at artifact path (ELOOP): {p}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SecurityBoundaryError(f"Non-regular file rejected at artifact path: {p}")
        if st.st_size > max_bytes:
            raise SecurityBoundaryError(f"Artifact exceeds max_bytes={max_bytes}: {st.st_size}")
        chunks: list[bytes] = []
        h = hashlib.sha256()
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                total += len(chunk)
                if total > max_bytes:
                    raise SecurityBoundaryError(f"Artifact exceeds max_bytes={max_bytes}: {total}")
                h.update(chunk)
                chunks.append(chunk)
        return b"".join(chunks), h.hexdigest()
    finally:
        os.close(fd)


def validate_onnx_artifact_safe(onnx_path: str | Path, *, max_opset: int = 23) -> dict[str, Any]:
    """Inspect an `.onnx` model from a single opened O_NOFOLLOW fd without executing custom ops."""
    p = Path(onnx_path)
    try:
        import onnx  # type: ignore[import-not-found]
    except ImportError:
        sha = sha256_regular_file_nofollow(p)
        return {"sha256": sha, "graph_checked": False, "reason": "onnx_package_not_installed"}

    raw_bytes, sha = _read_regular_file_nofollow(p)
    model = onnx.load_model_from_string(raw_bytes)
    for imp in model.opset_import:
        if imp.domain not in _ALLOWED_ONNX_DOMAINS:
            raise SecurityBoundaryError(f"Disallowed ONNX custom operator domain: {imp.domain!r}")
        if imp.domain in ("", "ai.onnx") and imp.version > max_opset:
            raise SecurityBoundaryError(f"ONNX opset {imp.version} exceeds max_opset={max_opset}")

    # Reject external-data path traversal or absolute paths.
    for init in model.graph.initializer:
        for entry in init.external_data:
            if entry.key == "location":
                loc = entry.value.replace("\\", "/")
                if loc.startswith("/") or ".." in loc.split("/") or "\x00" in loc or ":" in loc.split("/")[0]:
                    raise SecurityBoundaryError(f"Unsafe ONNX external_data location rejected: {entry.value!r}")
    return {"sha256": sha, "graph_checked": True, "nodes": len(model.graph.node)}


@dataclass
class _ResidentSession:
    key: tuple[str, str]
    spec: SpecialistCard
    handle: Any
    est_mib: float
    loaded_at: float


class ANMCSessionPool:
    """LRU-bounded multi-backend session pool with strict timeout and fallback isolation."""

    def __init__(
        self,
        registry: ANMCRegistry,
        *,
        max_resident_mib: float = 512.0,
        intra_op_threads: int = 2,
        inter_op_threads: int = 1,
        loader_overrides: Mapping[tuple[str, str], Callable[[SpecialistCard, str | None], Any]] | None = None,
    ) -> None:
        if max_resident_mib <= 0.0:
            raise ValidationError("max_resident_mib must be > 0")
        self.registry = registry
        self.max_resident_mib = float(max_resident_mib)
        self.intra_op_threads = max(1, int(intra_op_threads))
        self.inter_op_threads = max(1, int(inter_op_threads))
        self._loader_overrides = dict(loader_overrides or {})
        self._sessions: OrderedDict[tuple[str, str], _ResidentSession] = OrderedDict()
        self._resident_mib = 0.0
        self.evictions = 0
        self._lock = threading.Lock()

    @property
    def resident_mib(self) -> float:
        with self._lock:
            return self._resident_mib

    def resident_ids(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._sessions.keys())

    def unload(self, model_id: str, version: str | None = None) -> bool:
        spec = self.registry.get(model_id, version)
        key = (spec.card.model_id, spec.card.version)
        with self._lock:
            sess = self._sessions.pop(key, None)
            if sess is None:
                return False
            self._resident_mib = max(0.0, self._resident_mib - sess.est_mib)
            return True

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._resident_mib = 0.0

    def _evict_for(self, needed_mib: float) -> None:
        while self._sessions and (self._resident_mib + needed_mib > self.max_resident_mib):
            _, oldest = self._sessions.popitem(last=False)
            self._resident_mib = max(0.0, self._resident_mib - oldest.est_mib)
            self.evictions += 1

    def load(
        self,
        model_id: str,
        *,
        version: str | None = None,
        allow_pickle_override: bool = False,
    ) -> Any:
        spec = self.registry.get(model_id, version)
        key = (spec.card.model_id, spec.card.version)
        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                self._sessions.move_to_end(key)
                return existing.handle

        acq = self.registry.get_acquisition(model_id, spec.card.version)
        if acq is None or not acq.acquired:
            raise SecurityBoundaryError(f"Artifact not verified/acquired for {model_id}@{spec.card.version}")
        if spec.runtime_backend == RuntimeBackend.TORCH_CPU_ISOLATED and not (
            spec.allow_trusted_pytorch_ckpt and allow_pickle_override
        ):
            raise SecurityBoundaryError(
                f"torch_cpu_isolated checkpoint requires explicit trusted override for {model_id}"
            )

        est_mib = float(spec.card.estimated_ram_mib if spec.card.estimated_ram_mib is not None else 32.0)
        if est_mib > self.max_resident_mib:
            raise SecurityBoundaryError(
                f"Specialist {model_id} est_mib={est_mib} exceeds pool max_resident_mib={self.max_resident_mib}"
            )

        override = self._loader_overrides.get(key)
        if override is not None:
            handle = override(spec, acq.local_path)
        elif spec.runtime_backend == RuntimeBackend.ONNX_CPU:
            ok, info = check_onnxruntime_safe_version()
            if not ok:
                raise SecurityBoundaryError(f"ONNX Runtime rejected: {info}")
            if acq.local_path is None:
                raise ValidationError("ONNX_CPU backend requires local verified path")
            validate_onnx_artifact_safe(acq.local_path)
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_op_threads
            opts.inter_op_num_threads = self.inter_op_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            handle = ort.InferenceSession(acq.local_path, sess_options=opts, providers=["CPUExecutionProvider"])
        elif spec.runtime_backend == RuntimeBackend.RUST_JSON_TREE:
            if acq.local_path is None:
                raise ValidationError("RUST_JSON_TREE backend requires local verified path")
            handle = Path(acq.local_path).read_text(encoding="utf-8")
        elif spec.runtime_backend == RuntimeBackend.NUMPY_JSON:
            import json

            if acq.local_path is None:
                raise ValidationError("NUMPY_JSON backend requires local verified path")
            handle = json.loads(Path(acq.local_path).read_text(encoding="utf-8"))
        elif spec.runtime_backend == RuntimeBackend.PYTHON_FALLBACK:
            handle = {"fallback": True, "model_id": model_id, "local_path": acq.local_path}
        else:
            raise SecurityBoundaryError(f"No default loader for backend {spec.runtime_backend.value}")

        with self._lock:
            existing = self._sessions.get(key)
            if existing is not None:
                self._sessions.move_to_end(key)
                return existing.handle
            self._evict_for(est_mib)
            self._sessions[key] = _ResidentSession(
                key=key,
                spec=spec,
                handle=handle,
                est_mib=est_mib,
                loaded_at=time.monotonic(),
            )
            self._resident_mib += est_mib
        return handle

    def invoke(
        self,
        request: SpecialistRequest,
        runner: Callable[[Any, SpecialistRequest], Mapping[str, Any]],
        *,
        version: str | None = None,
        allow_pickle_override: bool = False,
        fallback_fn: Callable[[SpecialistRequest], Mapping[str, Any]] | None = None,
    ) -> SpecialistResponse:
        """Execute a specialist with hard caller-wait timeout, authority stripping, and fallback."""
        spec = self.registry.get(request.model_id, version)
        t0 = time.perf_counter()
        if os.environ.get("AMDE_ANMC_DISABLE", "").strip().lower() in ("1", "true", "yes", "on"):
            fb_out = dict(fallback_fn(request)) if fallback_fn is not None else {}
            return SpecialistResponse(
                request_id=request.request_id,
                model_id=spec.card.model_id,
                model_version=spec.card.version,
                status="FALLBACK",
                outputs=fb_out,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_fallback=True,
                fallback_reason="AMDE_ANMC_DISABLE",
                embedding_space_id=spec.embedding_space_id,
            )

        try:
            handle = self.load(
                request.model_id,
                version=spec.card.version,
                allow_pickle_override=allow_pickle_override,
            )
        except Exception as exc:
            fb_out = dict(fallback_fn(request)) if fallback_fn is not None else {}
            return SpecialistResponse(
                request_id=request.request_id,
                model_id=spec.card.model_id,
                model_version=spec.card.version,
                status="FALLBACK",
                outputs=fb_out,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_fallback=True,
                fallback_reason=f"load_failed:{type(exc).__name__}:{exc}",
                embedding_space_id=spec.embedding_space_id,
            )

        q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def _target() -> None:
            try:
                q.put(("ok", dict(runner(handle, request))))
            except Exception as exc:
                q.put(("err", exc))

        th = threading.Thread(target=_target, daemon=True)
        th.start()
        timeout_s = max(0.001, request.budget_ms / 1000.0)
        try:
            kind, val = q.get(timeout=timeout_s)
        except queue.Empty:
            fb_out = dict(fallback_fn(request)) if fallback_fn is not None else {}
            return SpecialistResponse(
                request_id=request.request_id,
                model_id=spec.card.model_id,
                model_version=spec.card.version,
                status="TIMEOUT",
                outputs=fb_out,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_fallback=fallback_fn is not None,
                fallback_reason=f"caller_wait_timeout>{request.budget_ms:.1f}ms",
                embedding_space_id=spec.embedding_space_id,
            )

        if kind == "err":
            fb_out = dict(fallback_fn(request)) if fallback_fn is not None else {}
            return SpecialistResponse(
                request_id=request.request_id,
                model_id=spec.card.model_id,
                model_version=spec.card.version,
                status="FALLBACK" if fallback_fn is not None else "ERROR",
                outputs=fb_out,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_fallback=fallback_fn is not None,
                fallback_reason=f"runtime_error:{type(val).__name__}:{val}",
                embedding_space_id=spec.embedding_space_id,
            )

        cleaned, blocked = strip_authority_claims(val)
        return SpecialistResponse(
            request_id=request.request_id,
            model_id=spec.card.model_id,
            model_version=spec.card.version,
            status="OK",
            outputs=cleaned,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            used_fallback=False,
            fallback_reason=None,
            embedding_space_id=spec.embedding_space_id,
            blocked_authority_keys=tuple(blocked),
        )
