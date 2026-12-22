"""Canonical content-addressed ArtifactStore, EvidenceBundle, and ReplayManifest (C4).

Extracted from deprecated `evidence.py` so active AIM ULTRA subsystems depend strictly
on `contracts.py` + `artifacts.py` + `ledger_wal.py` with zero dependency on legacy
JSONL `AppendOnlyEventLedger`.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Mapping

import numpy as np

from .contracts import (
    BackendRecord,
    CanonicalRecord,
    ReplayOutcome,
    SCHEMA_VERSION,
    TamperDetectedError,
    require_int_not_bool,
    require_non_empty_str,
    require_sha256,
    sha256_bytes,
    sha256_canonical,
    sha256_file,
    strict_canonical_json,
    strict_json_loads,
    validate_safe_relpath,
)


def _atomic_write_bytes(target: Path, data: bytes, staging_dir: Path | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_parent = staging_dir or target.parent
    tmp_parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(tmp_parent), prefix=".tmp_aim_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ArtifactStore:
    """Content-addressed SHA-256 blob storage with atomic writes, crash recovery, and tamper detection."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.blobs_dir = self.root_dir / "blobs"
        self.staging_dir = self.root_dir / "staging"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, sha256: str) -> Path:
        digest = require_sha256(sha256, "artifact_sha256")
        p = self.blobs_dir / digest[:2] / digest
        resolved_root = self.blobs_dir.resolve()
        if p.is_symlink():
            raise TamperDetectedError(f"Symlink detected at blob path: {p}")
        resolved = p.resolve()
        if resolved_root not in resolved.parents:
            raise TamperDetectedError(f"Blob path escaped store root: {p}")
        return p

    def put_bytes(self, data: bytes, *, kind: str = "blob") -> str:
        digest = sha256_bytes(data)
        target = self._blob_path(digest)
        if target.exists():
            actual = sha256_file(target)
            if actual != digest:
                raise TamperDetectedError(f"Existing blob {digest} corrupted on disk (actual={actual})")
            return digest
        _atomic_write_bytes(target, data, staging_dir=self.staging_dir)
        if sha256_file(target) != digest:
            raise TamperDetectedError(f"Post-write SHA-256 mismatch for blob {digest}")
        return digest

    def put_json(self, obj: Any, *, kind: str = "json") -> str:
        raw = (strict_canonical_json(obj) + "\n").encode("utf-8")
        return self.put_bytes(raw, kind=kind)

    def put_named_file(self, rel_path: str, data: bytes) -> str:
        """Write an immutable named artifact safely inside root_dir/named/ with traversal/ADS/symlink guards."""
        safe_rel = validate_safe_relpath(rel_path)
        raw_named_root = self.root_dir / "named"
        if raw_named_root.is_symlink():
            raise TamperDetectedError("Symlink rejected at artifact named/ root")
        named_root = raw_named_root.resolve()
        named_root.mkdir(parents=True, exist_ok=True)
        target = raw_named_root / safe_rel
        # Check every existing ancestor up to root_dir for symlinks BEFORE resolving target.
        cur = target
        raw_root = self.root_dir
        while cur != raw_root and cur != cur.parent:
            if cur.is_symlink():
                raise TamperDetectedError(f"Symlink rejected in artifact path: {cur}")
            cur = cur.parent
        resolved = target.resolve()
        if named_root not in resolved.parents:
            raise TamperDetectedError(f"Artifact path escaped root: {rel_path!r}")
        digest = sha256_bytes(data)
        if target.exists():
            if sha256_file(target) != digest:
                raise TamperDetectedError(f"Refusing to overwrite immutable artifact {rel_path!r} with different bytes")
            return digest
        _atomic_write_bytes(target, data, staging_dir=self.staging_dir)
        return digest

    def get_bytes(self, sha256: str) -> bytes:
        p = self._blob_path(sha256)
        if not p.exists():
            raise TamperDetectedError(f"Artifact blob missing: {sha256}")
        data = p.read_bytes()
        actual = sha256_bytes(data)
        if actual != sha256:
            raise TamperDetectedError(f"Artifact blob tampered: expected={sha256}, actual={actual}")
        return data

    def get_json(self, sha256: str) -> Any:
        return strict_json_loads(self.get_bytes(sha256).decode("utf-8"))

    def has_blob(self, sha256: str) -> bool:
        try:
            return self._blob_path(sha256).exists()
        except Exception:
            return False

    def verify_all(self) -> tuple[bool, list[str]]:
        bad: list[str] = []
        for base in (self.blobs_dir, self.root_dir / "named"):
            if not base.exists() and not base.is_symlink():
                continue
            if base.is_symlink():
                bad.append(f"symlink_root:{base.name}")
                continue
            for p in sorted(base.rglob("*")):
                if p.is_symlink():
                    bad.append(f"symlink:{p.name}")
                    continue
                if p.is_dir():
                    continue
                if base == self.blobs_dir:
                    expected = p.name
                    if len(expected) != 64 or p.parent.name != expected[:2]:
                        bad.append(f"invalid_blob_layout:{p.parent.name}/{expected}")
                        continue
                    actual = sha256_file(p)
                    if actual != expected:
                        bad.append(f"corrupt:{expected}!=actual:{actual}")
        return (len(bad) == 0, bad)

    def recover_staging(self) -> int:
        """Remove orphaned temp staging files left by interrupted writes."""
        removed = 0
        for p in list(self.staging_dir.glob(".tmp_aim_*.part")):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        return removed


@dataclass(frozen=True)
class ReplayManifest(CanonicalRecord):
    """Exact recipe to reproduce and independently verify an execution."""

    bundle_id: str
    kind: str  # discovery_rollout | amf_lifecycle
    program_dict: dict[str, Any]
    task_spec: dict[str, Any]
    backend: BackendRecord
    seed: int
    steps: int
    lr: float
    expected_final_loss: float
    expected_final_x: tuple[float, ...]
    expected_result_sha256: str
    reproduction_command: str
    environment: dict[str, Any]
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class ReplayCheckResult(CanonicalRecord):
    outcome: ReplayOutcome
    bundle_id: str
    reason: str
    bundle_files_verified: bool
    digest_matched: bool
    value_matched: bool
    max_abs_diff: float | None
    actual_final_loss: float | None
    expected_final_loss: float | None
    schema_version: str = SCHEMA_VERSION


def capture_minimal_environment() -> dict[str, Any]:
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "os_name": os.name,
    }


def write_evidence_bundle(
    bundle_dir: str | Path,
    *,
    bundle_id: str,
    manifest: Mapping[str, Any],
    replay_manifest: ReplayManifest | Mapping[str, Any] | None = None,
    extra_files: Mapping[str, bytes] | None = None,
) -> dict[str, Any]:
    """Write immutable SHA-256-sealed evidence bundle directory (atomic per file)."""
    require_non_empty_str(bundle_id, "bundle_id", max_len=128)
    out_dir = Path(bundle_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise TamperDetectedError(f"Evidence bundle directory already non-empty (immutable): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}

    manifest_bytes = (strict_canonical_json(dict(manifest)) + "\n").encode("utf-8")
    _atomic_write_bytes(out_dir / "manifest.json", manifest_bytes)
    checksums["manifest.json"] = sha256_bytes(manifest_bytes)

    if replay_manifest is not None:
        rm_dict = replay_manifest.to_dict() if isinstance(replay_manifest, ReplayManifest) else dict(replay_manifest)
        rm_bytes = (strict_canonical_json(rm_dict) + "\n").encode("utf-8")
        _atomic_write_bytes(out_dir / "replay_manifest.json", rm_bytes)
        checksums["replay_manifest.json"] = sha256_bytes(rm_bytes)

    for rel, raw in sorted((extra_files or {}).items()):
        safe = validate_safe_relpath(rel)
        target = out_dir / safe
        _atomic_write_bytes(target, raw)
        checksums[safe.as_posix()] = sha256_bytes(raw)

    sums_text = "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    _atomic_write_bytes(out_dir / "SHA256SUMS.txt", sums_text.encode("utf-8"))
    bundle_sha = sha256_canonical(checksums)
    return {"bundle_id": bundle_id, "bundle_dir": str(out_dir), "bundle_sha256": bundle_sha, "files": checksums}


def verify_evidence_bundle_files(bundle_dir: str | Path) -> tuple[bool, list[str]]:
    bdir = Path(bundle_dir)
    if bdir.is_symlink() or not bdir.is_dir():
        return False, ["invalid_bundle_dir_or_symlink"]
    sums_file = bdir / "SHA256SUMS.txt"
    if sums_file.is_symlink() or not sums_file.exists():
        return False, ["missing_or_symlink:SHA256SUMS.txt"]
    errors: list[str] = []
    seen: dict[str, str] = {}
    bdir_resolved = bdir.resolve()
    for line in sums_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"malformed_line:{line!r}")
            continue
        expected, rel = parts
        try:
            expected_sha = require_sha256(expected, "bundle_sha256")
            safe = validate_safe_relpath(rel)
        except Exception as exc:
            errors.append(f"unsafe_entry:{exc}")
            continue
        key = safe.as_posix()
        if key in seen:
            errors.append(f"duplicate_entry:{key}")
            continue
        seen[key] = expected_sha
        fp = bdir / safe
        if fp.is_symlink():
            errors.append(f"symlink:{key}")
            continue
        if not fp.exists():
            errors.append(f"missing:{key}")
            continue
        if bdir_resolved not in fp.resolve().parents:
            errors.append(f"escaped_root:{key}")
            continue
        actual = sha256_file(fp)
        if actual != expected_sha:
            errors.append(f"hash_mismatch:{key}")
    if "manifest.json" not in seen:
        errors.append("missing_required_checksum:manifest.json")
    if (bdir / "replay_manifest.json").exists() and "replay_manifest.json" not in seen:
        errors.append("missing_required_checksum:replay_manifest.json")
    # Detect extra unhashed files or symlinks injected into the bundle directory.
    for p in sorted(bdir.rglob("*")):
        rel_p = p.relative_to(bdir).as_posix()
        if p.is_symlink():
            errors.append(f"unexpected_symlink:{rel_p}")
            continue
        if p.is_dir():
            continue
        if rel_p == "SHA256SUMS.txt":
            continue
        if rel_p not in seen:
            errors.append(f"unhashed_extra_file:{rel_p}")
    return (len(errors) == 0, errors)


def replay_and_verify_bundle(bundle_dir: str | Path, *, abs_tol: float = 1e-9) -> ReplayCheckResult:
    """Verify bundle file integrity and deterministically replay recorded AlgIR quadratic rollout."""
    from .ir import AlgIRProgram, OptimizerState, negotiate_backend

    bdir = Path(bundle_dir)
    files_ok, file_errs = verify_evidence_bundle_files(bdir)
    if not files_ok:
        return ReplayCheckResult(
            outcome=ReplayOutcome.DIGEST_MISMATCH,
            bundle_id=bdir.name,
            reason=f"Bundle integrity failed: {'; '.join(file_errs)}",
            bundle_files_verified=False,
            digest_matched=False,
            value_matched=False,
            max_abs_diff=None,
            actual_final_loss=None,
            expected_final_loss=None,
        )
    rm_path = bdir / "replay_manifest.json"
    if not rm_path.exists():
        return ReplayCheckResult(
            outcome=ReplayOutcome.BLOCKED,
            bundle_id=bdir.name,
            reason="replay_manifest.json missing from bundle",
            bundle_files_verified=True,
            digest_matched=False,
            value_matched=False,
            max_abs_diff=None,
            actual_final_loss=None,
            expected_final_loss=None,
        )
    rm = strict_json_loads(rm_path.read_text(encoding="utf-8"))
    try:
        if rm.get("kind") != "discovery_rollout":
            return ReplayCheckResult(
                outcome=ReplayOutcome.BLOCKED,
                bundle_id=str(rm.get("bundle_id", bdir.name)),
                reason=f"Unsupported replay kind: {rm.get('kind')!r}",
                bundle_files_verified=True,
                digest_matched=False,
                value_matched=False,
                max_abs_diff=None,
                actual_final_loss=None,
                expected_final_loss=None,
            )
        prog = AlgIRProgram.from_dict(rm["program_dict"])
        backend_req = str(rm["backend"]["requested_backend"])
        backend_rec, runner = negotiate_backend(backend_req)
        if backend_rec.backend_id != rm["backend"].get("backend_id"):
            return ReplayCheckResult(
                outcome=ReplayOutcome.BLOCKED,
                bundle_id=str(rm["bundle_id"]),
                reason=f"Backend mismatch: recorded={rm['backend'].get('backend_id')!r}, resolved={backend_rec.backend_id!r}",
                bundle_files_verified=True,
                digest_matched=False,
                value_matched=False,
                max_abs_diff=None,
                actual_final_loss=None,
                expected_final_loss=None,
            )
        ts = rm["task_spec"]
        weights = np.asarray(ts["weights"], dtype=np.float64)
        target = np.asarray(ts["target"], dtype=np.float64)
        x0 = np.asarray(ts["x0"], dtype=np.float64)
        if weights.ndim != 1 or target.shape != weights.shape or x0.shape != weights.shape:
            raise ValueError("Invalid task_spec vector shapes")
        steps = require_int_not_bool(rm["steps"], "steps", min_value=1, max_value=2000)
        lr = float(rm["lr"])
        st = OptimizerState.zeros_like(x0)
        for _ in range(steps):
            g = weights * (st.x - target)
            st = runner(prog, st, g, lr)
        d = st.x - target
        actual_loss = float(0.5 * np.sum(weights * d * d))
        expected_loss = float(rm["expected_final_loss"])
        if "expected_final_x" not in rm:
            raise ValueError("replay_manifest missing expected_final_x")
        expected_x = np.asarray(rm["expected_final_x"], dtype=np.float64)
        if expected_x.shape != st.x.shape or not np.isfinite(actual_loss) or not np.isfinite(expected_loss) or not np.all(np.isfinite(expected_x)):
            raise ValueError("Replay shape mismatch or non-finite values")
        diff_loss = abs(actual_loss - expected_loss)
        diff_x = float(np.max(np.abs(st.x - expected_x)))
        if not (np.isfinite(diff_loss) and np.isfinite(diff_x)):
            raise ValueError("Non-finite replay difference")
        max_diff = float(max(diff_loss, diff_x))
        result_digest = sha256_canonical(
            {
                "program_hash": prog.structural_hash(),
                "final_loss": round(actual_loss, 12),
                "final_x": [round(float(v), 12) for v in st.x],
            }
        )
        digest_ok = result_digest == rm["expected_result_sha256"]
        val_ok = max_diff <= abs_tol
        if val_ok and digest_ok:
            outcome = ReplayOutcome.VERIFIED_MATCH
            reason = "Bundle integrity verified and deterministic replay matched expected values and digest"
        elif not val_ok:
            outcome = ReplayOutcome.VALUE_MISMATCH
            reason = f"Replay max_abs_diff={max_diff:.3e} exceeded tol={abs_tol:.3e}"
        else:
            outcome = ReplayOutcome.DIGEST_MISMATCH
            reason = "Replay values within tolerance but result SHA-256 digest differed"
        return ReplayCheckResult(
            outcome=outcome,
            bundle_id=str(rm["bundle_id"]),
            reason=reason,
            bundle_files_verified=True,
            digest_matched=digest_ok,
            value_matched=val_ok,
            max_abs_diff=max_diff,
            actual_final_loss=actual_loss,
            expected_final_loss=expected_loss,
        )
    except Exception as exc:
        return ReplayCheckResult(
            outcome=ReplayOutcome.FAILED,
            bundle_id=str(rm.get("bundle_id", bdir.name)),
            reason=f"Replay execution failed: {type(exc).__name__}: {exc}",
            bundle_files_verified=True,
            digest_matched=False,
            value_matched=False,
            max_abs_diff=None,
            actual_final_loss=None,
            expected_final_loss=None,
        )


__all__ = [
    "ArtifactStore",
    "ReplayCheckResult",
    "ReplayManifest",
    "_atomic_write_bytes",
    "capture_minimal_environment",
    "replay_and_verify_bundle",
    "verify_evidence_bundle_files",
    "write_evidence_bundle",
]
