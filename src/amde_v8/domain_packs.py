"""Phase W — AMDE V8 Domain Pack Architecture (implements `amde_v75.extensions.DomainPack`).

Packs are declarative JSON manifests backed by existing V7.5/V8 engines (zero duplicated subsystems,
zero eager heavy-ML imports, fail-closed validation, strict lifecycle transitions).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from amde_v75.core import SecurityBoundaryError, ValidationError

PACK_SCHEMA_VERSION = "amde-domain-pack/1.0.0"
VALID_LIFECYCLE_STATES = frozenset({"DRAFT", "VALIDATED", "VERIFIED", "QUALIFIED", "DEPRECATED", "REJECTED"})
ALLOWED_PACK_TRANSITIONS: dict[str, frozenset[str]] = {
    "DRAFT": frozenset({"VALIDATED", "REJECTED"}),
    "VALIDATED": frozenset({"VERIFIED", "DEPRECATED", "REJECTED"}),
    "VERIFIED": frozenset({"QUALIFIED", "DEPRECATED", "REJECTED"}),
    "QUALIFIED": frozenset({"DEPRECATED"}),
    "DEPRECATED": frozenset(),
    "REJECTED": frozenset(),
}
REQUIRED_MANIFEST_KEYS = (
    "domain_id",
    "schema_version",
    "version",
    "lifecycle_state",
    "title",
    "description",
    "adapter_entrypoint",
    "metrics",
    "constraints",
    "agkti_rules",
    "resource_profile",
    "provenance",
)
DISALLOWED_OPS = frozenset({"l2_norm"})


def default_packs_dir() -> Path:
    return Path(__file__).resolve().parent / "domain_packs"


def validate_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    for k in REQUIRED_MANIFEST_KEYS:
        if k not in manifest:
            errors.append(f"missing_key:{k}")
    if manifest.get("schema_version") != PACK_SCHEMA_VERSION:
        errors.append(f"unsupported_schema_version:{manifest.get('schema_version')!r}")
    state = manifest.get("lifecycle_state")
    if state not in VALID_LIFECYCLE_STATES:
        errors.append(f"invalid_lifecycle_state:{state!r}")
    prov = manifest.get("provenance")
    if not isinstance(prov, Mapping) or not prov.get("source"):
        errors.append("missing_provenance_source")
    rp = manifest.get("resource_profile")
    mt = rp.get("max_threads", 0) if isinstance(rp, Mapping) else 0
    if not isinstance(rp, Mapping) or isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
        errors.append("invalid_resource_profile")
    raw_ops = manifest.get("operators", [])
    if not isinstance(raw_ops, (list, tuple, set)):
        errors.append("invalid_operators_type")
        ops: set[str] = set()
    else:
        ops = set(raw_ops)
    bad_ops = sorted(ops & DISALLOWED_OPS)
    if bad_ops:
        errors.append(f"disallowed_operators_pr012:{bad_ops}")
    ep = str(manifest.get("adapter_entrypoint", ""))
    if ":" not in ep or not ep.startswith(("amde_v75.", "amde_v8.")):
        errors.append(f"untrusted_adapter_entrypoint:{ep!r}")
    if isinstance(rp, Mapping) and rp.get("require_hard_limit") is True:
        errors.append("note:hard_limit_requires_os_backend")
    return {
        "valid": not [e for e in errors if not e.startswith("note:")],
        "domain_id": manifest.get("domain_id"),
        "lifecycle_state": state,
        "errors": errors,
    }


class LoadedDomainPack:
    """Implements `amde_v75.extensions.DomainPack` lazily without importing optional ML backends."""

    def __init__(self, manifest_path: Path) -> None:
        raw_path = Path(manifest_path)
        if raw_path.is_symlink() or raw_path.parent.is_symlink():
            raise SecurityBoundaryError(f"Symlink Domain Pack manifest rejected: {raw_path}")
        if raw_path.is_dir():
            raise SecurityBoundaryError(f"Non-regular Domain Pack manifest rejected: {raw_path}")
        max_bytes = 1024 * 1024
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            fd = os.open(str(raw_path), flags)
        except OSError as exc:
            if getattr(exc, "errno", None) == errno.ELOOP:
                raise SecurityBoundaryError(f"Symlink Domain Pack manifest rejected: {raw_path}") from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise SecurityBoundaryError(f"Non-regular Domain Pack manifest rejected: {raw_path}")
            if st.st_size > max_bytes:
                raise SecurityBoundaryError(f"Domain Pack manifest exceeds 1 MiB cap: {raw_path}")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = os.read(fd, min(65536, max_bytes - total + 1))
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    raise SecurityBoundaryError(f"Domain Pack manifest exceeds 1 MiB cap: {raw_path}")
                chunks.append(buf)
            raw = b"".join(chunks)
        finally:
            os.close(fd)
        self.manifest_path = raw_path.resolve()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        val = validate_manifest(data)
        if not val["valid"]:
            raise ValidationError(f"Invalid Domain Pack {self.manifest_path}: {val['errors']}")
        self._manifest: dict[str, Any] = data
        self.domain_id: str = str(data["domain_id"])
        self.schema_version: str = str(data["schema_version"])

    @property
    def lifecycle_state(self) -> str:
        return str(self._manifest["lifecycle_state"])

    def can_transition_to(self, target_state: str, *, evidence_verified: bool = False) -> bool:
        if target_state not in ALLOWED_PACK_TRANSITIONS[self.lifecycle_state]:
            return False
        if target_state in ("VERIFIED", "QUALIFIED") and not evidence_verified:
            return False
        return True

    def describe(self) -> dict[str, Any]:
        return {
            **self._manifest,
            "manifest_sha256": self.manifest_sha256,
            "manifest_path": str(self.manifest_path),
        }


class DomainPackRegistry:
    """Read-only, isolated registry loading validated manifests without importing pack dependencies."""

    def __init__(self, packs_dir: str | Path | None = None) -> None:
        self.packs_dir = Path(packs_dir).resolve() if packs_dir else default_packs_dir().resolve()
        self._packs: dict[str, LoadedDomainPack] = {}
        if self.packs_dir.is_dir():
            for mf in sorted(self.packs_dir.glob("*/domain_manifest.json")):
                if not mf.resolve().is_relative_to(self.packs_dir):
                    raise SecurityBoundaryError(f"Domain Pack path escape rejected: {mf}")
                pack = LoadedDomainPack(mf)
                if pack.domain_id in self._packs:
                    raise ValidationError(f"Duplicate domain_id: {pack.domain_id!r}")
                self._packs[pack.domain_id] = pack

    def list_packs(self) -> list[dict[str, Any]]:
        return [p.describe() for p in sorted(self._packs.values(), key=lambda x: x.domain_id)]

    def get(self, domain_id: str) -> LoadedDomainPack:
        if domain_id not in self._packs:
            raise ValidationError(f"Unknown Domain Pack: {domain_id!r}")
        return self._packs[domain_id]

    def validate_all(self) -> dict[str, Any]:
        results = [validate_manifest(p._manifest) for p in sorted(self._packs.values(), key=lambda x: x.domain_id)]
        return {"all_valid": all(r["valid"] for r in results), "count": len(results), "results": results}
