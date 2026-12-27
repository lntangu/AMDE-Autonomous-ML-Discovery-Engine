"""ANMC Local Registry, Provenance Verification, License Policy & Safe Archive Extraction.

Mirrors AMF `4.0.0` eligibility reason strings and acquisition guards verbatim,
adds ANMC zero-pickle enforcement (`allow_trusted_pytorch_ckpt=False` default),
`O_NOFOLLOW` + regular-file SHA-256 verification, version pinning, instant
rollback, and zip-slip / zip-bomb safe extraction.
"""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any
import zipfile

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8.anmc.contracts import (
    ALLOWED_LIFECYCLE_TRANSITIONS,
    AuthorityRole,
    EligibilityReport,
    EvidencePointer,
    LicensePolicy,
    ModelLifecycleRecord,
    ModelLifecycleState,
    ModelProvenanceKind,
    SpecialistCard,
    WeightAcquisitionRecord,
    require_non_empty_str,
    require_sha256,
)

_PICKLE_SUFFIXES: frozenset[str] = frozenset({".pkl", ".pickle", ".joblib", ".pt", ".pth", ".ckpt", ".bin"})
_SAFE_SUFFIXES: frozenset[str] = frozenset({".json", ".onnx", ".safetensors"})


def sha256_regular_file_nofollow(path: str | Path, *, max_bytes: int = 2 * 1024 * 1024 * 1024) -> str:
    """Hash a regular file safely, rejecting symlinks (`O_NOFOLLOW` / `ELOOP`) and size bombs."""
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
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def safe_extract_zip(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    max_total_bytes: int = 512 * 1024 * 1024,
    max_ratio: float = 20.0,
    max_members: int = 512,
) -> list[Path]:
    """Extract a ZIP archive safely, blocking path traversal, symlinks, and zip bombs."""
    arc = Path(archive_path)
    if arc.is_symlink():
        raise SecurityBoundaryError(f"Symlink rejected at archive path: {arc}")
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total_uncompressed = 0
    with zipfile.ZipFile(arc, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise SecurityBoundaryError(f"Archive member count {len(infos)} exceeds max_members={max_members}")
        for info in infos:
            raw_name = info.filename
            if "\x00" in raw_name or raw_name.startswith("/") or raw_name.startswith("\\") or ":" in raw_name.split("/")[0]:
                raise SecurityBoundaryError(f"Unsafe absolute or drive path in archive: {raw_name!r}")
            posix = PurePosixPath(raw_name.replace("\\", "/"))
            if ".." in posix.parts:
                raise SecurityBoundaryError(f"Path traversal rejected in archive: {raw_name!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise SecurityBoundaryError(f"Symlink entry rejected in archive: {raw_name!r}")
            if info.is_dir():
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > max_total_bytes:
                raise SecurityBoundaryError(f"Archive uncompressed size exceeds {max_total_bytes} bytes")
            if info.compress_size > 0 and (info.file_size / info.compress_size) > max_ratio:
                raise SecurityBoundaryError(
                    f"Archive compression ratio exceeded max_ratio={max_ratio} for {raw_name!r}"
                )
            if info.compress_size == 0 and info.file_size > 0:
                raise SecurityBoundaryError(f"Suspicious zero-compressed non-empty entry: {raw_name!r}")
            target = (dest / Path(*posix.parts)).resolve()
            if not target.is_relative_to(dest):
                raise SecurityBoundaryError(f"Resolved archive target escapes dest_dir: {raw_name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as out:
                written = 0
                for chunk in iter(lambda: src.read(65536), b""):
                    written += len(chunk)
                    if written > info.file_size + 1024:
                        raise SecurityBoundaryError(f"Archive entry expanded beyond declared size: {raw_name!r}")
                    out.write(chunk)
            extracted.append(target)
    return extracted


class ANMCRegistry:
    """In-memory local specialist catalog with AMF-compatible eligibility, pinning & rollback."""

    def __init__(self, *, license_policy: LicensePolicy | None = None) -> None:
        self.license_policy = license_policy or LicensePolicy()
        self._specs: dict[str, dict[str, SpecialistCard]] = {}
        self._pinned: dict[str, str] = {}
        self._pin_history: dict[str, list[str]] = {}
        self._eligibility_cache: dict[tuple[str, str], EligibilityReport] = {}
        self._acquisitions: dict[tuple[str, str], WeightAcquisitionRecord] = {}
        self._states: dict[tuple[str, str], ModelLifecycleState] = {}
        self._lifecycle_log: list[ModelLifecycleRecord] = []

    def register(self, spec: SpecialistCard, *, pin: bool = True, replace: bool = False) -> None:
        mid = spec.card.model_id
        ver = spec.card.version
        versions = self._specs.setdefault(mid, {})
        if ver in versions and not replace:
            raise ValidationError(f"Specialist {mid}@{ver} already registered (use replace=True to override)")
        versions[ver] = spec
        self._states.setdefault((mid, ver), ModelLifecycleState.DISCOVERED)
        if pin or mid not in self._pinned:
            if mid in self._pinned and self._pinned[mid] != ver:
                self._pin_history.setdefault(mid, []).append(self._pinned[mid])
            self._pinned[mid] = ver

    def get(self, model_id: str, version: str | None = None) -> SpecialistCard:
        versions = self._specs.get(model_id)
        if not versions:
            raise KeyError(f"Unknown ANMC specialist: {model_id!r}")
        ver = version or self._pinned.get(model_id)
        if ver not in versions:
            raise KeyError(f"Unknown version {ver!r} for ANMC specialist {model_id!r}")
        return versions[ver]

    def rollback_pin(self, model_id: str) -> str:
        hist = self._pin_history.get(model_id)
        if not hist:
            raise ValidationError(f"No prior pinned version available to roll back for {model_id!r}")
        prev = hist.pop()
        self._pinned[model_id] = prev
        return prev

    def list_specs(self, *, profile: str | None = None) -> list[SpecialistCard]:
        out: list[SpecialistCard] = []
        for mid in sorted(self._specs):
            spec = self.get(mid)
            if profile is None or profile == "full" or spec.required_profile == profile:
                out.append(spec)
        return out

    def check_eligibility(
        self,
        model_id: str,
        *,
        version: str | None = None,
        policy: LicensePolicy | None = None,
    ) -> EligibilityReport:
        spec = self.get(model_id, version)
        card = spec.card
        pol = policy or self.license_policy
        reasons: list[str] = []

        allowed_norm = {lic.strip().lower() for lic in pol.allowed_licenses}
        lic_norm = card.license_id.strip().lower()
        license_ok = lic_norm in allowed_norm
        if not license_ok:
            reasons.append(f"license_denied:{card.license_id}")
        if lic_norm == "internal-synthetic-fixture" and card.provenance_kind != ModelProvenanceKind.FIXTURE_SIMULATED:
            license_ok = False
            reasons.append("fixture_license_not_allowed_for_real_model")

        permitted_norm = {u.strip().lower() for u in card.permitted_usage}
        missing_usage = [u for u in pol.required_usage_tags if u.strip().lower() not in permitted_norm]
        if missing_usage:
            license_ok = False
            reasons.append(f"missing_permitted_usage:{','.join(sorted(missing_usage))}")

        provenance_ok = True
        if pol.require_weight_fingerprint and card.weight_sha256 is None:
            provenance_ok = False
            reasons.append("missing_weight_sha256")
        if pol.require_tokenizer_fingerprint and card.tokenizer_sha256 is None:
            provenance_ok = False
            reasons.append("missing_tokenizer_sha256")

        hardware_ok = pol.required_hardware in card.supported_hardware
        if not hardware_ok:
            reasons.append(f"unsupported_hardware:{pol.required_hardware}")
        if card.estimated_ram_mib is not None and card.estimated_ram_mib > pol.max_estimated_ram_mib:
            hardware_ok = False
            reasons.append(f"estimated_ram_exceeded:{card.estimated_ram_mib}>{pol.max_estimated_ram_mib}")

        cost_ok = True
        if card.provenance_kind == ModelProvenanceKind.REAL_MODEL_REMOTE and not pol.allow_remote_paid_api:
            cost_ok = False
            reasons.append("remote_paid_api_not_authorized")

        report = EligibilityReport(
            model_id=card.model_id,
            eligible=license_ok and provenance_ok and hardware_ok and cost_ok,
            reasons=tuple(reasons),
            license_ok=license_ok,
            provenance_ok=provenance_ok,
            hardware_ok=hardware_ok,
            cost_ok=cost_ok,
            policy_hash=pol.content_hash(),
        )
        if policy is None or pol.content_hash() == self.license_policy.content_hash():
            self._eligibility_cache[(card.model_id, card.version)] = report
        return report

    def verify_and_record_artifact(
        self,
        model_id: str,
        local_path: str | Path | None,
        *,
        version: str | None = None,
        authorized: bool = True,
        mode: str = "local_verified",
        allow_pickle_override: bool = False,
    ) -> WeightAcquisitionRecord:
        """Verify local artifact safety, zero-pickle default, symlink rejection, and SHA-256."""
        spec = self.get(model_id, version)
        card = spec.card
        key = (card.model_id, card.version)
        if not authorized:
            rec = WeightAcquisitionRecord(
                model_id=card.model_id,
                acquired=False,
                local_path=None,
                verified_weight_sha256=None,
                mode="skipped_unauthorized",
                reason="authorization_not_granted",
            )
            self._acquisitions[key] = rec
            return rec

        elig = self._eligibility_cache.get(key)
        if elig is None or not elig.eligible:
            raise SecurityBoundaryError(f"Artifact verification requires eligible cached report for {model_id}@{card.version}")

        if mode == "fixture_materialized" and local_path == "in-memory-fixture":
            if card.provenance_kind != ModelProvenanceKind.FIXTURE_SIMULATED:
                raise SecurityBoundaryError("in-memory-fixture mode allowed only for FIXTURE_SIMULATED cards")
            if card.weight_sha256 is None:
                raise SecurityBoundaryError("Fixture card requires pinned weight_sha256")
            rec = WeightAcquisitionRecord(
                model_id=card.model_id,
                acquired=True,
                local_path="in-memory-fixture",
                verified_weight_sha256=card.weight_sha256,
                mode="fixture_materialized",
                reason="fixture_verified",
            )
            self._acquisitions[key] = rec
            return rec

        if local_path is None:
            raise ValidationError("local_path required for local_verified mode")
        lp = Path(local_path)
        suf = lp.suffix.lower()
        if suf in _PICKLE_SUFFIXES:
            if not (spec.allow_trusted_pytorch_ckpt and allow_pickle_override):
                raise SecurityBoundaryError(
                    f"Pickle/PyTorch checkpoint suffix {suf!r} rejected by zero-pickle policy for {model_id}"
                )
        elif suf not in _SAFE_SUFFIXES:
            raise SecurityBoundaryError(f"Unsupported ANMC artifact suffix {suf!r}; expected {sorted(_SAFE_SUFFIXES)}")

        if card.weight_sha256 is None:
            raise SecurityBoundaryError(f"Pinned weight_sha256 required before loading {model_id}@{card.version}")
        actual = sha256_regular_file_nofollow(lp)
        require_sha256(actual, "actual_weight_sha256")
        if actual != card.weight_sha256:
            raise SecurityBoundaryError(
                f"Weight SHA-256 mismatch for {model_id}@{card.version}: expected {card.weight_sha256}, got {actual}"
            )
        rec = WeightAcquisitionRecord(
            model_id=card.model_id,
            acquired=True,
            local_path=str(lp.resolve()),
            verified_weight_sha256=actual,
            mode="local_verified",
            reason="sha256_and_nofollow_verified",
        )
        self._acquisitions[key] = rec
        return rec

    def get_acquisition(self, model_id: str, version: str | None = None) -> WeightAcquisitionRecord | None:
        spec = self.get(model_id, version)
        return self._acquisitions.get((spec.card.model_id, spec.card.version))

    def transition_state(
        self,
        model_id: str,
        to_state: ModelLifecycleState,
        *,
        actor_role: AuthorityRole,
        reason: str,
        version: str | None = None,
        evidence_pointer: EvidencePointer | None = None,
    ) -> ModelLifecycleRecord:
        spec = self.get(model_id, version)
        require_non_empty_str(reason, "reason", max_len=512)
        key = (spec.card.model_id, spec.card.version)
        cur = self._states.get(key, ModelLifecycleState.DISCOVERED)
        allowed = ALLOWED_LIFECYCLE_TRANSITIONS[cur]
        if to_state not in allowed:
            raise ValidationError(f"Invalid lifecycle transition for {model_id}@{spec.card.version}: {cur.value} -> {to_state.value}")
        if to_state in (ModelLifecycleState.QUALIFIED, ModelLifecycleState.ACTIVE) and actor_role not in (
            AuthorityRole.VERIFIER,
            AuthorityRole.PROMOTION_GATE,
        ):
            raise SecurityBoundaryError(f"Role {actor_role.value} cannot promote model to {to_state.value}")
        self._states[key] = to_state
        rec = ModelLifecycleRecord(
            model_id=spec.card.model_id,
            from_state=cur,
            to_state=to_state,
            actor_role=actor_role,
            reason=reason,
            evidence_pointer=evidence_pointer,
        )
        self._lifecycle_log.append(rec)
        return rec

    def state_of(self, model_id: str, version: str | None = None) -> ModelLifecycleState:
        spec = self.get(model_id, version)
        return self._states.get((spec.card.model_id, spec.card.version), ModelLifecycleState.DISCOVERED)

    def lifecycle_history(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._lifecycle_log]
