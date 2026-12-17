"""Content-addressed artifacts with checksums and a disk budget."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import InfrastructureError
from ..util import atomic_write_bytes, canonical_json, ensure_dir
from .ledger import Ledger

_SAFE_EXTENSION_RE = re.compile(r"^(?:\.[A-Za-z0-9][A-Za-z0-9._-]{0,31})?$")


@dataclass(frozen=True)
class ArtifactRef:
    sha256: str
    relative_path: str
    size_bytes: int
    kind: str
    stored: bool = True
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sha256": self.sha256,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
            "stored": self.stored,
            "reason": self.reason,
        }


class ArtifactStore:
    def __init__(
        self,
        root: Path,
        ledger: Ledger | None = None,
        *,
        run_id: str | None = None,
        max_total_bytes: int = 2 * 1024**3,
        max_artifact_bytes: int = 1 * 1024**2,
    ) -> None:
        self.root = Path(root)
        ensure_dir(self.root)
        self.ledger = ledger
        self.run_id = run_id
        self.max_total_bytes = int(max_total_bytes)
        self.max_artifact_bytes = int(max_artifact_bytes)

    def _total_bytes(self) -> int:
        total = 0
        for path in self.root.rglob("*"):
            if path.is_symlink() or not path.is_file() or path.name == ".quota":
                continue
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def _resolve_contained_path(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path or "\x00" in relative_path:
            raise InfrastructureError("artifact path must be a non-empty relative path")
        normalized = relative_path.replace("\\", "/")
        rel = Path(normalized)
        if rel.is_absolute() or ".." in rel.parts:
            raise InfrastructureError("artifact path escapes store")
        root_resolved = self.root.resolve()
        candidate = self.root / rel
        if candidate.is_symlink():
            raise InfrastructureError("artifact path must not be a symlink")
        target = candidate.resolve()
        try:
            rel_resolved = target.relative_to(root_resolved)
        except ValueError as exc:
            raise InfrastructureError("artifact path escapes store") from exc
        if not rel_resolved.parts:
            raise InfrastructureError("artifact path must reference a file, not store root")
        return target

    @staticmethod
    def _validate_extension(extension: str) -> str:
        if not isinstance(extension, str) or "\x00" in extension or "/" in extension or "\\" in extension or ".." in extension:
            raise InfrastructureError(f"invalid artifact extension: {extension!r}")
        if not _SAFE_EXTENSION_RE.match(extension):
            raise InfrastructureError(f"invalid artifact extension: {extension!r}")
        return extension

    def put_json(self, value: Any, *, kind: str) -> ArtifactRef:
        data = (canonical_json(value) + "\n").encode("utf-8")
        return self.put_bytes(data, kind=kind, extension=".json")

    def put_bytes(self, data: bytes, *, kind: str, extension: str = ".bin") -> ArtifactRef:
        ext = self._validate_extension(extension)
        sha = hashlib.sha256(data).hexdigest()
        if len(data) > self.max_artifact_bytes:
            return ArtifactRef(
                sha256=sha,
                relative_path="",
                size_bytes=len(data),
                kind=kind,
                stored=False,
                reason=f"artifact exceeds per-file limit ({len(data)} > {self.max_artifact_bytes})",
            )
        current = self._total_bytes()
        if current + len(data) > self.max_total_bytes:
            return ArtifactRef(
                sha256=sha,
                relative_path="",
                size_bytes=len(data),
                kind=kind,
                stored=False,
                reason=f"artifact store quota would be exceeded ({current + len(data)} bytes)",
            )
        shard = sha[:2]
        relative = Path(shard) / f"{sha}{ext}"
        target = self._resolve_contained_path(str(relative).replace("\\", "/"))
        if not target.exists():
            ensure_dir(target.parent)
            atomic_write_bytes(target, data)
        else:
            # Verify an existing artifact rather than silently trusting it.
            if not target.is_file():
                raise InfrastructureError(f"artifact path is not a regular file: {target}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != sha:
                raise InfrastructureError(f"artifact hash mismatch for {target}")
        if self.ledger is not None and self.run_id is not None:
            self.ledger.record_artifact(
                run_id=self.run_id,
                sha256=sha,
                relative_path=str(relative).replace("\\", "/"),
                size_bytes=len(data),
                kind=kind,
            )
        return ArtifactRef(sha, str(relative).replace("\\", "/"), len(data), kind)

    def verify(self, relative_path: str, sha256: str) -> bool:
        try:
            target = self._resolve_contained_path(relative_path)
        except InfrastructureError:
            return False
        if not target.is_file():
            return False
        return hashlib.sha256(target.read_bytes()).hexdigest() == str(sha256).lower()

    def read_bytes(self, relative_path: str, sha256: str | None = None) -> bytes:
        target = self._resolve_contained_path(relative_path)
        if not target.is_file():
            raise InfrastructureError(f"artifact not found: {relative_path}")
        data = target.read_bytes()
        if sha256 is not None and hashlib.sha256(data).hexdigest() != str(sha256).lower():
            raise InfrastructureError(f"artifact checksum mismatch: {relative_path}")
        return data

    def read_json(self, relative_path: str, sha256: str | None = None) -> Any:
        data = self.read_bytes(relative_path, sha256=sha256)
        return json.loads(data.decode("utf-8"))

    def verify_stored_artifacts(self, expected: dict[str, str] | None = None) -> dict[str, Any]:
        """Verify SHA-256 integrity of artifacts against content-addressed names and optional manifest."""
        checked = 0
        mismatches: list[str] = []
        missing: list[str] = []
        root_resolved = self.root.resolve()
        if expected is not None:
            for rel, digest in expected.items():
                try:
                    target = self._resolve_contained_path(rel)
                except InfrastructureError:
                    mismatches.append(f"{rel}:path_escape")
                    continue
                if not target.is_file():
                    missing.append(rel)
                    continue
                checked += 1
                if hashlib.sha256(target.read_bytes()).hexdigest() != str(digest).lower():
                    mismatches.append(f"{rel}:sha256_mismatch")
        else:
            for path in sorted(self.root.rglob("*")):
                if path.is_symlink() or not path.is_file() or path.name == ".quota":
                    continue
                rel = str(path.resolve().relative_to(root_resolved)).replace("\\", "/")
                stem = path.name.split(".", 1)[0]
                if len(stem) == 64 and all(c in "0123456789abcdef" for c in stem.lower()):
                    checked += 1
                    if hashlib.sha256(path.read_bytes()).hexdigest() != stem.lower():
                        mismatches.append(f"{rel}:content_hash_mismatch")
        return {
            "ok": not mismatches and not missing,
            "checked": checked,
            "mismatches": mismatches,
            "missing": missing,
        }

    def stats(self) -> dict[str, Any]:
        return {"bytes": self._total_bytes(), "root": str(self.root)}

    def free_bytes(self) -> int:
        usage = shutil.disk_usage(self.root)
        return int(usage.free)
