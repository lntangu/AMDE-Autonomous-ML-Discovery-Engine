"""AGKTI Engineering Knowledge Package reader & cryptographic verifier."""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import stat
from typing import Any

from amde_v75.core import SecurityBoundaryError, ValidationError, strict_json_loads

_MAX_AGKTI_FILE_BYTES = 16 * 1024 * 1024


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_regular_bounded(path: Path, max_bytes: int = _MAX_AGKTI_FILE_BYTES) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ELOOP:
            raise SecurityBoundaryError(f"AGKTI symlink rejected: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SecurityBoundaryError(f"AGKTI non-regular file rejected: {path}")
        if st.st_size > max_bytes:
            raise SecurityBoundaryError(f"AGKTI artifact exceeds {max_bytes} byte cap: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SecurityBoundaryError(f"AGKTI artifact exceeds {max_bytes} byte cap: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _validate_manifest_relpath(root_resolved: Path, raw_dir: Path, fname: str) -> Path:
    if not isinstance(fname, str) or not fname or "\x00" in fname or "\n" in fname or "\r" in fname or ":" in fname:
        raise SecurityBoundaryError(f"Invalid AGKTI manifest path rejected: {fname!r}")
    if fname.startswith(("/", "\\")) or "\\" in fname:
        raise SecurityBoundaryError(f"Absolute/backslash AGKTI manifest path rejected: {fname!r}")
    rel = Path(fname)
    if rel.is_absolute() or any(part in ("..", ".", "") for part in rel.parts):
        raise SecurityBoundaryError(f"Traversal AGKTI manifest path rejected: {fname!r}")
    cur = raw_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise SecurityBoundaryError(f"Symlink component rejected in AGKTI path: {fname!r}")
    resolved = cur.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise SecurityBoundaryError(f"AGKTI path escape rejected: {fname!r}")
    return cur


class AgktiKnowledgeClient:
    """Read-only client consuming a verified `agkti-eng-pkg/1.x` bundle."""

    def __init__(self, package_dir: str | Path) -> None:
        self.package_dir = Path(package_dir)
        self._verified_files: dict[str, bytes] = {}
        self.manifest = self.verify()

    def verify(self) -> dict[str, Any]:
        if self.package_dir.is_symlink():
            raise SecurityBoundaryError(f"AGKTI package_dir symlink rejected: {self.package_dir}")
        root_resolved = self.package_dir.resolve()
        mp = self.package_dir / "manifest.json"
        if mp.is_symlink():
            raise SecurityBoundaryError(f"AGKTI manifest symlink rejected: {mp}")
        if not mp.is_file():
            raise FileNotFoundError(f"AGKTI manifest not found: {mp}")
        try:
            manifest = strict_json_loads(_read_regular_bounded(mp).decode("utf-8"))
        except ValidationError as exc:
            raise SecurityBoundaryError(f"Invalid AGKTI manifest JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise SecurityBoundaryError("AGKTI manifest must be a JSON object")
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise SecurityBoundaryError("AGKTI manifest 'files' must be an object")
        verified: dict[str, bytes] = {}
        for fname, meta in sorted(files.items()):
            if not isinstance(meta, dict) or "sha256" not in meta or "bytes" not in meta:
                raise SecurityBoundaryError(f"Invalid AGKTI manifest entry: {fname!r}")
            exp_bytes = meta["bytes"]
            if isinstance(exp_bytes, bool) or not isinstance(exp_bytes, int) or exp_bytes < 0 or exp_bytes > _MAX_AGKTI_FILE_BYTES:
                raise SecurityBoundaryError(f"Invalid AGKTI artifact byte size for {fname!r}: {exp_bytes!r}")
            fp = _validate_manifest_relpath(root_resolved, self.package_dir, fname)
            if not fp.is_file():
                raise SecurityBoundaryError(f"Missing AGKTI artifact: {fname}")
            blob = _read_regular_bounded(fp, max_bytes=exp_bytes)
            if _sha256_bytes(blob) != meta["sha256"] or len(blob) != exp_bytes:
                raise SecurityBoundaryError(f"AGKTI artifact tampered: {fname}")
            verified[fname] = blob
        digest = _sha256_bytes("\n".join(f"{k}:{files[k]['sha256']}" for k in sorted(files)).encode("utf-8"))
        if digest != manifest.get("package_sha256"):
            raise SecurityBoundaryError("AGKTI package_sha256 mismatch")
        self._verified_files = verified
        return manifest

    def _get_verified_bytes(self, fname: str) -> bytes:
        if fname not in self._verified_files:
            raise SecurityBoundaryError(f"AGKTI artifact not present in verified manifest: {fname!r}")
        return self._verified_files[fname]

    def list_rules(self, *, enforcement_kind: str | None = None) -> list[dict[str, Any]]:
        data = strict_json_loads(self._get_verified_bytes("prevention_rules.json").decode("utf-8"))
        rules = list(data.get("rules", []))
        if enforcement_kind:
            rules = [r for r in rules if r.get("enforcement_kind") == enforcement_kind]
        return rules

    def list_refuted_findings(self) -> list[dict[str, Any]]:
        out = []
        for line in self._get_verified_bytes("findings.jsonl").decode("utf-8").splitlines():
            if not line.strip():
                continue
            obj = strict_json_loads(line)
            if obj.get("status") == "REJECTED":
                out.append(obj)
        return out

    def query_failure_modes(self, keyword: str) -> list[dict[str, Any]]:
        kw = keyword.lower()
        data = strict_json_loads(self._get_verified_bytes("known_failure_modes.json").decode("utf-8"))
        return [
            fm for fm in data.get("failure_modes", [])
            if kw in (fm.get("title", "") + " " + fm.get("failure_mechanism", "")).lower()
        ]
