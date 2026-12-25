"""AGKTI Engineering Knowledge Package reader & cryptographic verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from amde_v75.core import SecurityBoundaryError


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class AgktiKnowledgeClient:
    """Read-only client consuming a verified `agkti-eng-pkg/1.x` bundle."""

    def __init__(self, package_dir: str | Path) -> None:
        self.package_dir = Path(package_dir)
        self.manifest = self.verify()

    def verify(self) -> dict[str, Any]:
        mp = self.package_dir / "manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"AGKTI manifest not found: {mp}")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        files = manifest.get("files", {})
        for fname, meta in sorted(files.items()):
            fp = self.package_dir / fname
            if not fp.is_file():
                raise SecurityBoundaryError(f"Missing AGKTI artifact: {fname}")
            blob = fp.read_bytes()
            if _sha256_bytes(blob) != meta["sha256"] or len(blob) != meta["bytes"]:
                raise SecurityBoundaryError(f"AGKTI artifact tampered: {fname}")
        digest = _sha256_bytes("\n".join(f"{k}:{files[k]['sha256']}" for k in sorted(files)).encode("utf-8"))
        if digest != manifest.get("package_sha256"):
            raise SecurityBoundaryError("AGKTI package_sha256 mismatch")
        return manifest

    def list_rules(self, *, enforcement_kind: str | None = None) -> list[dict[str, Any]]:
        data = json.loads((self.package_dir / "prevention_rules.json").read_text(encoding="utf-8"))
        rules = list(data.get("rules", []))
        if enforcement_kind:
            rules = [r for r in rules if r.get("enforcement_kind") == enforcement_kind]
        return rules

    def list_refuted_findings(self) -> list[dict[str, Any]]:
        out = []
        for line in (self.package_dir / "findings.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("status") == "REJECTED":
                out.append(obj)
        return out

    def query_failure_modes(self, keyword: str) -> list[dict[str, Any]]:
        kw = keyword.lower()
        data = json.loads((self.package_dir / "known_failure_modes.json").read_text(encoding="utf-8"))
        return [
            fm for fm in data.get("failure_modes", [])
            if kw in (fm.get("title", "") + " " + fm.get("failure_mechanism", "")).lower()
        ]
