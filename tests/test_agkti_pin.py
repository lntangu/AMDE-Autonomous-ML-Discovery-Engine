"""Verify V8 uses the exact hash-pinned vendored AGKTI knowledge package (zero /tmp dependency)."""

from __future__ import annotations

import json
from pathlib import Path

from amde_v75.knowledge import AgktiKnowledgeClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_vendored_agkti_package_matches_exact_pin() -> None:
    pin = json.loads((REPO_ROOT / "vendor" / "AGKTI_PIN.json").read_text(encoding="utf-8"))
    pkg_dir = REPO_ROOT / pin["vendored_path"]
    client = AgktiKnowledgeClient(pkg_dir)
    assert client.manifest["schema_version"] == pin["schema_version"]
    assert client.manifest["agkti_commit"] == pin["agkti_commit"]
    assert client.manifest["agkti_source_dirty"] is False
    assert client.manifest["package_sha256"] == pin["package_sha256"]
    assert len(client.list_rules()) == pin["prevention_rules_count"]
    pr29 = [r for r in client.list_rules() if r["id"] == "PR-029"]
    assert len(pr29) == 1
    assert pr29[0]["status"] == "ACTIVE"
    assert pr29[0]["evidence_state"] == "VERIFIED"
    assert pr29[0]["probe_id"] == "PROBE-010"
