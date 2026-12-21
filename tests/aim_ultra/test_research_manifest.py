"""Tests for M0.1 dual-domain research manifest integrity (live repo + adversarial fixtures)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "aim_ultra" / "verify_research_manifest.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("verify_research_manifest", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_research_manifest"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _init_fixture_repo(tmp_path: Path, mod):
    """Build a minimal git repo with a release manifest, research manifest, and policy."""
    rel_bytes = b"release content\n"
    res_bytes = b"research content\n"
    (tmp_path / "rel.txt").write_bytes(rel_bytes)
    (tmp_path / "res.txt").write_bytes(res_bytes)
    rel_line = (f"{_sha(rel_bytes)}  rel.txt\n").encode("utf-8")
    (tmp_path / "SHA256SUMS.txt").write_bytes(rel_line)
    rel_sha = _sha(rel_line)

    policy_dir = tmp_path / "manifests" / "research"
    policy_dir.mkdir(parents=True)
    policy = {
        "schema_version": "1.0.0",
        "release_manifest": "SHA256SUMS.txt",
        "release_manifest_sha256": rel_sha,
        "release_manifest_entry_count": 1,
        "research_manifest": "manifests/research/SHA256SUMS_AIM_ULTRA.txt",
        "permitted_self_referential_exclusions": [
            "SHA256SUMS.txt",
            "manifests/research/SHA256SUMS_AIM_ULTRA.txt",
        ],
    }
    policy_bytes = (json.dumps(policy, indent=2) + "\n").encode("utf-8")
    (policy_dir / "RESEARCH_MANIFEST_POLICY.json").write_bytes(policy_bytes)

    res_lines = [
        f"{_sha(policy_bytes)}  manifests/research/RESEARCH_MANIFEST_POLICY.json",
        f"{_sha(res_bytes)}  res.txt",
    ]
    (policy_dir / "SHA256SUMS_AIM_ULTRA.txt").write_bytes(("\n".join(sorted(res_lines, key=lambda s: s.split("  ", 1)[1])) + "\n").encode("utf-8"))

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, env=env, check=True)
    return env


def test_fixture_valid_dual_domain_passes(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is True, rep
    assert rep["release_entry_count"] == 1
    assert rep["research_entry_count"] == 2
    assert rep["overlap_count"] == 0
    assert rep["missing_from_union_count"] == 0
    assert rep["extra_in_union_count"] == 0


def test_fixture_tampered_release_manifest_fails(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    p = tmp_path / "SHA256SUMS.txt"
    p.write_bytes(p.read_bytes() + b"\n")
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert any("release_manifest_sha256 mismatch" in e for e in rep["errors"])


def test_fixture_tampered_research_file_fails(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    (tmp_path / "res.txt").write_bytes(b"TAMPERED!\n")
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert any("sha256 mismatch: res.txt" in e for e in rep["errors"])


def test_fixture_missing_research_file_fails(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    (tmp_path / "res.txt").unlink()
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert any("missing on disk: res.txt" in e for e in rep["errors"])


def test_fixture_newly_tracked_uncovered_file_fails(tmp_path: Path) -> None:
    mod = _load_mod()
    env = _init_fixture_repo(tmp_path, mod)
    (tmp_path / "extra.py").write_bytes(b"x = 1\n")
    subprocess.run(["git", "add", "extra.py"], cwd=tmp_path, env=env, check=True)
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert rep["missing_from_union_count"] == 1
    assert any("extra.py" in e for e in rep["errors"])


def test_fixture_duplicate_entry_and_overlap_fail(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    rm = tmp_path / "manifests" / "research" / "SHA256SUMS_AIM_ULTRA.txt"
    orig = rm.read_text(encoding="utf-8")
    # Overlap with release entry rel.txt
    rel_hash = _sha(b"release content\n")
    rm.write_text(orig + f"{rel_hash}  rel.txt\n", encoding="utf-8")
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert rep["overlap_count"] == 1

    # Duplicate entry inside research manifest
    first_line = orig.splitlines()[0]
    rm.write_text(orig + first_line + "\n", encoding="utf-8")
    rep2 = mod.verify_research_manifest(root=tmp_path)
    assert rep2["passed"] is False
    assert any("duplicate entry" in e for e in rep2["errors"])


def test_fixture_malformed_and_traversal_entries_fail(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    rm = tmp_path / "manifests" / "research" / "SHA256SUMS_AIM_ULTRA.txt"
    rm.write_text(
        f"NOT_A_HASH  res.txt\n"
        f"{_sha(b'x')}  ../escape.txt\n"
        f"{_sha(b'x')}  a:ads.txt\n"
        f"{_sha(b'x')}  CON.txt\n"
        f"malformed_no_double_space\n",
        encoding="utf-8",
    )
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert rep["error_count"] >= 5


def test_fixture_symlink_rejected(tmp_path: Path) -> None:
    mod = _load_mod()
    _init_fixture_repo(tmp_path, mod)
    target = tmp_path / "res.txt"
    link = tmp_path / "res_link.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("BLOCKED_PLATFORM: OS symlink privilege unavailable")
    rm = tmp_path / "manifests" / "research" / "SHA256SUMS_AIM_ULTRA.txt"
    res_hash = _sha(b"research content\n")
    rm.write_text(
        rm.read_text(encoding="utf-8") + f"{res_hash}  res_link.txt\n",
        encoding="utf-8",
    )
    rep = mod.verify_research_manifest(root=tmp_path)
    assert rep["passed"] is False
    assert any("symlink" in e for e in rep["errors"])


def test_live_repository_dual_domain_manifest_passes() -> None:
    mod = _load_mod()
    rep = mod.verify_research_manifest(root=REPO_ROOT, verify_release_entries=True)
    assert rep["passed"] is True, json.dumps(rep, indent=2)
    assert rep["release_manifest_sha256_actual"] == "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986"
    assert rep["release_entry_count"] == 1274
    assert rep["release_checked_count"] == 1274
    assert rep["overlap_count"] == 0
    assert rep["missing_from_union_count"] == 0
    assert rep["extra_in_union_count"] == 0
