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
    """Verify V7.5 dual-anchor provenance passes without weakening strict V7.1.1 detection."""
    v75_path = REPO_ROOT / "scripts" / "aim_ultra" / "verify_v7_5_provenance.py"
    spec = importlib.util.spec_from_file_location("verify_v7_5_provenance", str(v75_path))
    assert spec is not None and spec.loader is not None
    v75_mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_v7_5_provenance"] = v75_mod
    spec.loader.exec_module(v75_mod)

    prov_mode = os.environ.get("PROVENANCE_MODE", "").strip() or os.environ.get("AMDE_PROVENANCE_MODE", "").strip() or "branch"
    kwargs: dict[str, object] = {"root": REPO_ROOT, "mode": prov_mode, "historical_tag": "v7.1.1"}
    if prov_mode == "pr-merge":
        kwargs["base_sha"] = os.environ.get("BASE_SHA") or os.environ.get("AMDE_BASE_SHA", "")
        kwargs["head_sha"] = os.environ.get("HEAD_SHA") or os.environ.get("AMDE_HEAD_SHA", "")
        kwargs["merge_sha"] = os.environ.get("MERGE_SHA") or os.environ.get("AMDE_MERGE_SHA", "")

    v75_rep = v75_mod.verify_v7_5_provenance(**kwargs)
    assert v75_rep["passed"] is True, json.dumps(v75_rep, indent=2)
    assert v75_rep["historical_tag_verified"] is True
    delta_doc = json.loads((REPO_ROOT / "manifests" / "v7.5" / "V7_5_PROVENANCE_DELTA.json").read_text(encoding="utf-8"))
    reloc_doc = json.loads((REPO_ROOT / "manifests" / "v7.5" / "V7_1_1_ROOT_RELOCATIONS.json").read_text(encoding="utf-8"))
    expected_delta_count = int(delta_doc["v7_5_intentional_deltas_count"])
    expected_reloc_count = int(reloc_doc["relocation_count"])
    assert expected_delta_count >= 15
    assert expected_delta_count == len(delta_doc["v7_5_intentional_deltas"])
    assert expected_reloc_count == len(reloc_doc["relocations"]) == 75
    assert v75_rep["v7_1_1_total_entries"] == 1274
    assert v75_rep["v7_1_1_relocated_count"] == expected_reloc_count
    assert v75_rep["v7_1_1_exact_move_count"] == int(reloc_doc["exact_move_count"])
    assert v75_rep["v7_1_1_relocated_with_delta_count"] == int(reloc_doc["relocated_with_delta_count"])
    assert v75_rep["v7_1_1_unchanged_count"] == 1274 - expected_delta_count - expected_reloc_count
    assert len(v75_rep["v7_5_verified_deltas"]) == expected_delta_count
    assert v75_rep["overlap_count"] == 0
    assert v75_rep["missing_count"] == 0
    assert v75_rep["extra_count"] == 0
    assert v75_rep["error_count"] == 0

    mod = _load_mod()
    strict_rep = mod.verify_research_manifest(root=REPO_ROOT, verify_release_entries=True)
    assert strict_rep["passed"] is False
    if prov_mode == "pr-merge":
        assert v75_rep["target_base_manifest_byte_identical"] is True
        assert v75_rep["unauthorized_overlap_count"] == 0
        assert strict_rep["release_manifest_sha256_actual"] == "808a3e841810da0d0fad03c011630713778728925e4ab4c9c6ba4e56b94b9ab0"
    else:
        assert v75_rep["release_manifest_byte_identical"] is True
        assert v75_rep["release_manifest_sha256_actual"] == "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986"
        # Defense-in-depth: strict V7.1.1 release-entry verifier MUST still detect every intentional
        # V7.5/V8.0.x delta AND every RELOCATED_WITH_DELTA link-only edit.
        assert strict_rep["overlap_count"] == 0
        assert strict_rep["missing_from_union_count"] == 0
        assert strict_rep["extra_in_union_count"] == 0
        assert strict_rep["relocated_entry_count"] == expected_reloc_count
        expected_canonical_notebooks = {
            "notebooks/AMDE_Colab_Quickstart.ipynb",
            "notebooks/AMDE_Kaggle_Tabular_Quickstart.ipynb",
            "notebooks/AMDE_Real_World_Demo.ipynb",
        }
        relocated_delta_paths = {
            item["current_path"]
            for item in reloc_doc["relocations"]
            if item["migration_type"] == "RELOCATED_WITH_DELTA"
        }
        assert expected_canonical_notebooks.issubset(set(v75_rep["v7_5_verified_deltas"]))
        assert sorted(
            e.split("release sha256 mismatch: ", 1)[1].split(" ", 1)[0]
            for e in strict_rep["errors"]
            if "release sha256 mismatch: " in e
        ) == sorted((set(v75_rep["v7_5_verified_deltas"]) - expected_canonical_notebooks) | relocated_delta_paths)


def test_cross_os_windows_gitdir_translation_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_mod()
    monkeypatch.setattr(mod.os, "name", "posix")
    # Invalid traversal / missing drive paths must fail closed (return None).
    for bad in ("gitdir: C:/../../etc/passwd\n", "gitdir: /not/windows/path\n", "not a gitdir file\n"):
        (tmp_path / ".git").write_text(bad, encoding="utf-8")
        assert mod._translate_windows_gitdir_for_posix(tmp_path) is None
