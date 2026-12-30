"""Regression & adversarial tests for V7.1.1 historical root-path relocations."""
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


def _load_verifier():
    rm_path = REPO_ROOT / "scripts" / "aim_ultra" / "verify_research_manifest.py"
    v75_path = REPO_ROOT / "scripts" / "aim_ultra" / "verify_v7_5_provenance.py"
    rm_spec = importlib.util.spec_from_file_location("scripts.aim_ultra.verify_research_manifest", str(rm_path))
    assert rm_spec and rm_spec.loader
    rm_mod = importlib.util.module_from_spec(rm_spec)
    sys.modules["scripts.aim_ultra.verify_research_manifest"] = rm_mod
    rm_spec.loader.exec_module(rm_mod)

    v75_spec = importlib.util.spec_from_file_location("verify_v7_5_provenance_reloc", str(v75_path))
    assert v75_spec and v75_spec.loader
    v75_mod = importlib.util.module_from_spec(v75_spec)
    sys.modules["verify_v7_5_provenance_reloc"] = v75_mod
    v75_spec.loader.exec_module(v75_mod)
    return rm_mod, v75_mod


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    proc = subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"
    return proc.stdout.strip()


def _write_manifest(path: Path, entries: dict[str, str]) -> bytes:
    data = ("\n".join(f"{entries[k]}  {k}" for k in sorted(entries)) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _build_reloc_repo(tmp_path: Path, *, with_merge: bool = False) -> dict[str, str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    _git(tmp_path, "init", "-b", "release-amde-automl")
    _git(tmp_path, "config", "core.autocrlf", "false")

    stay_b = b"stay\n"
    exact_b = b"historical report verbatim\n"
    doc_b = b"see [stay](stay.txt)\n"
    doc_moved_b = b"see [stay](../stay.txt)\n"

    (tmp_path / "stay.txt").write_bytes(stay_b)
    (tmp_path / "OLD_REPORT.txt").write_bytes(exact_b)
    (tmp_path / "OLD_DOC.md").write_bytes(doc_b)
    v711_m = _write_manifest(
        tmp_path / "SHA256SUMS.txt",
        {"OLD_DOC.md": _sha(doc_b), "OLD_REPORT.txt": _sha(exact_b), "stay.txt": _sha(stay_b)},
    )
    v711_m_sha = _sha(v711_m)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "v7.1.1")
    _git(tmp_path, "tag", "-a", "v7.1.1", "-m", "v7.1.1")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")

    _git(tmp_path, "checkout", "-b", "feature/reloc", "v7.1.1")
    (tmp_path / "reports").mkdir()
    (tmp_path / "docs").mkdir()
    _git(tmp_path, "mv", "OLD_REPORT.txt", "reports/OLD_REPORT.txt")
    _git(tmp_path, "mv", "OLD_DOC.md", "docs/OLD_DOC.md")
    (tmp_path / "docs" / "OLD_DOC.md").write_bytes(doc_moved_b)

    reloc_rel = "manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json"
    delta_rel = "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"
    policy_rel = "manifests/research/RESEARCH_MANIFEST_POLICY.json"
    res_rel = "manifests/research/SHA256SUMS_AIM_ULTRA.txt"

    reloc_doc = {
        "schema_version": "amde.v7_1_1_relocations.v1",
        "historical_tag": "v7.1.1",
        "historical_manifest_path": "SHA256SUMS.txt",
        "historical_manifest_sha256": v711_m_sha,
        "relocation_count": 2,
        "exact_move_count": 1,
        "relocated_with_delta_count": 1,
        "relocations": [
            {
                "historical_path": "OLD_DOC.md",
                "current_path": "docs/OLD_DOC.md",
                "historical_sha256": _sha(doc_b),
                "current_sha256": _sha(doc_moved_b),
                "migration_type": "RELOCATED_WITH_DELTA",
                "category": "D",
                "reason": "Move doc under docs/.",
                "delta_rationale": "Updated relative link for docs/ depth.",
                "verification_status": "VERIFIED",
            },
            {
                "historical_path": "OLD_REPORT.txt",
                "current_path": "reports/OLD_REPORT.txt",
                "historical_sha256": _sha(exact_b),
                "current_sha256": _sha(exact_b),
                "migration_type": "EXACT_MOVE",
                "category": "F",
                "reason": "Move report under reports/.",
                "verification_status": "VERIFIED",
            },
        ],
    }
    reloc_bytes = (json.dumps(reloc_doc, indent=2) + "\n").encode("utf-8")
    (tmp_path / reloc_rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / reloc_rel).write_bytes(reloc_bytes)

    policy_doc = {
        "schema_version": "1.0.0",
        "release_manifest": "SHA256SUMS.txt",
        "release_manifest_sha256": v711_m_sha,
        "release_manifest_entry_count": 3,
        "research_manifest": res_rel,
        "relocation_manifest": reloc_rel,
        "permitted_self_referential_exclusions": ["SHA256SUMS.txt", res_rel],
    }
    policy_bytes = (json.dumps(policy_doc, indent=2) + "\n").encode("utf-8")
    (tmp_path / policy_rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / policy_rel).write_bytes(policy_bytes)

    delta_doc = {
        "schema_version": "amde.v7_5_provenance_delta.v1",
        "v7_1_1_manifest_sha256": v711_m_sha,
        "release_base_anchor": {
            "branch": "release-amde-automl",
            "commit_sha": base_sha,
            "manifest_path": "SHA256SUMS.txt",
            "manifest_sha256": v711_m_sha,
            "manifest_entry_count": 3,
            "base_only_entries": {},
            "base_modified_entries": {},
        },
        "v7_5_intentional_deltas": [],
        "unexpected_deltas": [],
    }
    delta_bytes = (json.dumps(delta_doc, indent=2) + "\n").encode("utf-8")
    (tmp_path / delta_rel).write_bytes(delta_bytes)

    _write_manifest(
        tmp_path / res_rel,
        {
            delta_rel: _sha(delta_bytes),
            policy_rel: _sha(policy_bytes),
            reloc_rel: _sha(reloc_bytes),
        },
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "relocate root files")
    head_sha = _git(tmp_path, "rev-parse", "HEAD")

    merge_sha = ""
    if with_merge:
        _git(tmp_path, "checkout", "-q", base_sha)
        _git(tmp_path, "merge", "--no-ff", head_sha, "-m", "merge relocations")
        merge_sha = _git(tmp_path, "rev-parse", "HEAD")

    return {"base_sha": base_sha, "head_sha": head_sha, "merge_sha": merge_sha, "v711_m_sha": v711_m_sha}


def _rewrite_reloc_and_resign(repo: Path, mutate_fn) -> None:
    reloc_p = repo / "manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json"
    res_p = repo / "manifests/research/SHA256SUMS_AIM_ULTRA.txt"
    doc = json.loads(reloc_p.read_text(encoding="utf-8"))
    mutate_fn(doc)
    raw = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
    reloc_p.write_bytes(raw)
    lines = []
    for ln in res_p.read_text(encoding="utf-8").splitlines():
        if ln.endswith("  manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json"):
            lines.append(f"{_sha(raw)}  manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json")
        elif ln.strip():
            lines.append(ln)
    res_p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def test_relocation_all_four_verifier_modes_pass(tmp_path: Path) -> None:
    rm_mod, v75_mod = _load_verifier()
    refs = _build_reloc_repo(tmp_path, with_merge=True)

    for mode, extra in (
        ("pr-merge", {"base_sha": refs["base_sha"], "head_sha": refs["head_sha"], "merge_sha": refs["merge_sha"]}),
        ("post-merge", {}),
        ("release-tag", {}),
    ):
        rep = v75_mod.verify_v7_5_provenance(root=tmp_path, mode=mode, **extra)
        assert rep["passed"] is True, (mode, rep)
        assert rep["v7_1_1_relocated_count"] == 2
        assert rep["v7_1_1_exact_move_count"] == 1
        assert rep["v7_1_1_relocated_with_delta_count"] == 1
        assert rep["v7_1_1_unchanged_count"] == 1

    _git(tmp_path, "checkout", "-q", refs["head_sha"])
    br = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert br["passed"] is True, br
    assert br["release_manifest_byte_identical"] is True

    # Strict verifier still flags the RELOCATED_WITH_DELTA link edit, while accepting EXACT_MOVE cleanly.
    strict = rm_mod.verify_research_manifest(root=tmp_path, verify_release_entries=True)
    assert strict["passed"] is False
    assert strict["overlap_count"] == 0
    assert strict["missing_from_union_count"] == 0
    assert strict["extra_in_union_count"] == 0
    assert any("release sha256 mismatch: docs/OLD_DOC.md" in e for e in strict["errors"])
    assert not any("OLD_REPORT.txt" in e for e in strict["errors"])


@pytest.mark.parametrize(
    "bad_curr,expected_substr",
    [
        ("../escape.txt", "relocation_unsafe_current_path"),
        ("/etc/passwd", "relocation_unsafe_current_path"),
        ("C:ads.txt", "relocation_unsafe_current_path"),
        ("reports\\win.txt", "relocation_unsafe_current_path"),
        ("reports/CON.txt", "relocation_unsafe_current_path"),
    ],
)
def test_relocation_rejects_unsafe_paths(tmp_path: Path, bad_curr: str, expected_substr: str) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)
    _rewrite_reloc_and_resign(tmp_path, lambda d: d["relocations"][1].__setitem__("current_path", bad_curr))
    rep = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not rep["passed"]
    assert any(expected_substr in e for e in rep["errors"]), rep["errors"]


def test_relocation_rejects_duplicates_case_collisions_and_chains(tmp_path: Path) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)

    # Duplicate historical path (case-insensitive for Windows safety)
    _rewrite_reloc_and_resign(
        tmp_path,
        lambda d: d["relocations"].append(
            {
                **d["relocations"][1],
                "historical_path": "old_report.txt",
                "current_path": "reports/dup.txt",
            }
        ),
    )
    r1 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r1["passed"] and any("relocation_duplicate_historical_path" in e for e in r1["errors"]), r1["errors"]

    # Duplicate destination (case-insensitive)
    _build_reloc_repo(tmp_path / "case_dup")
    _rewrite_reloc_and_resign(
        tmp_path / "case_dup",
        lambda d: d["relocations"][0].__setitem__("current_path", "REPORTS/old_report.txt"),
    )
    r2 = v75_mod.verify_v7_5_provenance(root=tmp_path / "case_dup", mode="branch")
    assert not r2["passed"] and any("relocation_duplicate_current_path" in e for e in r2["errors"]), r2["errors"]

    # Chain collision (dest equals another entry's source)
    _build_reloc_repo(tmp_path / "chain")
    _rewrite_reloc_and_resign(
        tmp_path / "chain",
        lambda d: d["relocations"][0].__setitem__("current_path", "OLD_REPORT.txt"),
    )
    r3 = v75_mod.verify_v7_5_provenance(root=tmp_path / "chain", mode="branch")
    assert not r3["passed"] and any("relocation_chain_collision" in e for e in r3["errors"]), r3["errors"]

    # Destination collides with un-relocated V7.1.1 entry (case-insensitive)
    _build_reloc_repo(tmp_path / "rel_col")
    _rewrite_reloc_and_resign(
        tmp_path / "rel_col",
        lambda d: d["relocations"][1].__setitem__("current_path", "STAY.TXT"),
    )
    r4 = v75_mod.verify_v7_5_provenance(root=tmp_path / "rel_col", mode="branch")
    assert not r4["passed"] and any("relocation_dest_collides_with_release" in e for e in r4["errors"]), r4["errors"]


def test_relocation_rejects_tamper_source_leftover_and_undeclared_move(tmp_path: Path) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)

    # Tampered relocated file bytes
    rep_p = tmp_path / "reports/OLD_REPORT.txt"
    orig_b = rep_p.read_bytes()
    rep_p.write_bytes(b"TAMPERED\n")
    r1 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r1["passed"] and any("relocation_exact_move_disk_sha_mismatch" in e for e in r1["errors"]), r1["errors"]
    rep_p.write_bytes(orig_b)

    # Source file still present at root
    (tmp_path / "OLD_REPORT.txt").write_bytes(orig_b)
    r2 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r2["passed"] and any("relocation_source_still_exists" in e for e in r2["errors"]), r2["errors"]
    (tmp_path / "OLD_REPORT.txt").unlink()

    # Exact-move with mismatched hash declared in manifest
    _rewrite_reloc_and_resign(
        tmp_path,
        lambda d: d["relocations"][1].__setitem__("current_sha256", "a" * 64),
    )
    r3 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r3["passed"] and any("relocation_exact_move_hash_mismatch" in e for e in r3["errors"]), r3["errors"]

    # Undeclared relocation of stay.txt
    _build_reloc_repo(tmp_path / "undecl")
    (tmp_path / "undecl" / "moved").mkdir()
    _git(tmp_path / "undecl", "mv", "stay.txt", "moved/stay.txt")
    r4 = v75_mod.verify_v7_5_provenance(root=tmp_path / "undecl", mode="branch")
    assert not r4["passed"] and any("release_missing_or_symlink:stay.txt" in e for e in r4["errors"]), r4["errors"]


def test_relocation_rejects_delta_without_rationale_and_overlap_with_v75_delta(tmp_path: Path) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)
    _rewrite_reloc_and_resign(tmp_path, lambda d: d["relocations"][0].__setitem__("delta_rationale", ""))
    r1 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r1["passed"] and any("relocation_delta_missing_rationale" in e for e in r1["errors"]), r1["errors"]

    _build_reloc_repo(tmp_path / "ov")
    delta_p = tmp_path / "ov" / "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"
    d_doc = json.loads(delta_p.read_text(encoding="utf-8"))
    d_doc["v7_5_intentional_deltas"].append(
        {"path": "OLD_REPORT.txt", "v7_1_1_sha256": _sha(b"historical report verbatim\n"), "v7_5_sha256": "1" * 64}
    )
    delta_p.write_bytes((json.dumps(d_doc, indent=2) + "\n").encode("utf-8"))
    r2 = v75_mod.verify_v7_5_provenance(root=tmp_path / "ov", mode="branch")
    assert not r2["passed"] and any("relocation_overlaps_v75_delta:OLD_REPORT.txt" in e for e in r2["errors"]), r2["errors"]


def test_relocation_rejects_symlink_destination(tmp_path: Path) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)
    dst = tmp_path / "reports/OLD_REPORT.txt"
    backup = tmp_path / "outside.txt"
    backup.write_bytes(dst.read_bytes())
    dst.unlink()
    try:
        dst.symlink_to(backup)
    except (OSError, NotImplementedError):
        pytest.skip("BLOCKED_PLATFORM: OS symlink privilege unavailable")
    rep = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not rep["passed"] and any("symlink" in e for e in rep["errors"]), rep["errors"]


def test_relocation_rejects_misleading_verbatim_wording_and_bad_delta_metadata(tmp_path: Path) -> None:
    _, v75_mod = _load_verifier()
    _build_reloc_repo(tmp_path)

    # Misleading "moved verbatim" wording on a RELOCATED_WITH_DELTA entry must be rejected.
    _rewrite_reloc_and_resign(
        tmp_path,
        lambda d: d["relocations"][0].__setitem__("reason", "Historical doc moved verbatim to docs/."),
    )
    r1 = v75_mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert not r1["passed"] and any("relocation_delta_misleading_verbatim_wording" in e for e in r1["errors"]), r1["errors"]

    # Misleading "byte-identical" wording in delta_rationale must also be rejected.
    _build_reloc_repo(tmp_path / "bi")
    _rewrite_reloc_and_resign(
        tmp_path / "bi",
        lambda d: d["relocations"][0].__setitem__("delta_rationale", "Claimed byte-identical after edit."),
    )
    r2 = v75_mod.verify_v7_5_provenance(root=tmp_path / "bi", mode="branch")
    assert not r2["passed"] and any("relocation_delta_misleading_verbatim_wording" in e for e in r2["errors"]), r2["errors"]

    # RELOCATED_WITH_DELTA with unchanged hash must be rejected.
    _build_reloc_repo(tmp_path / "unch")
    _rewrite_reloc_and_resign(
        tmp_path / "unch",
        lambda d: d["relocations"][0].__setitem__("current_sha256", d["relocations"][0]["historical_sha256"]),
    )
    r3 = v75_mod.verify_v7_5_provenance(root=tmp_path / "unch", mode="branch")
    assert not r3["passed"] and any("relocation_delta_without_hash_change" in e for e in r3["errors"]), r3["errors"]

    # Malformed internal_link_corrections must be rejected.
    _build_reloc_repo(tmp_path / "bad_corr")
    _rewrite_reloc_and_resign(
        tmp_path / "bad_corr",
        lambda d: d["relocations"][0].__setitem__("internal_link_corrections", [{"old": "a", "new": "b", "count": 0}]),
    )
    r4 = v75_mod.verify_v7_5_provenance(root=tmp_path / "bad_corr", mode="branch")
    assert not r4["passed"] and any("relocation_delta_malformed_link_correction_item" in e for e in r4["errors"]), r4["errors"]


def test_live_relocation_manifest_has_accurate_delta_descriptions_and_hashes() -> None:
    reloc_doc = json.loads((REPO_ROOT / "manifests" / "v7.5" / "V7_1_1_ROOT_RELOCATIONS.json").read_text(encoding="utf-8"))
    exact = [r for r in reloc_doc["relocations"] if r["migration_type"] == "EXACT_MOVE"]
    deltas = [r for r in reloc_doc["relocations"] if r["migration_type"] == "RELOCATED_WITH_DELTA"]
    assert len(exact) == 69
    assert len(deltas) == 6
    for r in exact:
        assert r["historical_sha256"] == r["current_sha256"]
    for r in deltas:
        assert r["historical_sha256"] != r["current_sha256"]
        assert r["modification_type"] == "relative_markdown_link_rewrite"
        assert r["internal_link_corrections"]
        combined = f"{r['reason']} {r['delta_rationale']}".lower()
        assert "verbatim" not in combined and "byte-identical" not in combined and "byte identical" not in combined
