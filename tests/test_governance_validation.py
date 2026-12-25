"""Regression tests for deterministic repository governance validator."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_governance", REPO_ROOT / "scripts" / "validate_governance.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _valid_record(failure_id: str = "FK-TEST-001", **overrides):
    rec = {
        "failure_id": failure_id,
        "title": "Synthetic regression test record",
        "category": "bugs",
        "evidence_class": "REAL_DEFECT",
        "affected_component": "src/example.py",
        "affected_version": "8.0.0rc1",
        "first_known_commit_or_run": "000000000000",
        "environment": "ubuntu-latest py3.12",
        "preconditions": "none",
        "expected_behavior": "ok",
        "observed_behavior": "boom",
        "reproduction_procedure": "pytest",
        "root_cause": "verified example cause",
        "root_cause_confidence": "VERIFIED",
        "resolution": "fixed",
        "regression_test": "tests/test_example.py::test_ok",
        "prevention_rule": None,
        "related_commits_and_prs": ["000000000000"],
        "evidence_links": ["docs/governance/BRANCHING_STRATEGY.md"],
        "evidence_hashes": {},
        "lifecycle_state": "REGRESSION_VERIFIED",
        "last_reviewed_date": "2026-12-25",
    }
    rec.update(overrides)
    return rec


def test_repo_passes_governance_validation():
    mod = _load_validator()
    assert mod.main(["--repo-root", str(REPO_ROOT), "--json"]) == 0


def test_branch_name_policy():
    mod = _load_validator()
    for good in ("main", "develop", "experiment", "docs", "failure-knowledge", "feature/foo-1", "fix/win-path", "research/voi-v2", "benchmark/lbfgs"):
        ok, _ = mod.validate_branch_name(good)
        assert ok, f"expected valid: {good}"
    for bad in ("misc", "tmp/test", "old-branch", "feature/", "feature/Bad Upper", "release/v9"):
        ok, _ = mod.validate_branch_name(bad)
        assert not ok, f"expected invalid: {bad}"


def test_rejects_unverified_prevention_rule_and_duplicates(tmp_path: pathlib.Path):
    mod = _load_validator()
    fk = tmp_path / "failure-knowledge"
    (fk / "bugs").mkdir(parents=True)
    (fk / "knowledge-index").mkdir(parents=True)

    rec1 = _valid_record("FK-TEST-001", root_cause_confidence="PROBABLE", prevention_rule="RULE-BAD")
    rec2 = _valid_record("FK-TEST-001")
    rec3 = _valid_record("FK-TEST-002", lifecycle_state="INVALID_STATE", regression_test=None, prevention_rule="RULE-NO-TEST")
    (fk / "bugs" / "a.json").write_text(json.dumps(rec1), encoding="utf-8")
    (fk / "bugs" / "b.json").write_text(json.dumps(rec2), encoding="utf-8")
    (fk / "bugs" / "c.json").write_text(json.dumps(rec3), encoding="utf-8")
    (fk / "knowledge-index" / "INDEX.json").write_text(json.dumps({"records": []}), encoding="utf-8")

    errs, stats = mod.check_failure_knowledge(tmp_path, require_records=True)
    assert stats["status"] == "FAIL"
    joined = "\n".join(errs)
    assert "duplicate failure_id 'FK-TEST-001'" in joined
    assert "requires root_cause_confidence=VERIFIED" in joined
    assert "invalid lifecycle_state 'INVALID_STATE'" in joined
    assert "requires regression_test or regression_test_unavailable_reason" in joined
    assert "knowledge-index missing records" in joined


def test_rejects_missing_fields_and_broken_link_and_secret(tmp_path: pathlib.Path):
    mod = _load_validator()
    fk = tmp_path / "failure-knowledge" / "bugs"
    fk.mkdir(parents=True)
    bad_rec = {"failure_id": "FK-MISS-001"}
    (fk / "miss.json").write_text(json.dumps(bad_rec), encoding="utf-8")
    errs, _ = mod.check_failure_knowledge(tmp_path, require_records=True)
    assert any("missing required field" in e for e in errs)

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("See [missing](does_not_exist.md)\n", encoding="utf-8")
    assert any("broken relative link" in e for e in mod.check_markdown_links(tmp_path))

    fake_tok = "gh" + "p_" + ("A" * 24)
    (docs / "leak.md").write_text(f"token={fake_tok}\n", encoding="utf-8")
    assert any("potential secret" in e for e in mod.check_secrets(tmp_path))


def test_rejects_archive_binary_and_tampered_tag(tmp_path: pathlib.Path):
    mod = _load_validator()
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"], check=True)
    (tmp_path / "dummy.zip").write_bytes(b"PK")
    subprocess.run(["git", "-C", str(tmp_path), "add", "dummy.zip"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True, capture_output=True)
    assert any("dummy.zip" in e for e in mod.check_archive_binaries(tmp_path))

    (tmp_path / "repository-governance").mkdir()
    (tmp_path / "repository-governance" / "REPOSITORY_BASELINE.json").write_text(
        json.dumps({"protected_tags": {"v8.0.0rc1": "deadbeef" * 5}}), encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(tmp_path), "tag", "v8.0.0rc1"], check=True)
    tag_errs, status = mod.check_protected_tags(tmp_path)
    assert status == "FAIL"
    assert any("moved" in e for e in tag_errs)

    b_errs, b_status = mod.check_branches(tmp_path, require=False)
    assert b_errs == []
    assert "UNAVAILABLE" in b_status
    b_errs_req, b_status_req = mod.check_branches(tmp_path, require=True)
    assert b_status_req == "FAIL" and b_errs_req

def test_check_branches_ignores_origin_head_symbolic_ref(tmp_path: pathlib.Path):
    mod = _load_validator()
    subprocess.run(["git", "init", "-b", "main", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "t@t"], check=True)
    (tmp_path / "f.txt").write_text("ok", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-m", "init"], check=True, capture_output=True)
    for b in ("develop", "experiment", "docs", "failure-knowledge"):
        subprocess.run(["git", "-C", str(tmp_path), "branch", b], check=True)
    head_sha = subprocess.check_output(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(tmp_path), "update-ref", "refs/remotes/origin/main", head_sha], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main"], check=True)
    errs, status = mod.check_branches(tmp_path, require=True)
    assert status == "PASS" and errs == []
