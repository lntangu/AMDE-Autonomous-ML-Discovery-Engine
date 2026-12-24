"""Adversarial tests for PR-merge-aware V7.5 dual-anchor provenance & frozen dynamic workflows."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_PATH = REPO_ROOT / "scripts" / "aim_ultra" / "verify_v7_5_provenance.py"

FROZEN_WORKFLOW_SHA256 = {
    "scripts/quota_ops/workflows/benchmark_workflow.py": "d9d7d3b80d9bfdad3f5dac1197759410fb02ffe68b304631bf19860d774eae83",
    "scripts/quota_ops/workflows/regression_workflow.py": "9b907802749e60a4a3127da9ba352689cb1f7b367937740290ef3eb74d57aa41",
    "scripts/quota_ops/workflows/repo_audit_workflow.py": "25bcfe25474eae310fa0ae17fcbb83360f7d2f0f94f21903131abb8dbeb02bc2",
}


def _load_mod():
    spec = importlib.util.spec_from_file_location("verify_v7_5_provenance_test", str(VERIFIER_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_v7_5_provenance_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    lines = [f"{entries[k]}  {k}" for k in sorted(entries)]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _build_merge_fixture(tmp_path: Path, *, merge_readme_override: bytes | None = None, malicious_file: tuple[str, bytes] | None = None) -> dict[str, str]:
    """Create a realistic Git repo with tag `v7.1.1`, `release-amde-automl` base, `feature` head, and `--no-ff` merge."""
    _git(tmp_path, "init", "-b", "release-amde-automl")
    _git(tmp_path, "config", "core.autocrlf", "false")

    # 1. Immutable v7.1.1 tag
    readme_v711 = b"# AMDE v7.1.1\n"
    core_v711 = b"def core(): return 1\n"
    (tmp_path / "README.md").write_bytes(readme_v711)
    (tmp_path / "core.py").write_bytes(core_v711)
    v711_manifest = _write_manifest(
        tmp_path / "SHA256SUMS.txt",
        {"README.md": _sha(readme_v711), "core.py": _sha(core_v711)},
    )
    v711_manifest_sha = _sha(v711_manifest)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "v7.1.1")
    _git(tmp_path, "tag", "-a", "v7.1.1", "-m", "v7.1.1")

    # 2. Target release branch adds PR #37/#38 file and edits README (leaving manifest slightly stale on README like real PR #39)
    pr37_bytes = b"PR 37 technical overview\n"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "overview.md").write_bytes(pr37_bytes)
    readme_base_manifest = b"# AMDE v7.1.1 + PR37\n"
    readme_base_actual = b"# AMDE v7.1.1 + PR37 + GC2\n"
    (tmp_path / "README.md").write_bytes(readme_base_actual)
    base_manifest = _write_manifest(
        tmp_path / "SHA256SUMS.txt",
        {
            "README.md": _sha(readme_base_manifest),
            "core.py": _sha(core_v711),
            "docs/overview.md": _sha(pr37_bytes),
        },
    )
    base_manifest_sha = _sha(base_manifest)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "base PR37+GC2")
    base_sha = _git(tmp_path, "rev-parse", "HEAD")

    # 3. Feature branch from v7.1.1 (retains v7.1.1 SHA256SUMS.txt, includes byte-identical PR37 file + README superset + delta + research)
    _git(tmp_path, "checkout", "-b", "amde/v7.5-foundation", "v7.1.1")
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "overview.md").write_bytes(pr37_bytes)
    readme_v75 = b"# AMDE v7.1.1 + PR37 + GC2 + V7.5 AIM ULTRA\n"
    (tmp_path / "README.md").write_bytes(readme_v75)
    core_v75 = b"def core(): return 2\n"
    (tmp_path / "core.py").write_bytes(core_v75)
    res_bytes = b"research payload\n"
    (tmp_path / "research.txt").write_bytes(res_bytes)

    policy_rel = "manifests/research/RESEARCH_MANIFEST_POLICY.json"
    delta_rel = "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"
    res_rel = "manifests/research/SHA256SUMS_AIM_ULTRA.txt"
    policy = {
        "schema_version": "1.0.0",
        "release_manifest": "SHA256SUMS.txt",
        "release_manifest_sha256": v711_manifest_sha,
        "release_manifest_entry_count": 2,
        "research_manifest": res_rel,
        "permitted_self_referential_exclusions": ["SHA256SUMS.txt", res_rel],
    }
    policy_bytes = (json.dumps(policy, indent=2) + "\n").encode("utf-8")
    (tmp_path / policy_rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / policy_rel).write_bytes(policy_bytes)

    delta = {
        "schema_version": "amde.v7_5_provenance_delta.v1",
        "v7_1_1_manifest_sha256": v711_manifest_sha,
        "release_base_anchor": {
            "branch": "release-amde-automl",
            "commit_sha": base_sha,
            "manifest_path": "SHA256SUMS.txt",
            "manifest_sha256": base_manifest_sha,
            "manifest_entry_count": 3,
            "base_only_entries": {"docs/overview.md": _sha(pr37_bytes)},
            "base_modified_entries": {
                "README.md": {
                    "manifest_sha256": _sha(readme_base_manifest),
                    "blob_sha256": _sha(readme_base_actual),
                }
            },
        },
        "v7_5_intentional_deltas": [
            {"path": "README.md", "v7_1_1_sha256": _sha(readme_v711), "v7_5_sha256": _sha(readme_v75)},
            {"path": "core.py", "v7_1_1_sha256": _sha(core_v711), "v7_5_sha256": _sha(core_v75)},
        ],
        "unexpected_deltas": [],
    }
    delta_bytes = (json.dumps(delta, indent=2) + "\n").encode("utf-8")
    (tmp_path / delta_rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / delta_rel).write_bytes(delta_bytes)

    _write_manifest(
        tmp_path / res_rel,
        {
            "docs/overview.md": _sha(pr37_bytes),
            policy_rel: _sha(policy_bytes),
            delta_rel: _sha(delta_bytes),
            "research.txt": _sha(res_bytes),
        },
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "v7.5 feature")
    head_sha = _git(tmp_path, "rev-parse", "HEAD")

    # 4. Perform synthetic PR merge (`base` + `head`)
    _git(tmp_path, "checkout", "-q", base_sha)
    merge_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    merge_env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    merge_proc = subprocess.run(
        ["git", "merge", "--no-ff", "--no-commit", head_sha],
        cwd=tmp_path,
        env=merge_env,
        capture_output=True,
        text=True,
        check=False,
    )
    # README naturally conflicts (both modified README); resolve explicitly to feature superset (or override for test)
    assert merge_proc.returncode in (0, 1)
    (tmp_path / "README.md").write_bytes(merge_readme_override if merge_readme_override is not None else readme_v75)
    if malicious_file is not None:
        mp, mb = malicious_file
        target = tmp_path / mp
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(mb)
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "Merge PR #44")
    merge_sha = _git(tmp_path, "rev-parse", "HEAD")

    return {
        "v711_sha": _git(tmp_path, "rev-parse", "v7.1.1^{commit}"),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "merge_sha": merge_sha,
        "v711_manifest_sha": v711_manifest_sha,
        "base_manifest_sha": base_manifest_sha,
    }


def test_pr_merge_and_post_merge_legitimate_pass(tmp_path: Path) -> None:
    mod = _load_mod()
    refs = _build_merge_fixture(tmp_path)
    rep = mod.verify_v7_5_provenance(
        root=tmp_path,
        mode="pr-merge",
        base_sha=refs["base_sha"],
        head_sha=refs["head_sha"],
        merge_sha=refs["merge_sha"],
    )
    assert rep["passed"] is True, rep
    assert rep["historical_tag_verified"] is True
    assert rep["target_base_manifest_byte_identical"] is True
    assert rep["base_inherited_overlap_count"] == 1
    assert rep["unauthorized_overlap_count"] == 0
    assert rep["error_count"] == 0

    post = mod.verify_v7_5_provenance(root=tmp_path, mode="post-merge")
    assert post["passed"] is True, post
    rel_tag = mod.verify_v7_5_provenance(root=tmp_path, mode="release-tag")
    assert rel_tag["passed"] is True, rel_tag

    # Branch mode on exact head commit also passes strictly
    _git(tmp_path, "checkout", "-q", refs["head_sha"])
    br = mod.verify_v7_5_provenance(root=tmp_path, mode="branch")
    assert br["passed"] is True, br
    assert br["release_manifest_byte_identical"] is True


def test_pr_merge_adversarial_rejections(tmp_path: Path) -> None:
    mod = _load_mod()
    refs = _build_merge_fixture(tmp_path)

    # Wrong base SHA / swapped parent order / wrong head SHA / non-merge commit
    r_swap = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["head_sha"], head_sha=refs["base_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_swap["passed"] and any("merge_commit_parents_mismatch" in e for e in r_swap["errors"])

    r_bad_base = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha="0" * 40, head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_bad_base["passed"]

    r_bad_head = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha="f" * 40, merge_sha=refs["merge_sha"]
    )
    assert not r_bad_head["passed"]

    r_non_merge = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["head_sha"]
    )
    assert not r_non_merge["passed"]

    # Tampered target manifest in merge tree
    orig_m = (tmp_path / "SHA256SUMS.txt").read_bytes()
    (tmp_path / "SHA256SUMS.txt").write_bytes(orig_m + b"\n")
    r_tm = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_tm["passed"] and any("target_release_manifest_sha_mismatch" in e for e in r_tm["errors"])
    (tmp_path / "SHA256SUMS.txt").write_bytes(orig_m)

    # Tampered V7.5 delta
    delta_p = tmp_path / "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"
    orig_d = delta_p.read_bytes()
    bad_d = json.loads(orig_d.decode("utf-8"))
    bad_d["v7_5_intentional_deltas"][1]["v7_5_sha256"] = "1" * 64
    delta_p.write_text(json.dumps(bad_d), encoding="utf-8")
    r_delta = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_delta["passed"] and any("delta_v75_sha_mismatch:core.py" in e for e in r_delta["errors"])
    delta_p.write_bytes(orig_d)

    # Missing file
    orig_r = (tmp_path / "research.txt").read_bytes()
    (tmp_path / "research.txt").unlink()
    r_miss = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_miss["passed"] and any("research_missing_or_symlink:research.txt" in e for e in r_miss["errors"])
    (tmp_path / "research.txt").write_bytes(orig_r)

    # Unexpected newly tracked file not in manifest
    (tmp_path / "rogue.txt").write_bytes(b"rogue\n")
    _git(tmp_path, "add", "rogue.txt")
    r_extra = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_extra["passed"] and any("missing_from_union" in e for e in r_extra["errors"])
    _git(tmp_path, "rm", "-f", "--cached", "rogue.txt")
    (tmp_path / "rogue.txt").unlink()

    # Duplicate entry + unauthorized overlap in research manifest
    rm_p = tmp_path / "manifests/research/SHA256SUMS_AIM_ULTRA.txt"
    orig_rm = rm_p.read_text(encoding="utf-8")
    core_v75_sha = _sha(b"def core(): return 2\n")
    rm_p.write_text(f"{orig_rm}{core_v75_sha}  core.py\n", encoding="utf-8")
    r_ov = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_ov["passed"] and any("unauthorized_overlap" in e for e in r_ov["errors"])
    first_ln = orig_rm.splitlines()[0]
    rm_p.write_text(orig_rm + first_ln + "\n", encoding="utf-8")
    r_dup = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_dup["passed"] and any("duplicate" in e for e in r_dup["errors"])
    rm_p.write_text(orig_rm, encoding="utf-8")

    # Tampered historical v7.1.1 tag
    _git(tmp_path, "tag", "-f", "v7.1.1", refs["base_sha"])
    r_tag = mod.verify_v7_5_provenance(
        root=tmp_path, mode="pr-merge", base_sha=refs["base_sha"], head_sha=refs["head_sha"], merge_sha=refs["merge_sha"]
    )
    assert not r_tag["passed"] and any("historical_tag_manifest_sha_mismatch" in e for e in r_tag["errors"])


def test_pr_merge_rejects_malicious_merge_and_undeclared_readme(tmp_path: Path) -> None:
    mod = _load_mod()
    repo1 = tmp_path / "malicious"
    repo1.mkdir()
    refs1 = _build_merge_fixture(repo1, malicious_file=("backdoor.py", b"print('evil')\n"))
    rep1 = mod.verify_v7_5_provenance(
        root=repo1, mode="pr-merge", base_sha=refs1["base_sha"], head_sha=refs1["head_sha"], merge_sha=refs1["merge_sha"]
    )
    assert not rep1["passed"] and any("unauthorized_merge_modification:backdoor.py" in e for e in rep1["errors"])

    repo2 = tmp_path / "bad_readme"
    repo2.mkdir()
    refs2 = _build_merge_fixture(repo2, merge_readme_override=b"# TAMPERED README\n")
    rep2 = mod.verify_v7_5_provenance(
        root=repo2, mode="pr-merge", base_sha=refs2["base_sha"], head_sha=refs2["head_sha"], merge_sha=refs2["merge_sha"]
    )
    assert not rep2["passed"] and any("unauthorized_merge_modification:README.md" in e for e in rep2["errors"])


def test_frozen_quota_ops_dynamic_workflows_hash_and_ast_pinned() -> None:
    """Verify the 3 frozen Antigravity run_workflow scripts remain byte-identical and parse with top-level await."""
    for rel, expected_sha in FROZEN_WORKFLOW_SHA256.items():
        path = REPO_ROOT / Path(*rel.split("/"))
        assert path.is_file() and not path.is_symlink(), f"Missing frozen workflow: {rel}"
        actual_sha = _sha(path.read_bytes())
        assert actual_sha == expected_sha, f"Frozen workflow hash drift in {rel}: {actual_sha} != {expected_sha}"
        compile(path.read_text(encoding="utf-8"), str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
