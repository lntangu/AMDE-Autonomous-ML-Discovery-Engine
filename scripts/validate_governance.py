#!/usr/bin/env python3
"""Deterministic repository governance and failure-knowledge validator (stdlib only)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
from typing import Any

REQUIRED_LONG_LIVED_BRANCHES = (
    "main",
    "develop",
    "experiment",
    "docs",
    "failure-knowledge",
)

SHORT_LIVED_PREFIXES = (
    "feature/",
    "fix/",
    "hotfix/",
    "maintenance/",
    "research/",
    "experiment/",
    "benchmark/",
)

BRANCH_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
FAILURE_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{2,63}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_CATEGORIES = {
    "incidents",
    "bugs",
    "root-causes",
    "regression-cases",
    "failed-experiments",
    "failed-hypotheses",
    "performance-regressions",
    "security-findings",
    "compatibility-failures",
    "prevention-rules",
    "recovery-procedures",
    "anti-patterns",
}

ALLOWED_EVIDENCE_CLASSES = {
    "REAL_DEFECT",
    "ENVIRONMENT_FAILURE",
    "INFRASTRUCTURE_FAILURE",
    "TEST_DEFECT",
    "EXPECTED_LIMITATION",
    "FALSE_POSITIVE",
    "UNCONFIRMED",
    "HISTORICAL_UNKNOWN",
}

ALLOWED_CONFIDENCE = {"VERIFIED", "PROBABLE", "UNKNOWN"}

ALLOWED_LIFECYCLE = {
    "OPEN",
    "INVESTIGATING",
    "ROOT_CAUSE_VERIFIED",
    "FIXED",
    "REGRESSION_VERIFIED",
    "CLOSED",
    "WONT_FIX",
    "DEFERRED",
}

REQUIRED_FAILURE_FIELDS = (
    "failure_id",
    "title",
    "category",
    "evidence_class",
    "affected_component",
    "affected_version",
    "first_known_commit_or_run",
    "environment",
    "preconditions",
    "expected_behavior",
    "observed_behavior",
    "reproduction_procedure",
    "root_cause",
    "root_cause_confidence",
    "resolution",
    "regression_test",
    "prevention_rule",
    "related_commits_and_prs",
    "evidence_links",
    "evidence_hashes",
    "lifecycle_state",
    "last_reviewed_date",
)

REQUIRED_GOVERNANCE_FILES = (
    ".github/CODEOWNERS",
    ".github/pull_request_template.md",
    "docs/governance/BRANCHING_STRATEGY.md",
    "docs/governance/BRANCH_PROTECTION_AND_REVIEW.md",
    "docs/governance/RELEASE_POLICY.md",
    "docs/governance/BRANCH_SYNC_POLICY.md",
    "repository-governance/BRANCH_INVENTORY.md",
    "repository-governance/BRANCH_INVENTORY.json",
    "repository-governance/TAG_INVENTORY.md",
    "repository-governance/COMMIT_PROVENANCE.md",
    "repository-governance/REPOSITORY_BASELINE.json",
    "failure-knowledge/README.md",
    "failure-knowledge/schema/failure-record.schema.json",
    "failure-knowledge/templates/FAILURE_RECORD_TEMPLATE.md",
    "failure-knowledge/templates/REGRESSION_RECORD_TEMPLATE.md",
    "failure-knowledge/templates/PREVENTION_RULE_TEMPLATE.md",
)

ARCHIVE_BINARY_SUFFIXES = (".zip", ".bundle", ".tar.gz", ".tgz", ".whl", ".7z")
# Immutable historical ZIPs inherited verbatim from protected tag v7.1.1 (SHA256SUMS.txt).
LEGACY_V711_ARCHIVE_ALLOWLIST = {
    "archive/audits/amde130hp001_audit_evidence.zip",
    "archive/amde_v4_legacy_archive.zip",
    "reference/source_inputs/full.zip",
}
LEGACY_V711_LINK_ALLOWLIST = {
    ("docs/public/EXTERNAL_REVIEW_LOG.md", "URL"),
    ("docs/public/LAUNCH_COPY_EN.md", "docs/public/INDEPENDENT_REVIEW_GUIDE.md"),
    ("docs/public/LAUNCH_COPY_VI.md", "docs/public/INDEPENDENT_REVIEW_GUIDE.md"),
}

SECRET_PATTERNS = (
    ("github_pat", re.compile("github" + "_pat_[A-Za-z0-9_]{20,}")),
    ("github_token", re.compile("gh[pousr]" + "_[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile("AK" + "IA[0-9A-Z]{16}")),
    ("private_key", re.compile("-----BEGIN " + "(?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("openai_like", re.compile("\bsk-" + "[A-Za-z0-9]{24,}")),
    ("slack_token", re.compile("xo" + "x[baprs]-[A-Za-z0-9-]{16,}")),
)

MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def validate_branch_name(name: str) -> tuple[bool, str]:
    if name in REQUIRED_LONG_LIVED_BRANCHES:
        return True, "long-lived"
    for prefix in SHORT_LIVED_PREFIXES:
        if name.startswith(prefix):
            slug = name[len(prefix) :]
            if BRANCH_SLUG_RE.match(slug):
                return True, f"short-lived:{prefix}"
            return False, f"invalid slug after {prefix!r}: {slug!r}"
    return False, f"disallowed branch name: {name!r}"


def _git_lines(repo_root: pathlib.Path, *args: str) -> tuple[int, list[str]]:
    res = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return res.returncode, []
    return 0, [line for line in res.stdout.splitlines() if line.strip()]


def check_required_files(repo_root: pathlib.Path) -> list[str]:
    return [
        f"missing required governance file: {rel}"
        for rel in REQUIRED_GOVERNANCE_FILES
        if not (repo_root / rel).is_file()
    ]


def check_failure_knowledge(repo_root: pathlib.Path, *, require_records: bool = False) -> tuple[list[str], dict[str, Any]]:
    fk_root = repo_root / "failure-knowledge"
    errors: list[str] = []
    stats: dict[str, Any] = {"records_checked": 0, "prevention_rules_checked": 0, "status": "OK"}

    index_path = fk_root / "knowledge-index" / "INDEX.json"
    record_files = sorted(
        p
        for p in fk_root.rglob("*.json")
        if p.name != "failure-record.schema.json" and "knowledge-index" not in p.parts
    ) if fk_root.exists() else []

    if not record_files:
        if require_records:
            errors.append("no failure-knowledge JSON records found (required)")
            stats["status"] = "FAIL"
        else:
            stats["status"] = "SKELETON_ONLY"
        return errors, stats

    seen_ids: dict[str, str] = {}
    records_by_id: dict[str, dict[str, Any]] = {}
    for rf in record_files:
        rel = rf.relative_to(repo_root).as_posix()
        try:
            data = json.loads(rf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        if not isinstance(data, dict):
            errors.append(f"{rel}: root must be JSON object")
            continue
        stats["records_checked"] += 1
        for field in REQUIRED_FAILURE_FIELDS:
            if field not in data:
                errors.append(f"{rel}: missing required field {field!r}")
        fid = data.get("failure_id")
        if not isinstance(fid, str) or not FAILURE_ID_RE.match(fid):
            errors.append(f"{rel}: invalid failure_id {fid!r}")
        elif fid in seen_ids:
            errors.append(f"{rel}: duplicate failure_id {fid!r} (also in {seen_ids[fid]})")
        else:
            seen_ids[fid] = rel
            records_by_id[fid] = data

        if data.get("category") not in ALLOWED_CATEGORIES:
            errors.append(f"{rel}: invalid category {data.get('category')!r}")
        if data.get("evidence_class") not in ALLOWED_EVIDENCE_CLASSES:
            errors.append(f"{rel}: invalid evidence_class {data.get('evidence_class')!r}")
        if data.get("root_cause_confidence") not in ALLOWED_CONFIDENCE:
            errors.append(f"{rel}: invalid root_cause_confidence {data.get('root_cause_confidence')!r}")
        if data.get("lifecycle_state") not in ALLOWED_LIFECYCLE:
            errors.append(f"{rel}: invalid lifecycle_state {data.get('lifecycle_state')!r}")
        lrd = data.get("last_reviewed_date")
        if not isinstance(lrd, str) or not DATE_RE.match(lrd):
            errors.append(f"{rel}: invalid last_reviewed_date {lrd!r}")
        if not isinstance(data.get("related_commits_and_prs"), list):
            errors.append(f"{rel}: related_commits_and_prs must be a list")
        if not isinstance(data.get("evidence_links"), list) or not data.get("evidence_links"):
            errors.append(f"{rel}: evidence_links must be a non-empty list")
        if not isinstance(data.get("evidence_hashes"), dict):
            errors.append(f"{rel}: evidence_hashes must be an object")

        if data.get("prevention_rule") or data.get("category") == "prevention-rules":
            stats["prevention_rules_checked"] += 1
            if data.get("root_cause_confidence") != "VERIFIED":
                errors.append(
                    f"{rel}: prevention rule requires root_cause_confidence=VERIFIED "
                    f"(got {data.get('root_cause_confidence')!r})"
                )
            has_reg_test = bool(data.get("regression_test"))
            has_reason = bool(data.get("regression_test_unavailable_reason"))
            if not (has_reg_test or has_reason):
                errors.append(
                    f"{rel}: prevention rule requires regression_test or "
                    "regression_test_unavailable_reason"
                )

    if index_path.is_file():
        try:
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            idx_ids = {r.get("failure_id") for r in idx.get("records", []) if isinstance(r, dict)}
            actual_ids = set(records_by_id.keys())
            missing_in_idx = sorted(actual_ids - idx_ids)
            extra_in_idx = sorted(idx_ids - actual_ids)
            if missing_in_idx:
                errors.append(f"knowledge-index missing records: {missing_in_idx}")
            if extra_in_idx:
                errors.append(f"knowledge-index lists unknown records: {extra_in_idx}")
        except Exception as exc:
            errors.append(f"knowledge-index/INDEX.json invalid JSON: {exc}")
    elif require_records:
        errors.append("missing failure-knowledge/knowledge-index/INDEX.json")

    if errors:
        stats["status"] = "FAIL"
    return errors, stats


def check_markdown_links(repo_root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    roots = [repo_root / "docs", repo_root / "repository-governance", repo_root / "failure-knowledge", repo_root / "experiments"]
    md_files: list[pathlib.Path] = []
    if (repo_root / "README.md").is_file():
        md_files.append(repo_root / "README.md")
    for r in roots:
        if r.exists():
            md_files.extend(sorted(r.rglob("*.md")))
    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        for m in MD_LINK_RE.finditer(text):
            raw = m.group(1).strip()
            target = raw.split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "file://", "<")):
                continue
            resolved = (md.parent / target).resolve()
            rel_md = md.relative_to(repo_root).as_posix()
            if (rel_md, target) in LEGACY_V711_LINK_ALLOWLIST:
                continue
            if not resolved.exists():
                errors.append(f"broken relative link in {rel_md}: {target}")
    return errors


def check_secrets(repo_root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    scan_dirs = ("docs", "repository-governance", "failure-knowledge", "experiments", ".github")
    targets: list[pathlib.Path] = []
    for d in scan_dirs:
        p = repo_root / d
        if p.exists():
            targets.extend(sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in {".md", ".json", ".yaml", ".yml", ".csv", ".txt"}))
    for fp in targets:
        text = fp.read_text(encoding="utf-8", errors="replace")
        for label, pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"potential secret ({label}) in {fp.relative_to(repo_root).as_posix()}")
    return errors


def check_archive_binaries(repo_root: pathlib.Path) -> list[str]:
    rc, files = _git_lines(repo_root, "ls-files")
    if rc != 0:
        return ["UNAVAILABLE: git ls-files failed"]
    return [
        f"archive/binary artifact tracked in git: {f}"
        for f in files
        if f.lower().endswith(ARCHIVE_BINARY_SUFFIXES) and f not in LEGACY_V711_ARCHIVE_ALLOWLIST
    ]


def check_protected_tags(repo_root: pathlib.Path) -> tuple[list[str], str]:
    baseline_path = repo_root / "repository-governance" / "REPOSITORY_BASELINE.json"
    if not baseline_path.is_file():
        return ["missing repository-governance/REPOSITORY_BASELINE.json"], "FAIL"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    protected = baseline.get("protected_tags", {})
    rc, local_tags = _git_lines(repo_root, "tag", "-l")
    if rc != 0:
        return [], "UNAVAILABLE"
    if not local_tags:
        return [], "UNAVAILABLE_NO_TAGS_FETCHED"
    errors: list[str] = []
    for tag, expected_sha in protected.items():
        rc_t, out = _git_lines(repo_root, "rev-parse", f"refs/tags/{tag}^{{commit}}")
        if rc_t != 0 or not out:
            errors.append(f"missing protected tag: {tag}")
        elif out[0] != expected_sha:
            errors.append(f"protected tag {tag} moved: expected {expected_sha}, got {out[0]}")
    return errors, ("FAIL" if errors else "PASS")


def check_branches(repo_root: pathlib.Path, *, require: bool = False) -> tuple[list[str], str]:
    rc, refs = _git_lines(repo_root, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes/origin")
    if rc != 0 or not refs:
        msg = "UNAVAILABLE: git refs not accessible"
        return ([msg] if require else []), "UNAVAILABLE"
    names = set()
    for r in refs:
        if r == "refs/remotes/origin/HEAD":
            continue
        if r.startswith("refs/heads/"):
            names.add(r.removeprefix("refs/heads/"))
        elif r.startswith("refs/remotes/origin/"):
            names.add(r.removeprefix("refs/remotes/origin/"))
    missing = [b for b in REQUIRED_LONG_LIVED_BRANCHES if b not in names]
    if missing:
        if require:
            return [f"missing required long-lived branches: {missing}"], "FAIL"
        return [], f"UNAVAILABLE_IN_PARTIAL_CLONE (missing: {missing})"
    invalid = [n for n in sorted(names) if not validate_branch_name(n)[0]]
    if invalid:
        return [f"invalid branch names detected: {invalid}"], "FAIL"
    return [], "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AMDE V8 repository governance validator")
    parser.add_argument("--repo-root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--check-branches", action="store_true")
    parser.add_argument("--require-branches", action="store_true")
    parser.add_argument("--require-failure-records", action="store_true")
    parser.add_argument("--check-branch-name", type=str, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.check_branch_name is not None:
        ok, detail = validate_branch_name(args.check_branch_name)
        print(json.dumps({"branch": args.check_branch_name, "valid": ok, "detail": detail}))
        return 0 if ok else 1

    root = args.repo_root.resolve()
    errors: list[str] = []
    errors.extend(check_required_files(root))
    fk_errors, fk_stats = check_failure_knowledge(root, require_records=args.require_failure_records)
    errors.extend(fk_errors)
    errors.extend(check_markdown_links(root))
    errors.extend(check_secrets(root))
    bin_errs = check_archive_binaries(root)
    errors.extend(e for e in bin_errs if not e.startswith("UNAVAILABLE"))
    tag_errs, tag_status = check_protected_tags(root)
    errors.extend(tag_errs)

    branch_status = "SKIPPED"
    if args.check_branches or args.require_branches:
        b_errs, branch_status = check_branches(root, require=args.require_branches)
        errors.extend(b_errs)

    report = {
        "repo_root": str(root),
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
        "failure_knowledge": fk_stats,
        "protected_tags_status": tag_status,
        "branches_status": branch_status,
        "archive_binaries_status": "UNAVAILABLE" if any(e.startswith("UNAVAILABLE") for e in bin_errs) else ("FAIL" if bin_errs else "PASS"),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"GOVERNANCE_STATUS={report['status']} errors={len(errors)} fk={fk_stats['status']}({fk_stats['records_checked']}) tags={tag_status} branches={branch_status}")
        for err in errors:
            print(f"  - {err}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
