#!/usr/bin/env python3
"""Deterministic AMDE repository layout & structural hygiene validator (stdlib only).

Prevents structural regression without blocking legitimate new source, test, or doc files:
1. Root file allowlist: only V7.1.1-locked root files + declared active root entrypoints.
2. Required navigation README/index in core top-level directories.
3. Zero hardcoded personal author paths in active `src/amde_v8/` modules.
4. Zero tracked cache/build artifacts outside explicit immutable receipt allowlists.
5. Relative Markdown links inside maintained root/directory READMEs resolve cleanly.
6. Immutable V7.1.1 root `SHA256SUMS.txt` byte-for-byte hash check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

SCHEMA_VERSION = "amde-repo-layout-check/1.0.0"
ROOT_V711_MANIFEST_SHA256 = "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986"

# Active root files intentionally outside the historical V7.1.1 SHA256SUMS.txt lock.
ALLOWED_UNLOCKED_ROOT_FILES: frozenset[str] = frozenset({
    "AGENTS.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "foundation_manifest.json",
    "requirements-classic-ci.txt",
    "requirements-v8-ci.txt",
})

REQUIRED_DIR_INDEXES: tuple[str, ...] = (
    "src",
    "tests",
    "benchmarks",
    "evidence",
    "reports",
    "docs",
    "manifests",
    "archive",
    "experiments",
    "scripts",
    "rust",
    "results",
    "repository-governance",
    "research",
    "failure-knowledge",
)

INDEX_FILENAMES: tuple[str, ...] = ("README.md", "INDEX.md", "ARCHIVE_INDEX.md")

GENERATED_RE = re.compile(
    r"(__pycache__/|\.pyc$|\.pyo$|\.pytest_cache/|\.ruff_cache/|\.mypy_cache/|"
    r"\.egg-info/|^dist/|^build/|\.DS_Store$|Thumbs\.db$|\.tmp$|\.bak$|\.venv/|^venv/|\.log$)"
)
ALLOWED_GENERATED_EXACT_PREFIXES: tuple[str, ...] = (
    "results/arena/",
)

PERSONAL_PATH_RE = re.compile(r"(/home/lnta\b|/mnt/c/Users/|C:\\\\Users\\\\Admin\b|C:/Users/Admin\b)")
MD_LINK_RE = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_manifest_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.is_file():
        return keys
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            keys.add(parts[1].lstrip("*").strip().replace("\\", "/"))
    return keys


def _git_ls_files(repo_root: Path) -> tuple[bool, list[str]]:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if res.returncode != 0:
        return False, []
    return True, [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def validate_root_allowlist(
    root_files: list[str],
    v711_keys: set[str],
    *,
    allowed_unlocked: frozenset[str] = ALLOWED_UNLOCKED_ROOT_FILES,
) -> list[str]:
    errors: list[str] = []
    for name in sorted(root_files):
        if name == "SHA256SUMS.txt" or name in v711_keys or name in allowed_unlocked:
            continue
        errors.append(
            f"unapproved root file: {name} (place under src/, docs/, scripts/, tests/, manifests/, or update layout policy)"
        )
    return errors


def validate_required_dir_indexes(
    repo_root: Path,
    dirs: tuple[str, ...] = REQUIRED_DIR_INDEXES,
    *,
    tracked_set: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    for d in dirs:
        dp = repo_root / d
        if not dp.is_dir():
            errors.append(f"missing core directory: {d}/")
            continue
        if tracked_set is not None:
            has_idx = any(f"{d}/{name}" in tracked_set for name in INDEX_FILENAMES)
        else:
            has_idx = any((dp / name).is_file() for name in INDEX_FILENAMES)
        if not has_idx:
            errors.append(f"missing navigation README/index in core directory: {d}/")
    return errors


def validate_no_generated_tracked(tracked: list[str]) -> list[str]:
    errors: list[str] = []
    for rel in sorted(tracked):
        if GENERATED_RE.search(rel):
            if rel.endswith("evaluation.log") and rel.startswith(ALLOWED_GENERATED_EXACT_PREFIXES):
                continue
            errors.append(f"tracked generated/cache artifact: {rel}")
    return errors


def validate_no_personal_paths_in_v8_src(repo_root: Path) -> list[str]:
    base = repo_root / "src" / "amde_v8"
    if not base.is_dir():
        return []
    errors: list[str] = []
    for py in sorted(base.rglob("*.py")):
        rel = py.relative_to(repo_root).as_posix()
        for lineno, line in enumerate(py.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            m = PERSONAL_PATH_RE.search(line)
            if m:
                errors.append(f"hardcoded personal path in {rel}:{lineno}: {m.group(0)}")
    return errors


def validate_core_readme_links(repo_root: Path) -> list[str]:
    errors: list[str] = []
    targets: list[Path] = []
    if (repo_root / "README.md").is_file():
        targets.append(repo_root / "README.md")
    for d in REQUIRED_DIR_INDEXES:
        for name in INDEX_FILENAMES:
            p = repo_root / d / name
            if p.is_file():
                targets.append(p)
    for md in targets:
        txt = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8", errors="ignore"), flags=re.DOTALL)
        rel_md = md.relative_to(repo_root).as_posix()
        for m in MD_LINK_RE.finditer(txt):
            tgt = m.group(1).strip()
            if tgt.startswith(("http://", "https://", "mailto:", "file://", "<")) or "<" in tgt or "*" in tgt:
                continue
            resolved = (md.parent / tgt).resolve()
            try:
                resolved.relative_to(repo_root.resolve())
                if not resolved.exists():
                    errors.append(f"broken relative link in {rel_md}: {tgt}")
            except ValueError:
                errors.append(f"escaping relative link in {rel_md}: {tgt}")
    return errors


def run_validation(repo_root: Path, *, check_v711_hash: bool = True) -> dict[str, Any]:
    root = repo_root.resolve()
    errors: list[str] = []

    sums_path = root / "SHA256SUMS.txt"
    v711_keys = _parse_manifest_keys(sums_path)
    if check_v711_hash:
        if not sums_path.is_file():
            errors.append("missing immutable root SHA256SUMS.txt")
        else:
            actual_sha = _sha256_file(sums_path)
            if actual_sha != ROOT_V711_MANIFEST_SHA256:
                errors.append(
                    f"immutable root SHA256SUMS.txt hash changed: expected={ROOT_V711_MANIFEST_SHA256}, actual={actual_sha}"
                )

    git_ok, tracked = _git_ls_files(root)
    if not git_ok:
        errors.append("UNAVAILABLE: git ls-files failed")
        root_files: list[str] = []
        errors.extend(validate_required_dir_indexes(root))
    else:
        root_files = [f for f in tracked if "/" not in f]
        errors.extend(validate_root_allowlist(root_files, v711_keys))
        errors.extend(validate_no_generated_tracked(tracked))
        errors.extend(validate_required_dir_indexes(root, tracked_set=set(tracked)))

    errors.extend(validate_no_personal_paths_in_v8_src(root))
    errors.extend(validate_core_readme_links(root))

    return {
        "schema": SCHEMA_VERSION,
        "repo_root": str(root),
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
        "tracked_count": len(tracked),
        "root_files_count": len(root_files),
        "v711_manifest_entries": len(v711_keys),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate AMDE repository layout and structural hygiene.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = run_validation(args.repo_root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"REPO_LAYOUT_STATUS={report['status']} errors={report['error_count']} "
            f"tracked={report['tracked_count']} root_files={report['root_files_count']}"
        )
        for err in report["errors"]:
            print(f"  - {err}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
