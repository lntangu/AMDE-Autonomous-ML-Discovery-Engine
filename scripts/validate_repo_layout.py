#!/usr/bin/env python3
"""Deterministic AMDE repository layout & structural hygiene validator (stdlib only).

Prevents structural regression without blocking legitimate new source, test, or doc files:
1. Explicit curated root file allowlist (no blind pass-through of historical V7.1.1 root files).
2. Relocation manifest validity, path safety, and relocated-file hash integrity.
3. Required navigation README/index in core top-level directories.
4. Zero hardcoded personal author paths in active `src/amde_v8/` modules.
5. Zero tracked cache/build artifacts outside explicit immutable receipt allowlists.
6. Relative Markdown links inside maintained root/directory READMEs resolve cleanly.
7. Immutable V7.1.1 root `SHA256SUMS.txt` byte-for-byte hash check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from urllib.parse import unquote

SCHEMA_VERSION = "amde-repo-layout-check/1.2.0"
ROOT_V711_MANIFEST_SHA256 = "aedc09d15b3b90a8f16ef4bc43e396c3847f929afa235c0566f67f8ee77bd986"
POLICY_REL = "manifests/research/RESEARCH_MANIFEST_POLICY.json"
RELOCATION_MANIFEST_REL = "manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json"

# Explicit curated root allowlist (18 strictly justified entrypoints/config/anchor files).
# Historical V7.1.1 reports, release docs, benchmarks, and legacy scripts belong in subdirectories
# and are tracked via manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json rather than remaining at root.
ALLOWED_ROOT_FILES: frozenset[str] = frozenset({
    ".gitattributes",
    ".gitignore",
    "AGENTS.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "MANIFEST.in",
    "README.md",
    "SECURITY.md",
    "SHA256SUMS.txt",
    "foundation_manifest.json",
    "pyproject.toml",
    "requirements-classic-ci.txt",
    "requirements-v8-ci.txt",
    "run_amde.py",
    "setup.py",
})
# Backward-compatible alias retained for callers importing the unlocked subset.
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
FENCE_RE = re.compile(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
MD_LINK_RE = re.compile(r"(!?)\[[^\]]*\]\(([^)\n]+)\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

# Extra maintained Markdown docs audited alongside README.md, directory indexes, and relocated .md destinations.
EXTRA_AUDITED_MARKDOWN_DOCS: tuple[str, ...] = (
    "docs/ARCHITECTURE.md",
    "docs/V7_ALPHA_COMPARISON.md",
    "docs/releases/REPOSITORY_LAYOUT_AND_ARCHIVE_INDEX.md",
    "reports/RUN_24_7_GUIDE.md",
    "reports/AMDE_V8_1_ROOT_CURATION_REPORT.md",
)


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
    v711_keys: set[str] | None = None,
    *,
    allowed_root: frozenset[str] = ALLOWED_ROOT_FILES,
) -> list[str]:
    """Enforce the explicit curated root allowlist (historical V7.1.1 membership alone is NOT permitted)."""
    _ = v711_keys  # Intentionally unused: prevents historical artifacts from staying/returning at root.
    errors: list[str] = []
    for name in sorted(root_files):
        if name in allowed_root:
            continue
        errors.append(
            f"unapproved root file: {name} (curated root allowlist permits {len(allowed_root)} files; "
            "place historical reports/docs/benchmarks/scripts under docs/, reports/, benchmarks/, archive/, or scripts/)"
        )
    return errors


def validate_relocation_manifest(repo_root: Path, tracked_set: set[str] | None = None) -> tuple[list[str], int]:
    """Validate manifests/v7.5/V7_1_1_ROOT_RELOCATIONS.json and relocated-file hashes via canonical verifier helper."""
    root = repo_root.resolve()
    policy_path = root / Path(*POLICY_REL.split("/"))
    if not policy_path.is_file():
        return [], 0
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"invalid policy JSON {POLICY_REL}: {exc}"], 0
    if "relocation_manifest" not in policy:
        return [], 0

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from scripts.aim_ultra.verify_research_manifest import load_and_validate_relocations
    except Exception:
        # Fallback if running validator against a synthetic temporary repo root without scripts/ copied.
        self_root = Path(__file__).resolve().parents[1]
        if str(self_root) not in sys.path:
            sys.path.insert(0, str(self_root))
        from scripts.aim_ultra.verify_research_manifest import load_and_validate_relocations

    expected_rel_sha = str(policy.get("release_manifest_sha256", ROOT_V711_MANIFEST_SHA256)).lower()
    reloc_map, reloc_errs, _ = load_and_validate_relocations(root, policy, expected_rel_sha=expected_rel_sha)
    errors = list(reloc_errs)
    for hist, spec in sorted(reloc_map.items()):
        curr = spec["current_path"]
        src = root / Path(*hist.split("/"))
        dst = root / Path(*curr.split("/"))
        if src.exists() or src.is_symlink():
            errors.append(f"relocated historical root path still exists: {hist}")
        if tracked_set is not None and hist in tracked_set:
            errors.append(f"relocated historical root path still tracked: {hist}")
        if not dst.is_file() or dst.is_symlink():
            errors.append(f"relocated destination missing or symlink: {curr}")
            continue
        actual_sha = _sha256_file(dst)
        if actual_sha != spec["current_sha256"]:
            errors.append(
                f"relocated file digest mismatch for {curr}: expected={spec['current_sha256']}, actual={actual_sha}"
            )
    return errors, len(reloc_map)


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


def _github_heading_slug(heading: str) -> str:
    """Compute a GFM-compatible heading anchor slug (preserving double spaces -> '--')."""
    h = re.sub(r"`([^`]*)`", r"\1", heading)
    h = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", h)
    h = re.sub(r"<[^>]+>", "", h)
    h = h.strip().lower()
    h = re.sub(r"[^\w\s-]", "", h, flags=re.UNICODE)
    return h.replace(" ", "-")


def _extract_markdown_anchors(md_path: Path) -> set[str]:
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    text = FENCE_RE.sub("", md_path.read_text(encoding="utf-8", errors="ignore"))
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if not m:
            continue
        base = _github_heading_slug(m.group(2))
        if not base:
            continue
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        anchors.add(base if cnt == 0 else f"{base}-{cnt}")
    for am in re.finditer(r'<a\s+(?:id|name)=["\']([^"\']+)["\']', text, flags=re.IGNORECASE):
        anchors.add(am.group(1).lower())
    return anchors


def _collect_exact_case_paths(repo_root: Path) -> tuple[set[str], set[str], dict[str, str]]:
    exact_files: set[str] = set()
    exact_dirs: set[str] = set()
    lower_to_exact: dict[str, str] = {}
    for cur_dir, dirs, files in os.walk(repo_root):
        if ".git" in dirs:
            dirs.remove(".git")
        cur_p = Path(cur_dir)
        if cur_p != repo_root:
            rel_d = cur_p.relative_to(repo_root).as_posix()
            exact_dirs.add(rel_d)
            lower_to_exact[rel_d.lower()] = rel_d
        for fname in files:
            rel_f = (cur_p / fname).relative_to(repo_root).as_posix()
            exact_files.add(rel_f)
            lower_to_exact[rel_f.lower()] = rel_f
    return exact_files, exact_dirs, lower_to_exact


def validate_markdown_links_strict(
    repo_root: Path,
    extra_docs: tuple[str, ...] = EXTRA_AUDITED_MARKDOWN_DOCS,
) -> dict[str, Any]:
    """Audit internal Markdown links with exact filesystem casing, root-relative safety, images, and GFM anchors.

    External URLs (http/https/mailto/file/data) are classified separately and never fail offline checks.
    Covers README.md, core directory indexes, all relocated .md destinations, and maintained migration docs.
    """
    root = repo_root.resolve()
    exact_files, exact_dirs, lower_to_exact = _collect_exact_case_paths(root)
    anchor_cache: dict[str, set[str]] = {}

    def _anchors_for(rel_md: str) -> set[str]:
        if rel_md not in anchor_cache:
            anchor_cache[rel_md] = _extract_markdown_anchors(root / rel_md)
        return anchor_cache[rel_md]

    target_rels: set[str] = set()
    if (root / "README.md").is_file():
        target_rels.add("README.md")
    for d in REQUIRED_DIR_INDEXES:
        for name in INDEX_FILENAMES:
            rel_idx = f"{d}/{name}"
            if rel_idx in exact_files:
                target_rels.add(rel_idx)
    for rel_extra in extra_docs:
        if rel_extra in exact_files:
            target_rels.add(rel_extra)
    reloc_path = root / Path(*RELOCATION_MANIFEST_REL.split("/"))
    if reloc_path.is_file():
        try:
            reloc_doc = json.loads(reloc_path.read_text(encoding="utf-8"))
            for item in reloc_doc.get("relocations", []):
                curr = str(item.get("current_path", ""))
                if curr.lower().endswith(".md") and curr in exact_files:
                    target_rels.add(curr)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass

    errors: list[str] = []
    checked_internal = 0
    external_count = 0
    for rel_md in sorted(target_rels):
        md_path = root / rel_md
        txt = FENCE_RE.sub("", md_path.read_text(encoding="utf-8", errors="ignore"))
        txt = INLINE_CODE_RE.sub("", txt)
        for m in MD_LINK_RE.finditer(txt):
            is_img = bool(m.group(1))
            raw_tgt = m.group(2).strip()
            if " " in raw_tgt and not raw_tgt.startswith("<"):
                raw_tgt = raw_tgt.split(None, 1)[0]
            if raw_tgt.startswith("<") and raw_tgt.endswith(">"):
                raw_tgt = raw_tgt[1:-1].strip()
            if not raw_tgt:
                continue
            if raw_tgt.startswith(("http://", "https://", "mailto:", "file://", "data:")):
                external_count += 1
                continue
            if "<" in raw_tgt or ">" in raw_tgt or "*" in raw_tgt:
                continue
            checked_internal += 1
            if raw_tgt.startswith("#"):
                frag = unquote(raw_tgt[1:]).lower()
                if frag and frag not in _anchors_for(rel_md):
                    errors.append(f"broken anchor in {rel_md}: {raw_tgt} (missing heading anchor #{frag})")
                continue
            if "#" in raw_tgt:
                path_part, frag = raw_tgt.split("#", 1)
                frag = unquote(frag).lower()
            else:
                path_part, frag = raw_tgt, ""
            path_part = unquote(path_part)
            if path_part.startswith("/"):
                norm_rel = os.path.normpath(path_part.lstrip("/")).replace("\\", "/")
                if norm_rel.startswith("..") or norm_rel == ".":
                    errors.append(f"escaping root-relative link in {rel_md}: {raw_tgt}")
                    continue
                resolved_rel = norm_rel
            else:
                combined = (md_path.parent / path_part).as_posix()
                resolved_abs = os.path.normpath(combined)
                try:
                    resolved_rel = Path(resolved_abs).relative_to(root).as_posix()
                except ValueError:
                    errors.append(f"escaping relative link in {rel_md}: {raw_tgt}")
                    continue
            if resolved_rel == ".":
                continue
            is_file = resolved_rel in exact_files
            is_dir = resolved_rel in exact_dirs
            if not is_file and not is_dir:
                ci_actual = lower_to_exact.get(resolved_rel.lower())
                if ci_actual:
                    errors.append(
                        f"case-mismatched internal link in {rel_md}: {raw_tgt} (resolved={resolved_rel}, actual={ci_actual})"
                    )
                else:
                    errors.append(f"broken relative link in {rel_md}: {raw_tgt} (resolved={resolved_rel})")
                continue
            if is_img and not is_file:
                errors.append(f"image link resolves to directory in {rel_md}: {raw_tgt} (resolved={resolved_rel})")
                continue
            if frag and is_file and resolved_rel.lower().endswith(".md"):
                if frag not in _anchors_for(resolved_rel):
                    errors.append(
                        f"broken anchor in {rel_md}: {raw_tgt} (target={resolved_rel}, missing heading anchor #{frag})"
                    )

    return {
        "docs_audited": len(target_rels),
        "checked_internal": checked_internal,
        "external_count": external_count,
        "errors": errors,
    }


def validate_core_readme_links(repo_root: Path) -> list[str]:
    return validate_markdown_links_strict(repo_root)["errors"]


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
    reloc_count = 0
    if not git_ok:
        errors.append("UNAVAILABLE: git ls-files failed")
        root_files: list[str] = []
        errors.extend(validate_required_dir_indexes(root))
        reloc_errs, reloc_count = validate_relocation_manifest(root)
        errors.extend(reloc_errs)
    else:
        tracked_set = set(tracked)
        root_files = [f for f in tracked if "/" not in f]
        errors.extend(validate_root_allowlist(root_files, v711_keys))
        errors.extend(validate_no_generated_tracked(tracked))
        errors.extend(validate_required_dir_indexes(root, tracked_set=tracked_set))
        reloc_errs, reloc_count = validate_relocation_manifest(root, tracked_set=tracked_set)
        errors.extend(reloc_errs)

    errors.extend(validate_no_personal_paths_in_v8_src(root))
    link_audit = validate_markdown_links_strict(root)
    errors.extend(link_audit["errors"])

    return {
        "schema": SCHEMA_VERSION,
        "repo_root": str(root),
        "status": "PASS" if not errors else "FAIL",
        "error_count": len(errors),
        "errors": errors,
        "tracked_count": len(tracked),
        "root_files_count": len(root_files),
        "allowed_root_files_count": len(ALLOWED_ROOT_FILES),
        "relocated_entries_count": reloc_count,
        "markdown_docs_audited": link_audit["docs_audited"],
        "markdown_links_checked": link_audit["checked_internal"],
        "external_links_skipped": link_audit["external_count"],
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
