#!/usr/bin/env python3
"""Strict V7.5 dual-anchor & PR-merge-aware provenance verifier.

Supports five explicit verification modes without weakening V7.1.1 checks or
altering protected `SHA256SUMS.txt`:
  - `branch`:      Feature-branch push / PR head (root `SHA256SUMS.txt` == V7.1.1 `aedc09d1...`).
  - `pr-merge`:    GitHub synthetic PR merge commit (`merge_sha` has exact parents
                   `[base_sha, head_sha]`; verifies immutable `v7.1.1` tag,
                   target `base_sha` release manifest, feature `head_sha` manifest,
                   exact PR #37/#38 base-inherited overlap contract, reconciled
                   `README.md`, V7.5 deltas, research manifest, and rejects any
                   malicious merge edit absent from both `base_sha` and `head_sha`).
  - `post-merge`:  Merged integration branch retaining target-base release manifest.
  - `release-tag`: Release tag ancestry anchor (same strict dual-anchor invariants
                   as `post-merge`, plus immutable historical tag verification).
  - `auto`:        Defaults to `branch` (or `pr-merge` only when all three explicit
                   merge SHAs are provided via CLI flags).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.aim_ultra.verify_research_manifest import (  # noqa: E402
    _is_safe_relpath,
    _notebook_canonical_sha256,
    _sha256_crlf,
    _sha256_file,
    _sha256_lf,
    git_ls_files_z,
    load_and_validate_relocations,
    load_policy,
    parse_manifest_file,
)

DELTA_REL = "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"
DEFAULT_HISTORICAL_TAG = "v7.1.1"
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}


def _resolve_git_cmd(root: Path, *args: str) -> list[str]:
    """Build git argv, honoring cross-OS Windows `.git` translation if needed."""
    dot_git = root / ".git"
    if os.name == "posix" and dot_git.is_file():
        from scripts.aim_ultra.verify_research_manifest import _translate_windows_gitdir_for_posix

        translated = _translate_windows_gitdir_for_posix(root)
        if translated is not None:
            return ["git", f"--git-dir={translated}", f"--work-tree={root}", *args]
    return ["git", *args]


def _git_bytes(root: Path, *args: str) -> bytes:
    proc = subprocess.run(
        _resolve_git_cmd(root, *args),
        cwd=root,
        env=_clean_git_env(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _git_show_blob(root: Path, rev: str, relpath: str) -> bytes:
    return _git_bytes(root, "show", f"{rev}:{relpath}")


def _git_tree_blobs(root: Path, rev: str) -> dict[str, str]:
    """Return `{posix_relpath: git_blob_oid}` for a commit/tag tree."""
    raw = _git_bytes(root, "ls-tree", "-r", "-z", rev)
    out: dict[str, str] = {}
    for rec in raw.split(b"\x00"):
        if not rec:
            continue
        meta, path_b = rec.split(b"\t", 1)
        parts = meta.decode("ascii").split(" ")
        if len(parts) >= 3:
            out[path_b.decode("utf-8")] = parts[2]
    return out


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_manifest_bytes(data: bytes, root_resolved: Path, label: str) -> tuple[dict[str, str], list[str]]:
    entries: dict[str, str] = {}
    errs: list[str] = []
    checked_dirs: dict[str, bool] = {}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return entries, [f"{label}_utf8_error:{exc}"]
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errs.append(f"{label}_malformed_line:{lineno}")
            continue
        digest, rel = parts
        digest_l = digest.lower()
        if not _HEX64_RE.fullmatch(digest_l):
            errs.append(f"{label}_bad_sha256:{lineno}:{rel}")
            continue
        safe, reason = _is_safe_relpath(rel, root_resolved, checked_dirs)
        if not safe:
            errs.append(f"{label}_unsafe_path:{rel}:{reason}")
            continue
        if rel in entries:
            errs.append(f"{label}_duplicate_entry:{rel}")
            continue
        entries[rel] = digest_l
    return entries, errs


def _matches_digest(path: Path, exp: str, *, allow_notebook: bool = False) -> tuple[bool, str]:
    act = _sha256_file(path)
    if (
        act == exp
        or _sha256_lf(path) == exp
        or _sha256_crlf(path) == exp
        or (allow_notebook and path.suffix == ".ipynb" and _notebook_canonical_sha256(path) == exp)
    ):
        return True, act
    return False, act


def _validate_delta_doc(
    delta_doc: dict[str, Any],
    expected_rel_sha: str,
) -> tuple[dict[str, dict[str, str]], dict[str, Any], list[str]]:
    errors: list[str] = []
    if delta_doc.get("unexpected_deltas"):
        errors.append(f"delta_manifest_lists_unexpected:{delta_doc['unexpected_deltas']}")
    delta_manifest_sha = str(delta_doc.get("v7_1_1_manifest_sha256", "")).lower()
    if delta_manifest_sha != expected_rel_sha:
        errors.append("delta_manifest_release_sha_mismatch")

    allowed_deltas: dict[str, dict[str, str]] = {}
    for item in delta_doc.get("v7_5_intentional_deltas", []):
        path_s = str(item.get("path", ""))
        v711_sha = str(item.get("v7_1_1_sha256", "")).lower()
        v75_sha = str(item.get("v7_5_sha256", "")).lower()
        if not path_s or not _HEX64_RE.fullmatch(v711_sha) or not _HEX64_RE.fullmatch(v75_sha):
            errors.append(f"malformed_delta_entry:{item!r}")
            continue
        if path_s in allowed_deltas:
            errors.append(f"duplicate_delta_entry:{path_s}")
            continue
        allowed_deltas[path_s] = {"v7_1_1_sha256": v711_sha, "v7_5_sha256": v75_sha}

    base_anchor = delta_doc.get("release_base_anchor")
    if base_anchor is None:
        base_anchor = {}
    elif not isinstance(base_anchor, dict):
        errors.append("malformed_release_base_anchor")
        base_anchor = {}
    return allowed_deltas, base_anchor, errors


def verify_v7_5_provenance(
    root: Path = REPO_ROOT,
    delta_rel: str = DELTA_REL,
    *,
    mode: str = "auto",
    base_sha: str | None = None,
    head_sha: str | None = None,
    merge_sha: str | None = None,
    historical_tag: str = DEFAULT_HISTORICAL_TAG,
) -> dict[str, Any]:
    root_resolved = root.resolve()
    errors: list[str] = []

    if mode not in ("auto", "branch", "pr-merge", "post-merge", "release-tag"):
        return {"passed": False, "error_count": 1, "errors": [f"unsupported_mode:{mode}"]}

    if mode == "auto":
        if base_sha or head_sha or merge_sha:
            mode = "pr-merge"
        else:
            mode = "branch"

    if not historical_tag or historical_tag.startswith("-") or ".." in historical_tag or not _SAFE_REF_RE.fullmatch(historical_tag):
        return {"passed": False, "mode": mode, "error_count": 1, "errors": [f"unsafe_historical_tag:{historical_tag!r}"]}

    policy = load_policy(root_resolved)
    rel_manifest_rel = str(policy["release_manifest"])
    res_manifest_rel = str(policy["research_manifest"])
    rel_manifest_path = root_resolved / Path(*rel_manifest_rel.split("/"))
    res_manifest_path = root_resolved / Path(*res_manifest_rel.split("/"))

    delta_parts = Path(delta_rel)
    if (
        delta_parts.is_absolute()
        or bool(delta_parts.drive)
        or bool(delta_parts.root)
        or ":" in delta_rel
        or ".." in delta_parts.parts
        or "\\" in delta_rel
    ):
        return {"passed": False, "mode": mode, "error_count": 1, "errors": [f"unsafe_delta_relpath:{delta_rel}"]}
    delta_path = root_resolved / Path(*delta_rel.split("/"))
    expected_rel_sha = str(policy["release_manifest_sha256"]).lower()

    delta_safe, delta_reason = _is_safe_relpath(delta_rel, root_resolved)
    if not delta_safe or not delta_path.is_file():
        return {"passed": False, "mode": mode, "error_count": 1, "errors": [f"delta_manifest_missing_or_symlink:{delta_rel}:{delta_reason}"]}

    try:
        delta_doc = json.loads(delta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"passed": False, "mode": mode, "error_count": 1, "errors": [f"invalid_delta_manifest_json:{exc}"]}

    allowed_deltas, base_anchor, delta_errs = _validate_delta_doc(delta_doc, expected_rel_sha)
    errors.extend(delta_errs)

    actual_rel_sha = _sha256_file(rel_manifest_path) if (rel_manifest_path.is_file() and not rel_manifest_path.is_symlink()) else ""

    # Immutable historical V7.1.1 tag check (whenever historical tag is present in repo).
    historical_tag_verified = False
    v711_tag_entries: dict[str, str] | None = None
    try:
        _git_bytes(root_resolved, "rev-parse", "--verify", f"{historical_tag}^{{commit}}")
        v711_tag_bytes = _git_show_blob(root_resolved, historical_tag, rel_manifest_rel)
        v711_tag_sha = _sha256_bytes(v711_tag_bytes)
        if v711_tag_sha != expected_rel_sha:
            errors.append(f"historical_tag_manifest_sha_mismatch: expected={expected_rel_sha}, actual={v711_tag_sha}")
        else:
            historical_tag_verified = True
        v711_tag_entries, tag_errs = _parse_manifest_bytes(v711_tag_bytes, root_resolved, "v711_tag")
        errors.extend(tag_errs)
    except RuntimeError as exc:
        if mode in ("pr-merge", "post-merge", "release-tag"):
            errors.append(f"historical_tag_unavailable:{historical_tag}:{exc}")

    res_entries, res_errs = parse_manifest_file(res_manifest_path, root_resolved, "research")
    errors.extend(res_errs)
    reloc_map, reloc_errs, reloc_summary = load_and_validate_relocations(
        root_resolved, policy, expected_rel_sha=expected_rel_sha
    )
    errors.extend(reloc_errs)
    for hist in sorted(set(reloc_map) & set(allowed_deltas)):
        errors.append(f"relocation_overlaps_v75_delta:{hist}")

    self_excl = set(policy["permitted_self_referential_exclusions"])
    tracked = set(git_ls_files_z(root_resolved))
    effective_tracked = tracked - self_excl

    def _verify_relocated_set(
        ref_entries: dict[str, str],
        *,
        res_map: dict[str, str],
    ) -> tuple[dict[str, str], int, int, list[str]]:
        """Map historical release keys -> current canonical paths and verify disk/manifest invariants."""
        effective_entries: dict[str, str] = {}
        unrelocated_ci: dict[str, str] = {}
        for k, v in ref_entries.items():
            if k not in reloc_map:
                effective_entries[k] = v
                unrelocated_ci[k.lower()] = k
        res_ci = {k.lower(): k for k in res_map}
        exact_ok = 0
        delta_ok = 0
        verified_hist: list[str] = []
        for hist, spec in sorted(reloc_map.items()):
            curr = spec["current_path"]
            if hist not in ref_entries:
                errors.append(f"relocation_unknown_historical_path:{hist}")
                continue
            exp_hist = ref_entries[hist]
            if spec["historical_sha256"] != exp_hist:
                errors.append(
                    f"relocation_historical_sha_mismatch:{hist}: expected={exp_hist}, actual={spec['historical_sha256']}"
                )
                continue
            if v711_tag_entries is not None and v711_tag_entries.get(hist) != spec["historical_sha256"]:
                errors.append(f"relocation_tag_sha_mismatch:{hist}")
                continue
            if curr.lower() in unrelocated_ci:
                errors.append(f"relocation_dest_collides_with_release:{curr}:{unrelocated_ci[curr.lower()]}")
                continue
            if curr.lower() in res_ci:
                errors.append(f"relocation_dest_collides_with_research:{curr}:{res_ci[curr.lower()]}")
                continue
            if hist in tracked:
                errors.append(f"relocation_source_still_tracked:{hist}")
            src_p = root_resolved / Path(*hist.split("/"))
            if src_p.exists() or src_p.is_symlink():
                errors.append(f"relocation_source_still_exists:{hist}")
            effective_entries[curr] = exp_hist
            if curr not in tracked:
                errors.append(f"relocation_dest_not_tracked:{curr}")
            dst_p = root_resolved / Path(*curr.split("/"))
            if not dst_p.is_file() or dst_p.is_symlink():
                errors.append(f"relocation_dest_missing_or_symlink:{curr}")
                continue
            if spec["migration_type"] == "EXACT_MOVE":
                ok, act = _matches_digest(dst_p, exp_hist, allow_notebook=True)
                if not ok:
                    errors.append(
                        f"relocation_exact_move_disk_sha_mismatch:{hist}->{curr}: expected={exp_hist}, actual={act}"
                    )
                else:
                    exact_ok += 1
                    verified_hist.append(hist)
            else:
                act = _sha256_file(dst_p)
                if act != spec["current_sha256"]:
                    errors.append(
                        f"relocation_delta_disk_sha_mismatch:{hist}->{curr}: expected={spec['current_sha256']}, actual={act}"
                    )
                else:
                    delta_ok += 1
                    verified_hist.append(hist)
        return effective_entries, exact_ok, delta_ok, verified_hist

    # Branch mode: strict immutable V7.1.1 SHA256SUMS.txt on working tree.
    if mode == "branch":
        if actual_rel_sha != expected_rel_sha:
            errors.append(f"release_manifest_sha_mismatch: expected={expected_rel_sha}, actual={actual_rel_sha}")
        rel_entries, rel_errs = parse_manifest_file(rel_manifest_path, root_resolved, "release")
        errors.extend(rel_errs)

        effective_rel_entries, reloc_exact_ok, reloc_delta_ok, verified_relocs = _verify_relocated_set(
            rel_entries, res_map=res_entries
        )

        overlap = sorted(set(effective_rel_entries) & set(res_entries))
        union = set(effective_rel_entries) | set(res_entries)
        missing = sorted(effective_tracked - union)
        extra = sorted(union - effective_tracked)
        if overlap:
            errors.append(f"overlap:{overlap[:10]}")
        if missing:
            errors.append(f"missing_from_union:{missing[:10]}")
        if extra:
            errors.append(f"extra_in_union:{extra[:10]}")

        unchanged_count = 0
        verified_deltas: list[str] = []
        for rel, exp in sorted(rel_entries.items()):
            if rel in reloc_map:
                continue
            p = root_resolved / Path(*rel.split("/"))
            if not p.is_file() or p.is_symlink():
                errors.append(f"release_missing_or_symlink:{rel}")
                continue
            act = _sha256_file(p)
            if rel in allowed_deltas:
                d = allowed_deltas[rel]
                if d["v7_1_1_sha256"] != exp:
                    errors.append(f"delta_v711_sha_mismatch:{rel}")
                elif act != d["v7_5_sha256"]:
                    errors.append(f"delta_v75_sha_mismatch:{rel}: expected={d['v7_5_sha256']}, actual={act}")
                else:
                    verified_deltas.append(rel)
                continue
            ok, _ = _matches_digest(p, exp, allow_notebook=True)
            if ok:
                unchanged_count += 1
            else:
                errors.append(f"unexpected_release_sha_mismatch:{rel}: expected={exp}, actual={act}")

        unused_deltas = sorted(set(allowed_deltas) - set(verified_deltas))
        if unused_deltas:
            errors.append(f"unused_delta_entries:{unused_deltas}")

        for rel, exp in sorted(res_entries.items()):
            p = root_resolved / Path(*rel.split("/"))
            if not p.is_file() or p.is_symlink():
                errors.append(f"research_missing_or_symlink:{rel}")
                continue
            act = _sha256_file(p)
            if act != exp:
                errors.append(f"research_sha_mismatch:{rel}: expected={exp}, actual={act}")

        return {
            "passed": len(errors) == 0,
            "mode": mode,
            "historical_tag": historical_tag,
            "historical_tag_verified": historical_tag_verified,
            "release_manifest_sha256_actual": actual_rel_sha,
            "release_manifest_byte_identical": actual_rel_sha == expected_rel_sha,
            "v7_1_1_total_entries": len(rel_entries),
            "v7_1_1_unchanged_count": unchanged_count,
            "v7_1_1_relocated_count": len(verified_relocs),
            "v7_1_1_exact_move_count": reloc_exact_ok,
            "v7_1_1_relocated_with_delta_count": reloc_delta_ok,
            "relocation_manifest": reloc_summary["relocation_manifest"],
            "v7_5_verified_deltas": verified_deltas,
            "research_entry_count": len(res_entries),
            "tracked_count": len(tracked),
            "overlap_count": len(overlap),
            "missing_count": len(missing),
            "extra_count": len(extra),
            "error_count": len(errors),
            "errors": errors,
        }

    # Merge-aware modes: `pr-merge`, `post-merge`, `release-tag`.
    expected_base_manifest_sha = str(base_anchor.get("manifest_sha256", "")).lower()
    declared_base_only_raw = base_anchor.get("base_only_entries", {})
    declared_base_modified_raw = base_anchor.get("base_modified_entries", {})
    if not _HEX64_RE.fullmatch(expected_base_manifest_sha):
        errors.append("missing_or_invalid_release_base_anchor_manifest_sha256")
    if not isinstance(declared_base_only_raw, dict):
        errors.append("malformed_base_only_entries")
        declared_base_only_raw = {}
    if not isinstance(declared_base_modified_raw, dict):
        errors.append("malformed_base_modified_entries")
        declared_base_modified_raw = {}

    declared_base_only: dict[str, str] = {}
    for k, v in declared_base_only_raw.items():
        vs = str(v).lower()
        if not _HEX64_RE.fullmatch(vs):
            errors.append(f"malformed_base_only_entry:{k}")
        else:
            declared_base_only[str(k)] = vs

    if actual_rel_sha != expected_base_manifest_sha:
        errors.append(
            f"target_release_manifest_sha_mismatch: expected={expected_base_manifest_sha}, actual={actual_rel_sha}"
        )

    base_entries, base_errs = parse_manifest_file(rel_manifest_path, root_resolved, "release_base")
    errors.extend(base_errs)

    if mode == "pr-merge":
        for label, val in (("base_sha", base_sha), ("head_sha", head_sha), ("merge_sha", merge_sha)):
            if not val or not _HEX40_RE.fullmatch(val):
                errors.append(f"invalid_or_missing_{label}:{val!r}")
        if not any(e.startswith("invalid_or_missing_") for e in errors):
            assert base_sha and head_sha and merge_sha
            try:
                head_oid = _git_bytes(root_resolved, "rev-parse", "HEAD").decode("ascii").strip()
                if head_oid != merge_sha:
                    errors.append(f"checked_out_head_mismatch: expected={merge_sha}, actual={head_oid}")

                parents_line = _git_bytes(root_resolved, "rev-list", "--parents", "-n", "1", merge_sha).decode("ascii").strip()
                parent_tokens = parents_line.split()
                if parent_tokens != [merge_sha, base_sha, head_sha]:
                    errors.append(
                        f"merge_commit_parents_mismatch: expected={[merge_sha, base_sha, head_sha]}, actual={parent_tokens}"
                    )

                head_manifest_sha = _sha256_bytes(_git_show_blob(root_resolved, head_sha, rel_manifest_rel))
                if head_manifest_sha != expected_rel_sha:
                    errors.append(
                        f"head_manifest_sha_mismatch: expected={expected_rel_sha}, actual={head_manifest_sha}"
                    )

                base_manifest_bytes = _git_show_blob(root_resolved, base_sha, rel_manifest_rel)
                base_manifest_sha_git = _sha256_bytes(base_manifest_bytes)
                if base_manifest_sha_git != expected_base_manifest_sha:
                    errors.append(
                        f"base_git_manifest_sha_mismatch: expected={expected_base_manifest_sha}, actual={base_manifest_sha_git}"
                    )
                base_git_entries, base_git_errs = _parse_manifest_bytes(base_manifest_bytes, root_resolved, "base_git_manifest")
                errors.extend(base_git_errs)
                if base_git_entries != base_entries:
                    errors.append("merge_manifest_differs_from_base_commit_manifest")

                # Verify declared base-only PR #37/#38 entries match base, head, and disk.
                for rel, exp_sha in sorted(declared_base_only.items()):
                    base_blob_sha = _sha256_bytes(_git_show_blob(root_resolved, base_sha, rel))
                    head_blob_sha = _sha256_bytes(_git_show_blob(root_resolved, head_sha, rel))
                    if base_blob_sha != exp_sha:
                        errors.append(f"base_only_base_blob_mismatch:{rel}")
                    if head_blob_sha != exp_sha:
                        errors.append(f"base_only_head_blob_mismatch:{rel}")

                # Verify declared base-modified entries (e.g. README.md) match base commit exactly.
                for rel, spec in sorted(declared_base_modified_raw.items()):
                    if not isinstance(spec, dict):
                        errors.append(f"malformed_base_modified_entry:{rel}")
                        continue
                    exp_base_m_sha = str(spec.get("manifest_sha256", "")).lower()
                    exp_base_blob_sha = str(spec.get("blob_sha256", "")).lower()
                    if base_entries.get(rel) != exp_base_m_sha:
                        errors.append(f"base_modified_manifest_mismatch:{rel}")
                    actual_base_blob_sha = _sha256_bytes(_git_show_blob(root_resolved, base_sha, rel))
                    if actual_base_blob_sha != exp_base_blob_sha:
                        errors.append(
                            f"base_modified_blob_mismatch:{rel}: expected={exp_base_blob_sha}, actual={actual_base_blob_sha}"
                        )

                # Malicious-merge guard: every file whose blob differs from `base_sha` in `merge_sha`
                # MUST equal `head_sha`'s blob OR match an explicit V7.5 delta on disk.
                base_blobs = _git_tree_blobs(root_resolved, base_sha)
                head_blobs = _git_tree_blobs(root_resolved, head_sha)
                merge_blobs = _git_tree_blobs(root_resolved, merge_sha)
                all_paths = set(base_blobs) | set(head_blobs) | set(merge_blobs)
                for rel in sorted(all_paths):
                    mb = merge_blobs.get(rel)
                    bb = base_blobs.get(rel)
                    hb = head_blobs.get(rel)
                    if mb == bb:
                        continue
                    if mb == hb:
                        continue
                    if rel in allowed_deltas and mb is not None:
                        p = root_resolved / Path(*rel.split("/"))
                        merge_blob_sha = _sha256_bytes(_git_show_blob(root_resolved, merge_sha, rel))
                        if (
                            merge_blob_sha == allowed_deltas[rel]["v7_5_sha256"]
                            and p.is_file()
                            and not p.is_symlink()
                            and _sha256_file(p) == allowed_deltas[rel]["v7_5_sha256"]
                        ):
                            continue
                    errors.append(f"unauthorized_merge_modification:{rel}")
            except RuntimeError as exc:
                errors.append(f"pr_merge_git_error:{exc}")

    # Verify target release manifest structure strictly against immutable V7.1.1 tag entries.
    if v711_tag_entries is not None:
        if mode in ("post-merge", "release-tag"):
            anc = subprocess.run(
                _resolve_git_cmd(root_resolved, "merge-base", "--is-ancestor", historical_tag, "HEAD"),
                cwd=root_resolved,
                env=_clean_git_env(),
                capture_output=True,
                check=False,
            )
            if anc.returncode != 0:
                errors.append(f"historical_tag_not_ancestor_of_head:{historical_tag}")
        unknown_base_mod = sorted(set(declared_base_modified_raw) - set(v711_tag_entries))
        if unknown_base_mod:
            errors.append(f"unknown_base_modified_entries:{unknown_base_mod}")
        missing_from_base = sorted(set(v711_tag_entries) - set(base_entries))
        if missing_from_base:
            errors.append(f"v711_entries_dropped_from_base:{missing_from_base[:10]}")
        actual_base_only = sorted(set(base_entries) - set(v711_tag_entries))
        if actual_base_only != sorted(declared_base_only):
            errors.append(
                f"undeclared_base_only_entries: expected={sorted(declared_base_only)}, actual={actual_base_only}"
            )
        for rel, exp_sha in sorted(declared_base_only.items()):
            if base_entries.get(rel) != exp_sha:
                errors.append(f"base_only_manifest_sha_mismatch:{rel}")
        for rel in sorted(set(v711_tag_entries) & set(base_entries)):
            if base_entries[rel] != v711_tag_entries[rel]:
                spec = declared_base_modified_raw.get(rel)
                if not isinstance(spec, dict) or base_entries[rel] != str(spec.get("manifest_sha256", "")).lower():
                    errors.append(f"unexpected_base_manifest_entry_change:{rel}")

    effective_base_entries, reloc_exact_ok, reloc_delta_ok, verified_relocs = _verify_relocated_set(
        base_entries, res_map=res_entries
    )
    # Disjointness: ONLY declared `base_only_entries` may overlap between base manifest and research manifest,
    # and ONLY if their SHA-256 digests are identical across both manifests and disk.
    raw_overlap = sorted(set(effective_base_entries) & set(res_entries))
    unauthorized_overlap = sorted(set(raw_overlap) - set(declared_base_only))
    if unauthorized_overlap:
        errors.append(f"unauthorized_overlap:{unauthorized_overlap[:10]}")
    for rel in raw_overlap:
        if rel in declared_base_only and res_entries[rel] != effective_base_entries[rel]:
            errors.append(f"inherited_overlap_digest_mismatch:{rel}")

    union = set(effective_base_entries) | set(res_entries)
    missing = sorted(effective_tracked - union)
    extra = sorted(union - effective_tracked)
    if missing:
        errors.append(f"missing_from_union:{missing[:10]}")
    if extra:
        errors.append(f"extra_in_union:{extra[:10]}")

    unchanged_count = 0
    verified_deltas: list[str] = []
    v711_ref = v711_tag_entries if v711_tag_entries is not None else {}
    for rel, exp_v711 in sorted(v711_ref.items()):
        if rel in reloc_map:
            continue
        p = root_resolved / Path(*rel.split("/"))
        if not p.is_file() or p.is_symlink():
            errors.append(f"release_missing_or_symlink:{rel}")
            continue
        act = _sha256_file(p)
        if rel in allowed_deltas:
            d = allowed_deltas[rel]
            if d["v7_1_1_sha256"] != exp_v711:
                errors.append(f"delta_v711_sha_mismatch:{rel}")
            elif act != d["v7_5_sha256"]:
                errors.append(f"delta_v75_sha_mismatch:{rel}: expected={d['v7_5_sha256']}, actual={act}")
            else:
                verified_deltas.append(rel)
            continue
        ok, _ = _matches_digest(p, exp_v711, allow_notebook=True)
        if ok:
            unchanged_count += 1
        else:
            errors.append(f"unexpected_release_sha_mismatch:{rel}: expected={exp_v711}, actual={act}")

    for rel, exp_sha in sorted(declared_base_only.items()):
        p = root_resolved / Path(*rel.split("/"))
        if not p.is_file() or p.is_symlink():
            errors.append(f"base_only_missing_or_symlink:{rel}")
            continue
        act = _sha256_file(p)
        if act != exp_sha:
            errors.append(f"base_only_disk_sha_mismatch:{rel}: expected={exp_sha}, actual={act}")

    unused_deltas = sorted(set(allowed_deltas) - set(verified_deltas))
    if unused_deltas:
        errors.append(f"unused_delta_entries:{unused_deltas}")

    for rel, exp in sorted(res_entries.items()):
        p = root_resolved / Path(*rel.split("/"))
        if not p.is_file() or p.is_symlink():
            errors.append(f"research_missing_or_symlink:{rel}")
            continue
        act = _sha256_file(p)
        if act != exp:
            errors.append(f"research_sha_mismatch:{rel}: expected={exp}, actual={act}")

    return {
        "passed": len(errors) == 0,
        "mode": mode,
        "historical_tag": historical_tag,
        "historical_tag_verified": historical_tag_verified,
        "release_manifest_sha256_actual": actual_rel_sha,
        "release_manifest_byte_identical": False,
        "target_base_manifest_byte_identical": actual_rel_sha == expected_base_manifest_sha,
        "v7_1_1_total_entries": len(v711_ref),
        "v7_1_1_unchanged_count": unchanged_count,
        "v7_1_1_relocated_count": len(verified_relocs),
        "v7_1_1_exact_move_count": reloc_exact_ok,
        "v7_1_1_relocated_with_delta_count": reloc_delta_ok,
        "relocation_manifest": reloc_summary["relocation_manifest"],
        "target_base_total_entries": len(base_entries),
        "base_inherited_overlap_count": len(set(raw_overlap) & set(declared_base_only)),
        "unauthorized_overlap_count": len(unauthorized_overlap),
        "v7_5_verified_deltas": verified_deltas,
        "research_entry_count": len(res_entries),
        "tracked_count": len(tracked),
        "overlap_count": len(unauthorized_overlap),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "error_count": len(errors),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify V7.5 dual-anchor & PR-merge provenance.")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--mode", choices=("auto", "branch", "pr-merge", "post-merge", "release-tag"), default="auto")
    ap.add_argument("--base-sha", default=None)
    ap.add_argument("--head-sha", default=None)
    ap.add_argument("--merge-sha", default=None)
    ap.add_argument("--historical-tag", default=DEFAULT_HISTORICAL_TAG)
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args(argv)
    rep = verify_v7_5_provenance(
        root=args.root,
        mode=args.mode,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        merge_sha=args.merge_sha,
        historical_tag=args.historical_tag,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())