"""Branch-aware dual-domain manifest generator & verifier (M0.1).

Strictly preserves protected V7.1.1 root SHA256SUMS.txt without modification.
Verifies:
  1. Root SHA256SUMS.txt matches exact pinned SHA-256 from RESEARCH_MANIFEST_POLICY.json.
  2. Release and research manifest inventories are well-formed, unique, path-safe, and disjoint.
  3. Union(release, research) == all Git-tracked files (`git ls-files -z`) minus ONLY
     the two self-referential manifest files themselves.
  4. Every entry in the research manifest exists as a regular non-symlink file and matches
     its SHA-256 digest (reporting any CRLF/LF normalization fallback transparently).
  5. Optional --generate writes manifests/research/SHA256SUMS_AIM_ULTRA.txt (LF-only, sorted POSIX).

Zero third-party dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parents[2]
POLICY_REL = "manifests/research/RESEARCH_MANIFEST_POLICY.json"
RELOCATION_SCHEMA_VERSION = "amde.v7_1_1_relocations.v1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_MISLEADING_DELTA_WORDING_RE = re.compile(r"\b(verbatim|byte[- ]identical)\b", re.IGNORECASE)
HEX_CHARS = frozenset("0123456789abcdef")
_WINDOWS_RESERVED = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _sha256_crlf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(raw).hexdigest()


def _notebook_canonical_sha256(path: Path) -> str:
    """Match scripts/verify_manifest.py canonical notebook cell hash (release domain only)."""
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        cells = []
        for cell in nb.get("cells", []):
            c_type = cell.get("cell_type")
            raw_source = cell.get("source", "")
            source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
            source = source.replace("\r\n", "\n").strip()
            if "view-in-github" in str(cell.get("metadata", {})) or "colab-badge.svg" in source:
                continue
            cells.append({"cell_type": c_type, "source": source})
        canonical = json.dumps(cells, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except Exception:
        return ""


def _is_safe_relpath(rel: str, root_resolved: Path, _checked_dirs: dict[str, bool] | None = None) -> tuple[bool, str]:
    if not rel or any(ord(ch) < 32 for ch in rel):
        return False, "empty_or_control_char"
    if rel.startswith(("/", "\\")) or ":" in rel or "\\" in rel:
        return False, "non_posix_absolute_or_ads"
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            return False, "traversal_segment"
        if part.endswith((".", " ")):
            return False, "trailing_dot_or_space"
        if part.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
            return False, "windows_reserved_name"
    # Check ancestor symlinks inside repo root (memoized per directory for speed).
    cur = root_resolved
    prefix = ""
    for part in parts[:-1]:
        prefix = f"{prefix}/{part}" if prefix else part
        cur = cur / part
        if _checked_dirs is not None and prefix in _checked_dirs:
            if not _checked_dirs[prefix]:
                return False, "ancestor_symlink_rejected"
            continue
        is_bad = cur.is_symlink()
        if _checked_dirs is not None:
            _checked_dirs[prefix] = not is_bad
        if is_bad:
            return False, "ancestor_symlink_rejected"
    candidate = cur / parts[-1]
    if candidate.is_symlink():
        return False, "symlink_rejected"
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return False, "escapes_repo_root"
    return True, "ok"


def _translate_windows_gitdir_for_posix(root: Path) -> Path | None:
    """Translate a Windows worktree `.git` file (`gitdir: C:/...`) read-only on WSL/POSIX."""
    if os.name != "posix":
        return None
    dot_git = root / ".git"
    if not dot_git.is_file() or dot_git.is_symlink():
        return None
    try:
        raw = dot_git.read_text(encoding="utf-8", errors="strict").strip()
    except OSError:
        return None
    if not raw.startswith("gitdir:"):
        return None
    win_target = raw.split(":", 1)[1].strip().replace("\\", "/")
    if "\x00" in win_target or len(win_target) < 4 or win_target[1] != ":" or not (win_target[0].isascii() and win_target[0].isalpha()):
        return None
    drive = win_target[0].lower()
    rest = win_target[2:].lstrip("/")
    if not rest or ".." in rest.split("/"):
        return None
    mnt_root = Path("/mnt") / drive
    cur = mnt_root
    for part in rest.split("/"):
        if not part:
            continue
        cur = cur / part
        if cur.is_symlink():
            return None
    candidate = cur
    if not candidate.is_dir():
        return None
    try:
        resolved = candidate.resolve()
        resolved.relative_to(mnt_root.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def git_ls_files_z(root: Path, git_executable: str | None = None) -> list[str]:
    """List Git-tracked files safely using NUL-delimited `git ls-files -z` (supports cross-OS WSL `.git` pointers)."""
    exe = git_executable or shutil.which("git")
    if exe is None:
        raise FileNotFoundError("git executable not found")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    proc = subprocess.run(
        [exe, "ls-files", "-z"],
        cwd=root,
        env=env,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        translated_gitdir = _translate_windows_gitdir_for_posix(root)
        if translated_gitdir is not None:
            proc = subprocess.run(
                [exe, f"--git-dir={translated_gitdir}", f"--work-tree={root}", "ls-files", "-z"],
                cwd=root,
                env=env,
                capture_output=True,
                check=False,
            )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git ls-files -z failed (rc={proc.returncode}): {err}")
    raw = proc.stdout.decode("utf-8")
    return [entry for entry in raw.split("\x00") if entry]


def parse_manifest_file(path: Path, root_resolved: Path, label: str) -> tuple[dict[str, str], list[str]]:
    errors: list[str] = []
    entries: dict[str, str] = {}
    if not path.exists() or path.is_symlink() or not path.is_file():
        return entries, [f"{label}: manifest missing or unsafe: {path}"]
    text = path.read_text(encoding="utf-8")
    checked_dirs: dict[str, bool] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line:
            continue
        if line != line.strip() and not line.endswith(" "):
            errors.append(f"{label}:{line_no}: unexpected leading whitespace")
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"{label}:{line_no}: malformed entry (expected '<64-hex>  <path>')")
            continue
        digest, rel = parts
        digest_l = digest.lower()
        if len(digest_l) != 64 or not all(ch in HEX_CHARS for ch in digest_l):
            errors.append(f"{label}:{line_no}: invalid sha256 digest: {digest!r}")
            continue
        if digest != digest_l:
            errors.append(f"{label}:{line_no}: uppercase hex rejected for determinism")
            continue
        safe, reason = _is_safe_relpath(rel, root_resolved, checked_dirs)
        if not safe:
            errors.append(f"{label}:{line_no}: unsafe path {rel!r} ({reason})")
            continue
        if rel in entries:
            errors.append(f"{label}:{line_no}: duplicate entry: {rel}")
            continue
        entries[rel] = digest_l
    return entries, errors


def load_policy(root: Path, policy_rel: str = POLICY_REL) -> dict[str, Any]:
    p = root / Path(*policy_rel.split("/"))
    if not p.is_file() or p.is_symlink():
        raise FileNotFoundError(f"Research manifest policy missing or unsafe: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Research manifest policy must be a JSON object")
    required = (
        "release_manifest",
        "release_manifest_sha256",
        "research_manifest",
        "permitted_self_referential_exclusions",
    )
    for k in required:
        if k not in data:
            raise ValueError(f"Research manifest policy missing required field: {k}")
    return data


def load_and_validate_relocations(
    root_resolved: Path,
    policy: dict[str, Any],
    *,
    expected_rel_sha: str,
) -> tuple[dict[str, dict[str, str]], list[str], dict[str, Any]]:
    """Load and strictly validate optional historical-path relocation manifest.

    Returns ``(by_historical_path, errors, summary)``. When ``relocation_manifest``
    is absent from ``policy``, returns an empty map with zero errors so historical
    single-layout fixtures keep verifying unchanged.
    """
    summary: dict[str, Any] = {
        "relocation_manifest": None,
        "total": 0,
        "exact_moves": 0,
        "relocated_with_delta": 0,
    }
    rel_manifest_rel = policy.get("relocation_manifest")
    if rel_manifest_rel is None:
        return {}, [], summary
    if not isinstance(rel_manifest_rel, str) or not rel_manifest_rel:
        return {}, ["relocation_manifest_policy_invalid"], summary
    summary["relocation_manifest"] = rel_manifest_rel

    safe, reason = _is_safe_relpath(rel_manifest_rel, root_resolved)
    if not safe:
        return {}, [f"relocation_manifest_unsafe_path:{rel_manifest_rel}:{reason}"], summary
    reloc_path = root_resolved / Path(*rel_manifest_rel.split("/"))
    if not reloc_path.is_file() or reloc_path.is_symlink():
        return {}, [f"relocation_manifest_missing_or_symlink:{rel_manifest_rel}"], summary
    try:
        doc = json.loads(reloc_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {}, [f"relocation_manifest_invalid_json:{exc}"], summary
    if not isinstance(doc, dict):
        return {}, ["relocation_manifest_not_object"], summary

    errors: list[str] = []
    if doc.get("schema_version") != RELOCATION_SCHEMA_VERSION:
        errors.append(
            f"relocation_manifest_bad_schema: expected={RELOCATION_SCHEMA_VERSION}, actual={doc.get('schema_version')!r}"
        )
    doc_hist_sha = str(doc.get("historical_manifest_sha256", "")).lower()
    if doc_hist_sha != expected_rel_sha:
        errors.append(
            f"relocation_manifest_release_sha_mismatch: expected={expected_rel_sha}, actual={doc_hist_sha}"
        )
    items = doc.get("relocations")
    if not isinstance(items, list):
        errors.append("relocation_manifest_items_not_list")
        return {}, errors, summary

    by_hist: dict[str, dict[str, str]] = {}
    seen_hist_ci: dict[str, str] = {}
    seen_curr_ci: dict[str, str] = {}
    checked_dirs: dict[str, bool] = {}
    exact_count = 0
    delta_count = 0
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"relocation_entry_not_object:{idx}")
            continue
        hist = str(item.get("historical_path", ""))
        curr = str(item.get("current_path", ""))
        hist_sha = str(item.get("historical_sha256", ""))
        curr_sha = str(item.get("current_sha256", ""))
        mtype = str(item.get("migration_type", ""))
        item_reason = str(item.get("reason", "")).strip()
        vstatus = str(item.get("verification_status", ""))
        delta_rat = str(item.get("delta_rationale", "")).strip()

        h_safe, h_why = _is_safe_relpath(hist, root_resolved, checked_dirs)
        if not h_safe:
            errors.append(f"relocation_unsafe_historical_path:{idx}:{hist}:{h_why}")
            continue
        c_safe, c_why = _is_safe_relpath(curr, root_resolved, checked_dirs)
        if not c_safe:
            errors.append(f"relocation_unsafe_current_path:{idx}:{curr}:{c_why}")
            continue
        if hist.lower() == curr.lower():
            errors.append(f"relocation_noop_path:{hist}")
            continue
        if hist.lower() in seen_hist_ci:
            errors.append(f"relocation_duplicate_historical_path:{hist}:{seen_hist_ci[hist.lower()]}")
            continue
        if curr.lower() in seen_curr_ci:
            errors.append(f"relocation_duplicate_current_path:{curr}:{seen_curr_ci[curr.lower()]}")
            continue
        if not _HEX64_RE.fullmatch(hist_sha):
            errors.append(f"relocation_bad_historical_sha256:{hist}")
            continue
        if not _HEX64_RE.fullmatch(curr_sha):
            errors.append(f"relocation_bad_current_sha256:{curr}")
            continue
        if vstatus != "VERIFIED":
            errors.append(f"relocation_unverified_status:{hist}:{vstatus!r}")
            continue
        if not item_reason:
            errors.append(f"relocation_missing_reason:{hist}")
            continue
        if mtype == "EXACT_MOVE":
            if curr_sha != hist_sha:
                errors.append(f"relocation_exact_move_hash_mismatch:{hist}:{curr}")
                continue
            exact_count += 1
        elif mtype == "RELOCATED_WITH_DELTA":
            if curr_sha == hist_sha:
                errors.append(f"relocation_delta_without_hash_change:{hist}:{curr}")
                continue
            if not delta_rat:
                errors.append(f"relocation_delta_missing_rationale:{hist}:{curr}")
                continue
            if _MISLEADING_DELTA_WORDING_RE.search(item_reason) or _MISLEADING_DELTA_WORDING_RE.search(delta_rat):
                errors.append(f"relocation_delta_misleading_verbatim_wording:{hist}:{curr}")
                continue
            if "modification_type" in item:
                mod_type = item.get("modification_type")
                if not isinstance(mod_type, str) or not mod_type.strip():
                    errors.append(f"relocation_delta_invalid_modification_type:{hist}:{curr}")
                    continue
            if "internal_link_corrections" in item:
                corr = item.get("internal_link_corrections")
                if not isinstance(corr, list) or not corr:
                    errors.append(f"relocation_delta_invalid_link_corrections:{hist}:{curr}")
                    continue
                bad_corr = False
                for c_item in corr:
                    if (
                        not isinstance(c_item, dict)
                        or not isinstance(c_item.get("old"), str)
                        or not c_item["old"]
                        or not isinstance(c_item.get("new"), str)
                        or not c_item["new"]
                        or not isinstance(c_item.get("count"), int)
                        or isinstance(c_item.get("count"), bool)
                        or c_item["count"] < 1
                    ):
                        bad_corr = True
                        break
                if bad_corr:
                    errors.append(f"relocation_delta_malformed_link_correction_item:{hist}:{curr}")
                    continue
            delta_count += 1
        else:
            errors.append(f"relocation_invalid_migration_type:{hist}:{mtype!r}")
            continue

        seen_hist_ci[hist.lower()] = hist
        seen_curr_ci[curr.lower()] = curr
        by_hist[hist] = {
            "historical_path": hist,
            "current_path": curr,
            "historical_sha256": hist_sha,
            "current_sha256": curr_sha,
            "migration_type": mtype,
        }

    # Reject chained/crossed mappings where one entry's destination matches another's source (case-insensitive).
    for hist_ci, hist_orig in sorted(seen_hist_ci.items()):
        if hist_ci in seen_curr_ci:
            errors.append(f"relocation_chain_collision:{hist_orig}:{seen_curr_ci[hist_ci]}")

    if "relocation_count" in doc and int(doc["relocation_count"]) != len(items):
        errors.append(f"relocation_count_mismatch: expected={doc['relocation_count']}, actual={len(items)}")
    if "exact_move_count" in doc and int(doc["exact_move_count"]) != exact_count:
        errors.append(f"relocation_exact_move_count_mismatch: expected={doc['exact_move_count']}, actual={exact_count}")
    if "relocated_with_delta_count" in doc and int(doc["relocated_with_delta_count"]) != delta_count:
        errors.append(
            f"relocation_delta_count_mismatch: expected={doc['relocated_with_delta_count']}, actual={delta_count}"
        )

    summary["total"] = len(by_hist)
    summary["exact_moves"] = exact_count
    summary["relocated_with_delta"] = delta_count
    return by_hist, errors, summary


def generate_research_manifest(root: Path = DEFAULT_ROOT, policy_rel: str = POLICY_REL) -> dict[str, Any]:
    """Generate research manifest covering every tracked file outside the release manifest."""
    root_resolved = root.resolve()
    policy = load_policy(root, policy_rel)
    rel_manifest_path = root_resolved / Path(*policy["release_manifest"].split("/"))
    res_manifest_rel = str(policy["research_manifest"])
    res_manifest_path = root_resolved / Path(*res_manifest_rel.split("/"))

    # Refuse to generate if protected release manifest was altered!
    actual_rel_sha = _sha256_file(rel_manifest_path)
    expected_rel_sha = str(policy["release_manifest_sha256"]).lower()
    if actual_rel_sha != expected_rel_sha:
        raise RuntimeError(
            f"Protected release manifest SHA-256 mismatch: expected={expected_rel_sha}, actual={actual_rel_sha}"
        )

    release_entries, rel_errs = parse_manifest_file(rel_manifest_path, root_resolved, "release")
    if rel_errs:
        raise RuntimeError(f"Release manifest invalid: {rel_errs[:5]}")

    reloc_map, reloc_errs, _ = load_and_validate_relocations(
        root_resolved, policy, expected_rel_sha=expected_rel_sha
    )
    if reloc_errs:
        raise RuntimeError(f"Relocation manifest invalid: {reloc_errs[:5]}")
    mapped_release_keys: set[str] = set()
    for k in release_entries:
        if k in reloc_map:
            mapped_release_keys.add(reloc_map[k]["current_path"])
        else:
            mapped_release_keys.add(k)

    self_excl = set(policy["permitted_self_referential_exclusions"])
    tracked = git_ls_files_z(root_resolved)
    target_paths = sorted(set(tracked) - mapped_release_keys - self_excl)

    lines: list[str] = []
    checked_dirs: dict[str, bool] = {}
    for rel in target_paths:
        safe, reason = _is_safe_relpath(rel, root_resolved, checked_dirs)
        if not safe:
            raise RuntimeError(f"Unsafe tracked path {rel!r}: {reason}")
        p = root_resolved / Path(*rel.split("/"))
        st = p.lstat()
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Unsupported non-regular tracked file: {rel!r}")
        digest = _sha256_file(p)
        lines.append(f"{digest}  {rel}")

    res_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    res_manifest_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return {
        "generated": True,
        "research_manifest": res_manifest_rel,
        "research_entry_count": len(lines),
        "release_entry_count": len(release_entries),
        "research_manifest_sha256": _sha256_file(res_manifest_path),
    }


def verify_research_manifest(
    root: Path = DEFAULT_ROOT,
    policy_rel: str = POLICY_REL,
    *,
    verify_release_entries: bool = True,
    tracked_override: list[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed dual-domain manifest verifier."""
    root_resolved = root.resolve()
    errors: list[str] = []
    eol_normalized_files: list[str] = []
    notebook_canonical_files: list[str] = []

    try:
        policy = load_policy(root_resolved, policy_rel)
    except Exception as exc:
        return {"passed": False, "errors": [f"policy_error: {exc}"]}

    rel_manifest_rel = str(policy["release_manifest"])
    res_manifest_rel = str(policy["research_manifest"])
    expected_rel_sha = str(policy["release_manifest_sha256"]).lower()
    self_excl = list(policy["permitted_self_referential_exclusions"])
    expected_self = {rel_manifest_rel, res_manifest_rel}
    if set(self_excl) != expected_self:
        errors.append(
            f"policy permitted_self_referential_exclusions must equal exactly {sorted(expected_self)}, got {sorted(self_excl)}"
        )

    rel_path = root_resolved / Path(*rel_manifest_rel.split("/"))
    res_path = root_resolved / Path(*res_manifest_rel.split("/"))

    # 1. Exact protected release manifest SHA-256 check (byte-for-byte!)
    if not rel_path.is_file() or rel_path.is_symlink():
        return {"passed": False, "errors": [f"release manifest missing or unsafe: {rel_manifest_rel}"]}
    actual_rel_sha = _sha256_file(rel_path)
    if actual_rel_sha != expected_rel_sha:
        # Also report if solely EOL changed, without silently passing byte-identity!
        errors.append(
            f"release_manifest_sha256 mismatch: expected={expected_rel_sha}, actual={actual_rel_sha}"
        )

    # 2. Parse both manifests independently
    rel_entries, rel_errs = parse_manifest_file(rel_path, root_resolved, "release")
    res_entries, res_errs = parse_manifest_file(res_path, root_resolved, "research")
    errors.extend(rel_errs)
    errors.extend(res_errs)

    if "release_manifest_entry_count" in policy and len(rel_entries) != int(policy["release_manifest_entry_count"]):
        errors.append(
            f"release_manifest_entry_count mismatch: expected={policy['release_manifest_entry_count']}, actual={len(rel_entries)}"
        )

    # 2b. Optional historical-path relocation manifest validation
    reloc_map, reloc_errs, reloc_summary = load_and_validate_relocations(
        root_resolved, policy, expected_rel_sha=expected_rel_sha
    )
    errors.extend(reloc_errs)

    try:
        tracked = tracked_override if tracked_override is not None else git_ls_files_z(root_resolved)
    except Exception as exc:
        errors.append(f"git_inventory_error: {exc}")
        tracked = []
    tracked_set = set(tracked)

    # Map historical release keys -> current canonical paths for ownership & union checks.
    effective_rel_entries: dict[str, str] = {}
    unrelocated_ci: dict[str, str] = {}
    for hist, exp in rel_entries.items():
        if hist not in reloc_map:
            effective_rel_entries[hist] = exp
            unrelocated_ci[hist.lower()] = hist
    for hist, spec in sorted(reloc_map.items()):
        curr = spec["current_path"]
        if hist not in rel_entries:
            errors.append(f"relocation_unknown_historical_path:{hist}")
            continue
        if rel_entries[hist] != spec["historical_sha256"]:
            errors.append(f"relocation_historical_sha_mismatch:{hist}")
        if curr.lower() in unrelocated_ci:
            errors.append(f"relocation_dest_collides_with_release:{curr}:{unrelocated_ci[curr.lower()]}")
            continue
        if hist in tracked_set:
            errors.append(f"relocation_source_still_tracked:{hist}")
        src_p = root_resolved / Path(*hist.split("/"))
        if src_p.exists() or src_p.is_symlink():
            errors.append(f"relocation_source_still_exists:{hist}")
        effective_rel_entries[curr] = spec["historical_sha256"]

    # 3. Disjointness check (exact + case-insensitive for relocated destinations)
    overlap = sorted(set(effective_rel_entries.keys()) & set(res_entries.keys()))
    if overlap:
        errors.append(f"release/research manifest overlap ({len(overlap)}): {overlap[:10]}")
    res_ci = {k.lower(): k for k in res_entries}
    for hist, spec in sorted(reloc_map.items()):
        curr = spec["current_path"]
        if curr.lower() in res_ci and curr not in overlap:
            errors.append(f"relocation_dest_case_collides_with_research:{curr}:{res_ci[curr.lower()]}")

    # 4. Complete union == Git-tracked files minus ONLY the 2 self-referential manifests
    expected_union = tracked_set - expected_self
    actual_union = set(effective_rel_entries.keys()) | set(res_entries.keys())
    missing_from_manifests = sorted(expected_union - actual_union)
    extra_in_manifests = sorted(actual_union - expected_union)
    if missing_from_manifests:
        errors.append(
            f"tracked files missing from union ({len(missing_from_manifests)}): {missing_from_manifests[:10]}"
        )
    if extra_in_manifests:
        errors.append(
            f"manifest entries not tracked by git ({len(extra_in_manifests)}): {extra_in_manifests[:10]}"
        )

    # 5. Verify disk digests (research always; release optionally)
    def _check_entries(entries: dict[str, str], label: str) -> int:
        checked = 0
        for rel, exp in entries.items():
            p = root_resolved / Path(*rel.split("/"))
            if not p.exists():
                errors.append(f"{label} missing on disk: {rel}")
                continue
            try:
                st = p.lstat()
            except OSError as exc:
                errors.append(f"{label} lstat failed: {rel}: {exc}")
                continue
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                errors.append(f"{label} unsafe or non-regular file: {rel}")
                continue
            act = _sha256_file(p)
            checked += 1
            if act != exp:
                # Transparent EOL fallback for cross-platform git autocrlf text checkouts.
                if _sha256_lf(p) == exp or _sha256_crlf(p) == exp:
                    eol_normalized_files.append(f"{label}:{rel}")
                    continue
                # Release-domain notebooks follow scripts/verify_manifest.py canonical cell digest rule.
                if label == "release" and p.suffix == ".ipynb" and _notebook_canonical_sha256(p) == exp:
                    notebook_canonical_files.append(f"{label}:{rel}")
                    continue
                errors.append(f"{label} sha256 mismatch: {rel} expected={exp} actual={act}")
        return checked

    res_checked = _check_entries(res_entries, "research")
    rel_checked = _check_entries(effective_rel_entries, "release") if verify_release_entries else 0

    return {
        "passed": len(errors) == 0,
        "release_manifest": rel_manifest_rel,
        "release_manifest_sha256_actual": actual_rel_sha,
        "release_manifest_sha256_expected": expected_rel_sha,
        "release_entry_count": len(rel_entries),
        "release_checked_count": rel_checked,
        "relocated_entry_count": reloc_summary["total"],
        "relocated_exact_move_count": reloc_summary["exact_moves"],
        "relocated_with_delta_count": reloc_summary["relocated_with_delta"],
        "research_manifest": res_manifest_rel,
        "research_entry_count": len(res_entries),
        "research_checked_count": res_checked,
        "tracked_count": len(tracked_set),
        "overlap_count": len(overlap),
        "missing_from_union_count": len(missing_from_manifests),
        "extra_in_union_count": len(extra_in_manifests),
        "eol_normalized_count": len(eol_normalized_files),
        "eol_normalized_sample": eol_normalized_files[:10],
        "notebook_canonical_count": len(notebook_canonical_files),
        "notebook_canonical_sample": notebook_canonical_files,
        "error_count": len(errors),
        "errors": errors[:50],
        "amde_ci_classification": "EXPECTED_CONTRACT_CONFLICT",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify or generate AIM ULTRA research manifest.")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--generate", action="store_true", help="Regenerate manifests/research/SHA256SUMS_AIM_ULTRA.txt only.")
    ap.add_argument("--skip-release-digests", action="store_true", help="Skip re-hashing release files (not recommended for CI).")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON only.")
    args = ap.parse_args(argv)

    if args.generate:
        report = generate_research_manifest(root=args.root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    report = verify_research_manifest(
        root=args.root,
        verify_release_entries=not args.skip_release_digests,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
