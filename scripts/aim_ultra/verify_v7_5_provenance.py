#!/usr/bin/env python3
"""Strict V7.5 dual-anchor provenance verifier.

Verifies without weakening `verify_research_manifest.py` or modifying `SHA256SUMS.txt`:
  1. Protected V7.1.1 `SHA256SUMS.txt` is byte-identical to its pinned SHA-256.
  2. Every entry in `SHA256SUMS.txt` either matches V7.1.1 (raw, LF/CRLF, or canonical
     notebook cells) OR matches an explicit delta entry in
     `manifests/v7.5/V7_5_PROVENANCE_DELTA.json` (both `v7_1_1_sha256` and `v7_5_sha256`).
  3. Every tracked file outside `SHA256SUMS.txt` (and the two self-referential manifests)
     matches `manifests/research/SHA256SUMS_AIM_ULTRA.txt` with zero overlap/missing/extra.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.aim_ultra.verify_research_manifest import (  # noqa: E402
    _notebook_canonical_sha256,
    _sha256_crlf,
    _sha256_file,
    _sha256_lf,
    git_ls_files_z,
    load_policy,
    parse_manifest_file,
)

DELTA_REL = "manifests/v7.5/V7_5_PROVENANCE_DELTA.json"


def verify_v7_5_provenance(root: Path = REPO_ROOT, delta_rel: str = DELTA_REL) -> dict[str, Any]:
    root_resolved = root.resolve()
    errors: list[str] = []

    policy = load_policy(root_resolved)
    rel_manifest_path = root_resolved / str(policy["release_manifest"])
    res_manifest_path = root_resolved / str(policy["research_manifest"])
    delta_parts = Path(delta_rel)
    if (
        delta_parts.is_absolute()
        or bool(delta_parts.drive)
        or bool(delta_parts.root)
        or ":" in delta_rel
        or ".." in delta_parts.parts
        or "\\" in delta_rel
    ):
        err = f"unsafe_delta_relpath:{delta_rel}"
        return {"passed": False, "error_count": 1, "errors": [err]}
    delta_path = root_resolved / Path(*delta_rel.split("/"))
    expected_rel_sha = str(policy["release_manifest_sha256"]).lower()

    actual_rel_sha = _sha256_file(rel_manifest_path) if rel_manifest_path.is_file() else ""
    if actual_rel_sha != expected_rel_sha:
        errors.append(f"release_manifest_sha_mismatch: expected={expected_rel_sha}, actual={actual_rel_sha}")

    if not delta_path.is_file() or delta_path.is_symlink() or not delta_path.resolve().is_relative_to(root_resolved):
        err = f"delta_manifest_missing_or_symlink:{delta_rel}"
        return {"passed": False, "error_count": 1, "errors": [err]}

    delta_doc = json.loads(delta_path.read_text(encoding="utf-8"))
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
        if not path_s or len(v711_sha) != 64 or len(v75_sha) != 64:
            errors.append(f"malformed_delta_entry:{item!r}")
            continue
        if path_s in allowed_deltas:
            errors.append(f"duplicate_delta_entry:{path_s}")
            continue
        allowed_deltas[path_s] = {"v7_1_1_sha256": v711_sha, "v7_5_sha256": v75_sha}

    rel_entries, rel_errs = parse_manifest_file(rel_manifest_path, root_resolved, "release")
    res_entries, res_errs = parse_manifest_file(res_manifest_path, root_resolved, "research")
    errors.extend(rel_errs)
    errors.extend(res_errs)

    self_excl = set(policy["permitted_self_referential_exclusions"])
    tracked = set(git_ls_files_z(root_resolved))
    overlap = sorted(set(rel_entries) & set(res_entries))
    union = set(rel_entries) | set(res_entries)
    effective_tracked = tracked - self_excl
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
        if (
            act == exp
            or _sha256_lf(p) == exp
            or _sha256_crlf(p) == exp
            or (p.suffix == ".ipynb" and _notebook_canonical_sha256(p) == exp)
        ):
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
        "release_manifest_sha256_actual": actual_rel_sha,
        "release_manifest_byte_identical": actual_rel_sha == expected_rel_sha,
        "v7_1_1_total_entries": len(rel_entries),
        "v7_1_1_unchanged_count": unchanged_count,
        "v7_5_verified_deltas": verified_deltas,
        "research_entry_count": len(res_entries),
        "tracked_count": len(tracked),
        "overlap_count": len(overlap),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "error_count": len(errors),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify V7.5 dual-anchor provenance.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args(argv)
    rep = verify_v7_5_provenance(REPO_ROOT)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
