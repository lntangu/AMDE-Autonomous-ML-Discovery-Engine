#!/usr/bin/env python3
"""Release Git tag signature preflight check (stdlib only).

Distinguishes cryptographic Git tag signing (GPG/SSH) from Sigstore artifact signing.
Never fabricates verification status:
- Historical releases (e.g., v8.0.0, v8.0.1) may pass when --require-signed-tag is omitted,
  honestly reporting status="UNSIGNED_ALLOWED".
- Future releases (e.g., v8.1.0+) pass --require-signed-tag to fail closed on lightweight,
  unsigned, unverified, or tampered tags.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import Any
import urllib.request


SCHEMA_VERSION = "amde-release-tag-signature-check/1.0.0"


def evaluate_github_tag_payload(
    tag: str,
    ref_obj: dict[str, Any],
    tag_obj: dict[str, Any] | None,
    *,
    require_signed_tag: bool,
) -> tuple[dict[str, Any], int]:
    """Evaluate GitHub Git Data API ref/tag payloads against signing policy."""
    obj = ref_obj.get("object") or {}
    obj_type = str(obj.get("type", ""))
    obj_sha = str(obj.get("sha", ""))

    if obj_type != "tag" or tag_obj is None:
        status = "LIGHTWEIGHT_TAG_UNSIGNED" if require_signed_tag else "UNSIGNED_ALLOWED"
        return (
            {
                "schema": SCHEMA_VERSION,
                "tag": tag,
                "object_type": obj_type or "unknown",
                "object_sha": obj_sha,
                "target_commit_sha": obj_sha if obj_type == "commit" else None,
                "verified": False,
                "reason": "lightweight_tag" if obj_type == "commit" else "missing_tag_object",
                "require_signed_tag": require_signed_tag,
                "status": status,
            },
            1 if require_signed_tag else 0,
        )

    verification = tag_obj.get("verification") or {}
    verified = verification.get("verified") is True
    reason = str(verification.get("reason") or ("valid" if verified else "unsigned"))
    target_sha = str((tag_obj.get("object") or {}).get("sha", ""))

    if verified:
        status = "SIGNED_VERIFIED"
        rc = 0
    elif reason == "unsigned":
        status = "UNSIGNED_REJECTED" if require_signed_tag else "UNSIGNED_ALLOWED"
        rc = 1 if require_signed_tag else 0
    else:
        status = "INVALID_SIGNATURE"
        rc = 1 if require_signed_tag else 0

    return (
        {
            "schema": SCHEMA_VERSION,
            "tag": tag,
            "object_type": obj_type,
            "object_sha": obj_sha,
            "target_commit_sha": target_sha or None,
            "verified": verified,
            "reason": reason,
            "require_signed_tag": require_signed_tag,
            "status": status,
        },
        rc,
    )


def _gh_api_json(endpoint: str) -> dict[str, Any]:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    url = f"https://api.github.com/{endpoint.lstrip('/')}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "amde-release-tag-signature-check/1.0",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_local_git_tag(tag: str, *, require_signed_tag: bool, repo_root: Path) -> tuple[dict[str, Any], int]:
    """Verify a local annotated Git tag using `git cat-file` and `git verify-tag`."""
    t_res = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-t", f"refs/tags/{tag}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if t_res.returncode != 0:
        return (
            {
                "schema": SCHEMA_VERSION,
                "tag": tag,
                "verified": False,
                "reason": "missing_tag",
                "require_signed_tag": require_signed_tag,
                "status": "MISSING_TAG",
            },
            1,
        )
    obj_type = t_res.stdout.strip()
    if obj_type != "tag":
        return evaluate_github_tag_payload(
            tag,
            {"object": {"type": obj_type, "sha": ""}},
            None,
            require_signed_tag=require_signed_tag,
        )
    v_res = subprocess.run(
        ["git", "-C", str(repo_root), "verify-tag", "--raw", f"refs/tags/{tag}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    verified = v_res.returncode == 0
    raw_err = (v_res.stderr or "").strip()
    if verified:
        reason = "valid"
    elif "no signature found" in raw_err.lower() or not raw_err:
        reason = "unsigned"
    else:
        reason = "verification_failed"
    obj_sha = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", f"refs/tags/{tag}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    ).stdout.strip()
    target_sha = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", f"refs/tags/{tag}^{{commit}}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    ).stdout.strip()
    return evaluate_github_tag_payload(
        tag,
        {"object": {"type": "tag", "sha": obj_sha}},
        {"object": {"sha": target_sha}, "verification": {"verified": verified, "reason": reason}},
        require_signed_tag=require_signed_tag,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify cryptographic Git tag signature policy.")
    parser.add_argument("--tag", required=True, help="Git tag name (without refs/tags/ prefix).")
    parser.add_argument("--require-signed-tag", action="store_true", default=False)
    parser.add_argument("--github-api-json", type=Path, default=None, help="Fixture JSON with 'ref' and optional 'tag' objects.")
    parser.add_argument("--github-repo", type=str, default=None, help="owner/repo to inspect via GitHub REST API.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    tag = args.tag.removeprefix("refs/tags/")
    if args.github_api_json is not None:
        fixture = json.loads(args.github_api_json.read_text(encoding="utf-8"))
        report, rc = evaluate_github_tag_payload(
            tag,
            fixture.get("ref") or {},
            fixture.get("tag"),
            require_signed_tag=bool(args.require_signed_tag),
        )
    elif args.github_repo:
        ref_obj = _gh_api_json(f"repos/{args.github_repo}/git/ref/tags/{tag}")
        obj = ref_obj.get("object") or {}
        tag_obj = _gh_api_json(f"repos/{args.github_repo}/git/tags/{obj['sha']}") if obj.get("type") == "tag" else None
        report, rc = evaluate_github_tag_payload(
            tag,
            ref_obj,
            tag_obj,
            require_signed_tag=bool(args.require_signed_tag),
        )
    else:
        report, rc = check_local_git_tag(
            tag,
            require_signed_tag=bool(args.require_signed_tag),
            repo_root=args.repo_root.resolve(),
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
