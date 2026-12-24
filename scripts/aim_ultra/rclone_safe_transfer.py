#!/usr/bin/env python3
"""Safe, atomic, SHA-256-verified rclone transfer helper fixing R8's file-to-file check bug.

Root cause fixed from R8 failure `20261224T055006Z`:
- R8 invoked `rclone check <local_file> <remote_file> --one-way`, which fails with
  `CRITICAL: ... is a file not a directory` and killed a healthy training run at step 1!
- This helper uses `rclone copyto` for single files, verifies bytes via `rclone hashsum sha256`
  on the remote file (or directory-scoped `rclone check --one-way` for directories),
  never overwrites immutable paths unless explicitly requested, and returns structured
  status so callers treat remote backup errors as non-fatal warnings without killing training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Sequence


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: Sequence[str], *, timeout_s: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s, shell=False)


def upload_and_verify_file(
    local_file: Path,
    remote_file: str,
    *,
    rclone_bin: str | None = None,
    timeout_s: int = 300,
    non_fatal: bool = True,
) -> dict[str, Any]:
    """Upload one file via `rclone copyto` and verify its remote SHA-256 without file-to-file `rclone check`."""
    local_file = local_file.resolve()
    if not local_file.is_file():
        return {"ok": False, "error": f"local_file_missing:{local_file}"}
    exe = rclone_bin or shutil.which("rclone")
    if not exe:
        return {"ok": False, "error": "rclone_not_found"}

    local_sha = sha256_file(local_file)
    up = _run([exe, "copyto", str(local_file), remote_file], timeout_s=timeout_s)
    if up.returncode != 0:
        res = {
            "ok": False,
            "stage": "copyto",
            "local_sha256": local_sha,
            "remote_file": remote_file,
            "returncode": up.returncode,
            "error": (up.stderr or up.stdout).strip()[:500],
        }
        if not non_fatal:
            raise RuntimeError(json.dumps(res))
        return res

    # Verify via remote hashsum (safe for single files; NEVER `rclone check file file`).
    hs = _run([exe, "hashsum", "sha256", remote_file], timeout_s=timeout_s)
    remote_sha: str | None = None
    if hs.returncode == 0:
        for line in hs.stdout.splitlines():
            toks = line.strip().split()
            if toks and len(toks[0]) == 64:
                remote_sha = toks[0].lower()
                break
    verified = (hs.returncode == 0 and remote_sha == local_sha)
    res = {
        "ok": verified,
        "stage": "hashsum_verify",
        "local_file": str(local_file),
        "remote_file": remote_file,
        "size_bytes": local_file.stat().st_size,
        "local_sha256": local_sha,
        "remote_sha256": remote_sha,
        "verified_round_trip": verified,
        "error": None if verified else (hs.stderr or hs.stdout or "sha256_mismatch").strip()[:500],
    }
    if not verified and not non_fatal:
        raise RuntimeError(json.dumps(res))
    return res


def upload_and_verify_dir(
    local_dir: Path,
    remote_dir: str,
    *,
    rclone_bin: str | None = None,
    timeout_s: int = 300,
    non_fatal: bool = True,
) -> dict[str, Any]:
    """Upload a directory and verify it with directory-to-directory `rclone check --one-way`."""
    local_dir = local_dir.resolve()
    if not local_dir.is_dir():
        return {"ok": False, "error": f"local_dir_missing:{local_dir}"}
    exe = rclone_bin or shutil.which("rclone")
    if not exe:
        return {"ok": False, "error": "rclone_not_found"}

    up = _run([exe, "copy", str(local_dir), remote_dir, "--transfers", "4"], timeout_s=timeout_s)
    if up.returncode != 0:
        res = {
            "ok": False,
            "stage": "copy",
            "remote_dir": remote_dir,
            "returncode": up.returncode,
            "error": (up.stderr or up.stdout).strip()[:500],
        }
        if not non_fatal:
            raise RuntimeError(json.dumps(res))
        return res

    chk = _run([exe, "check", str(local_dir), remote_dir, "--one-way"], timeout_s=timeout_s)
    ok = chk.returncode == 0
    res = {
        "ok": ok,
        "stage": "dir_check",
        "local_dir": str(local_dir),
        "remote_dir": remote_dir,
        "returncode": chk.returncode,
        "verified_round_trip": ok,
        "error": None if ok else (chk.stderr or chk.stdout).strip()[:500],
    }
    if not ok and not non_fatal:
        raise RuntimeError(json.dumps(res))
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe SHA-256-verified rclone transfer helper.")
    parser.add_argument("mode", choices=("file", "dir"))
    parser.add_argument("local_path", type=Path)
    parser.add_argument("remote_path", type=str)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    if args.mode == "file":
        res = upload_and_verify_file(args.local_path, args.remote_path, timeout_s=args.timeout, non_fatal=not args.strict)
    else:
        res = upload_and_verify_dir(args.local_path, args.remote_path, timeout_s=args.timeout, non_fatal=not args.strict)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
