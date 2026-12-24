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
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_REMOTE_PATH_RE = re.compile(r"^[A-Za-z0-9._-]+:[^\x00-\x1f\x7f]+$")


def _validate_local_arg(path: Path) -> Path:
    raw = str(path)
    if not raw.strip() or raw.startswith("-") or "\x00" in raw or any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError(f"Unsafe local path rejected: {raw!r}")
    if ".." in path.parts:
        raise ValueError(f"Path traversal rejected in local path: {raw!r}")
    return path.resolve()


def _validate_remote_arg(remote_path: str) -> str:
    if not isinstance(remote_path, str) or not remote_path.strip():
        raise ValueError("Remote path must be a non-empty string")
    if remote_path.startswith("-") or "\x00" in remote_path or any(ord(c) < 32 or ord(c) == 127 for c in remote_path):
        raise ValueError(f"Unsafe remote path rejected: {remote_path!r}")
    if not _REMOTE_PATH_RE.fullmatch(remote_path):
        raise ValueError(f"Remote path must have '<remote>:<path>' form: {remote_path!r}")
    rel = remote_path.split(":", 1)[1]
    if not rel.strip():
        raise ValueError(f"Remote subpath must not be empty or whitespace: {remote_path!r}")
    if ".." in rel.replace("\\", "/").split("/"):
        raise ValueError(f"Path traversal rejected in remote path: {remote_path!r}")
    return remote_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: Sequence[str], *, timeout_s: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout_s, shell=False)


def _fail_or_raise(payload: dict[str, Any], *, non_fatal: bool) -> dict[str, Any]:
    if not non_fatal:
        raise RuntimeError(json.dumps(payload))
    return payload


def upload_and_verify_file(
    local_file: Path,
    remote_file: str,
    *,
    rclone_bin: str | None = None,
    timeout_s: int = 300,
    non_fatal: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Upload one file via `rclone copyto` and verify its remote SHA-256 without file-to-file `rclone check`."""
    try:
        local_file = _validate_local_arg(local_file)
        remote_file = _validate_remote_arg(remote_file)
    except ValueError as exc:
        return _fail_or_raise({"ok": False, "stage": "validate_args", "error": str(exc)}, non_fatal=non_fatal)
    if not local_file.is_file():
        return _fail_or_raise({"ok": False, "stage": "validate_args", "error": f"local_file_missing:{local_file}"}, non_fatal=non_fatal)
    exe = rclone_bin or shutil.which("rclone")
    if not exe:
        return _fail_or_raise({"ok": False, "stage": "locate_rclone", "error": "rclone_not_found"}, non_fatal=non_fatal)

    local_sha = sha256_file(local_file)
    copy_cmd = [exe, "copyto"]
    if not overwrite:
        copy_cmd.append("--immutable")
    copy_cmd.extend(["--", str(local_file), remote_file])
    try:
        up = _run(copy_cmd, timeout_s=timeout_s)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "copyto",
                "local_sha256": local_sha,
                "remote_file": remote_file,
                "error": f"{type(exc).__name__}:{str(exc)[:400]}",
            },
            non_fatal=non_fatal,
        )
    if up.returncode != 0:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "copyto",
                "local_sha256": local_sha,
                "remote_file": remote_file,
                "returncode": up.returncode,
                "error": (up.stderr or up.stdout).strip()[:500],
            },
            non_fatal=non_fatal,
        )

    # Verify via remote hashsum (safe for single files; NEVER `rclone check file file`).
    try:
        hs = _run([exe, "hashsum", "sha256", "--", remote_file], timeout_s=timeout_s)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "hashsum_verify",
                "local_file": str(local_file),
                "remote_file": remote_file,
                "local_sha256": local_sha,
                "remote_sha256": None,
                "verified_round_trip": False,
                "error": f"{type(exc).__name__}:{str(exc)[:400]}",
            },
            non_fatal=non_fatal,
        )
    remote_sha: str | None = None
    if hs.returncode == 0:
        for line in hs.stdout.splitlines():
            toks = line.strip().split()
            if toks and _SHA256_HEX_RE.fullmatch(toks[0]):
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
    if not verified:
        return _fail_or_raise(res, non_fatal=non_fatal)
    return res


def upload_and_verify_dir(
    local_dir: Path,
    remote_dir: str,
    *,
    rclone_bin: str | None = None,
    timeout_s: int = 300,
    non_fatal: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Upload a directory and verify it with directory-to-directory `rclone check --one-way`."""
    try:
        local_dir = _validate_local_arg(local_dir)
        remote_dir = _validate_remote_arg(remote_dir)
    except ValueError as exc:
        return _fail_or_raise({"ok": False, "stage": "validate_args", "error": str(exc)}, non_fatal=non_fatal)
    if not local_dir.is_dir():
        return _fail_or_raise({"ok": False, "stage": "validate_args", "error": f"local_dir_missing:{local_dir}"}, non_fatal=non_fatal)
    exe = rclone_bin or shutil.which("rclone")
    if not exe:
        return _fail_or_raise({"ok": False, "stage": "locate_rclone", "error": "rclone_not_found"}, non_fatal=non_fatal)

    copy_cmd = [exe, "copy", "--transfers", "4"]
    if not overwrite:
        copy_cmd.append("--immutable")
    copy_cmd.extend(["--", str(local_dir), remote_dir])
    try:
        up = _run(copy_cmd, timeout_s=timeout_s)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "copy",
                "remote_dir": remote_dir,
                "error": f"{type(exc).__name__}:{str(exc)[:400]}",
            },
            non_fatal=non_fatal,
        )
    if up.returncode != 0:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "copy",
                "remote_dir": remote_dir,
                "returncode": up.returncode,
                "error": (up.stderr or up.stdout).strip()[:500],
            },
            non_fatal=non_fatal,
        )

    try:
        chk = _run([exe, "check", "--one-way", "--", str(local_dir), remote_dir], timeout_s=timeout_s)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return _fail_or_raise(
            {
                "ok": False,
                "stage": "dir_check",
                "local_dir": str(local_dir),
                "remote_dir": remote_dir,
                "verified_round_trip": False,
                "error": f"{type(exc).__name__}:{str(exc)[:400]}",
            },
            non_fatal=non_fatal,
        )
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
    if not ok:
        return _fail_or_raise(res, non_fatal=non_fatal)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe SHA-256-verified rclone transfer helper.")
    parser.add_argument("mode", choices=("file", "dir"))
    parser.add_argument("local_path", type=Path)
    parser.add_argument("remote_path", type=str)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing remote files.")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args(argv)
    if args.mode == "file":
        res = upload_and_verify_file(
            args.local_path,
            args.remote_path,
            timeout_s=args.timeout,
            non_fatal=not args.strict,
            overwrite=args.overwrite,
        )
    else:
        res = upload_and_verify_dir(
            args.local_path,
            args.remote_path,
            timeout_s=args.timeout,
            non_fatal=not args.strict,
            overwrite=args.overwrite,
        )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
