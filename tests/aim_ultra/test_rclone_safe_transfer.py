"""Unit tests for `scripts/aim_ultra/rclone_safe_transfer.py` (mocked subprocess; zero network)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "aim_ultra" / "rclone_safe_transfer.py"


def _load():
    spec = importlib.util.spec_from_file_location("rclone_safe_transfer", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_upload_file_never_calls_file_to_file_check(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    f = tmp_path / "ckpt.tar.gz"
    f.write_bytes(b"AMDE_CKPT_BYTES")
    expected_sha = hashlib.sha256(b"AMDE_CKPT_BYTES").hexdigest()
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, *, timeout_s=300):
        seen_cmds.append(list(cmd))
        if cmd[1] == "copyto":
            assert "--immutable" in cmd
            assert "--" in cmd
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[1] == "hashsum":
            assert "--" in cmd
            return subprocess.CompletedProcess(cmd, 0, f"{expected_sha}  ckpt.tar.gz\n", "")
        raise AssertionError(f"Unexpected rclone subcommand: {cmd}")

    monkeypatch.setattr(mod, "_run", fake_run)
    res = mod.upload_and_verify_file(f, "gdrive:AIM_ULTRA/checkpoints/ckpt.tar.gz", rclone_bin="rclone")
    assert res["ok"] is True and res["verified_round_trip"] is True
    assert res["remote_sha256"] == expected_sha
    assert all(cmd[1] != "check" for cmd in seen_cmds)


def test_upload_file_mismatch_is_non_fatal_by_default(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    f = tmp_path / "ckpt.tar.gz"
    f.write_bytes(b"REAL")

    def fake_run(cmd, *, timeout_s=300):
        if cmd[1] == "copyto":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, ("0" * 64) + "  ckpt.tar.gz\n", "")

    monkeypatch.setattr(mod, "_run", fake_run)
    res = mod.upload_and_verify_file(f, "gdrive:x/ckpt.tar.gz", rclone_bin="rclone", non_fatal=True)
    assert res["ok"] is False and res["verified_round_trip"] is False


def test_upload_file_rejects_non_hex_64_char_hash_and_flag_injection(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    f = tmp_path / "ckpt.tar.gz"
    f.write_bytes(b"REAL")

    def fake_run(cmd, *, timeout_s=300):
        if cmd[1] == "copyto":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, ("z" * 64) + "  ckpt.tar.gz\n", "")

    monkeypatch.setattr(mod, "_run", fake_run)
    res = mod.upload_and_verify_file(f, "gdrive:x/ckpt.tar.gz", rclone_bin="rclone")
    assert res["ok"] is False and res["remote_sha256"] is None

    bad_flag = mod.upload_and_verify_file(f, "--exec=evil", rclone_bin="rclone")
    assert bad_flag["ok"] is False and bad_flag["stage"] == "validate_args"
    bad_trav = mod.upload_and_verify_file(f, "gdrive:a/../b", rclone_bin="rclone")
    assert bad_trav["ok"] is False and bad_trav["stage"] == "validate_args"
    bad_ws = mod.upload_and_verify_file(f, "gdrive:   ", rclone_bin="rclone")
    assert bad_ws["ok"] is False and bad_ws["stage"] == "validate_args"


def test_upload_timeout_and_oserror_non_fatal_and_dir_check(tmp_path: Path, monkeypatch) -> None:
    mod = _load()
    f = tmp_path / "ckpt.tar.gz"
    f.write_bytes(b"DATA")

    def timeout_run(cmd, *, timeout_s=300):
        raise subprocess.TimeoutExpired(cmd, timeout_s)

    monkeypatch.setattr(mod, "_run", timeout_run)
    res_to = mod.upload_and_verify_file(f, "gdrive:x/ckpt.tar.gz", rclone_bin="rclone", non_fatal=True)
    assert res_to["ok"] is False and res_to["stage"] == "copyto" and "TimeoutExpired" in res_to["error"]

    def os_err_run(cmd, *, timeout_s=300):
        raise OSError("disk gone")

    monkeypatch.setattr(mod, "_run", os_err_run)
    res_os = mod.upload_and_verify_dir(tmp_path, "gdrive:x/dir", rclone_bin="rclone", non_fatal=True)
    assert res_os["ok"] is False and res_os["stage"] == "copy" and "OSError" in res_os["error"]

    seen_dir_cmds: list[list[str]] = []

    def ok_dir_run(cmd, *, timeout_s=300):
        seen_dir_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mod, "_run", ok_dir_run)
    res_dir = mod.upload_and_verify_dir(tmp_path, "gdrive:x/dir", rclone_bin="rclone", overwrite=True)
    assert res_dir["ok"] is True and res_dir["verified_round_trip"] is True
    assert "--immutable" not in seen_dir_cmds[0]
    assert seen_dir_cmds[1][1] == "check" and "--one-way" in seen_dir_cmds[1]
