"""G11 TDD regression tests: process-tree cleanup/PID reuse, stdout-overflow race, and Windows reserved vault keys."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

import psutil
import pytest

from amde.aim_ultra.contracts import AuthorityRole, HoldoutAccessError
from amde.aim_ultra.data import SealedHoldoutVault
from amde.aim_ultra.isolation import run_bounded_subprocess_command


def test_bounded_subprocess_kills_grandchild_and_reports_alive_pids(tmp_path: Path) -> None:
    """Timeout must clean up spawned child process and report tracked alive_pids_after accurately."""
    pid_file = tmp_path / "child.pid"
    child_code = (
        f"import os, pathlib, subprocess, sys, time; "
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path(r'{pid_file}').write_text(str(c.pid), encoding='utf-8'); "
        f"time.sleep(60)"
    )
    res = run_bounded_subprocess_command(
        [sys.executable, "-c", child_code],
        timeout_s=1.2,
    )
    assert res["timed_out"] is True
    assert res["pid_alive_after"] is False
    assert "alive_pids_after" in res
    assert res["alive_pids_after"] == []
    assert pid_file.exists(), "Parent did not spawn child before timeout"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    # Allow brief OS reap window for killed child
    deadline = time.monotonic() + 2.0
    while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
        try:
            if psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.Error:
            break
        time.sleep(0.05)
    still_alive = False
    if psutil.pid_exists(child_pid):
        try:
            still_alive = psutil.Process(child_pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            still_alive = False
    assert still_alive is False, f"Child PID {child_pid} survived timeout cleanup!"


def test_bounded_subprocess_fast_stdout_overflow_race() -> None:
    """Fast child writing > max_output_bytes and exiting immediately must still report output_overflow=True."""
    for _ in range(5):
        res = run_bounded_subprocess_command(
            [sys.executable, "-c", "import sys; sys.stdout.write('X'*200000); sys.stdout.flush()"],
            timeout_s=5.0,
            max_output_bytes=4096,
        )
        assert res["output_overflow"] is True, f"Missed overflow race: {res}"
        assert res["pid_alive_after"] is False


def test_bounded_subprocess_normal_exit_reports_clean_lifecycle() -> None:
    res = run_bounded_subprocess_command(
        [sys.executable, "-c", "print('ok')"],
        timeout_s=5.0,
        max_output_bytes=4096,
    )
    assert res["exit_code"] == 0
    assert res["timed_out"] is False
    assert res["output_overflow"] is False
    assert res["pid_alive_after"] is False
    assert res["alive_pids_after"] == []
    if os.name == "nt":
        assert res["job_object_assigned"] is True


def test_sealed_holdout_vault_safe_key_windows_reserved_and_cross_platform(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "vault", max_access_per_key=1)
    bad_keys = [
        "CON", "con", "Con.txt", "PRN", "prn.json", "AUX", "aux.tar.gz",
        "NUL", "nul.sealed.json", "COM1", "com9.dat", "LPT1", "lpt9.json",
        "trailing.", "trailing ", "bad:ads", "a/b", "a\\b", "../up", ".hidden", "a..b", "bad\x00key",
    ]
    for bad in bad_keys:
        with pytest.raises(HoldoutAccessError, match="Unsafe holdout key"):
            vault.seal(bad, {"v": 1}, role=AuthorityRole.HOLDOUT_CUSTODIAN)

    # Valid identifiers sharing prefixes with reserved words MUST still be allowed!
    for good in ("console_1", "null_control", "aux_task.v1", "com10_test", "ho_case-01"):
        digest = vault.seal(good, {"k": good}, role=AuthorityRole.HOLDOUT_CUSTODIAN)
        assert len(digest) == 64

    # Case-insensitive collision rejected!
    with pytest.raises(HoldoutAccessError, match="already exists"):
        vault.seal("CONSOLE_1", {"k": "collision"}, role=AuthorityRole.HOLDOUT_CUSTODIAN)
