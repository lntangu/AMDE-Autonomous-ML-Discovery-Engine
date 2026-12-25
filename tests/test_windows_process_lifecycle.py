"""Live Windows process-tree cleanup & taskkill timeout integration test (Phase C4).

Runs live on Windows CI runners (`os.name == 'nt'`); skips explicitly on non-Windows hosts.
Only ever targets the controlled child/grandchild PIDs spawned by this test itself.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from amde_v75.sandbox import BoundedSubprocessRunner


def _pid_alive_windows(pid: int) -> bool:
    """Safe read-only Windows process liveness query via tasklist (shell=False, bounded timeout)."""
    res = subprocess.run(
        ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        timeout=5.0,
        shell=False,
    )
    return f'"{int(pid)}"' in res.stdout


@pytest.mark.skipif(os.name != "nt", reason="Live Windows taskkill integration test requires Windows host/runner")
def test_windows_live_process_tree_cleanup_and_timeout(tmp_path: Path) -> None:
    pid_file = tmp_path / "spawned_pids.txt"
    child_script = (
        "import os, pathlib, subprocess, sys, time; "
        f"pf = pathlib.Path({str(pid_file)!r}); "
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "pf.write_text(f'{os.getpid()}\\n{gc.pid}\\n', encoding='utf-8'); "
        "time.sleep(60)"
    )
    runner = BoundedSubprocessRunner()
    outcome = runner.run([sys.executable, "-c", child_script], timeout_s=1.5, grace_s=3.0)
    assert outcome.timed_out is True
    assert outcome.terminated_verified is True
    assert outcome.cleanup_errors == []

    # Verify both spawned PIDs (child & grandchild) exited cleanly
    assert pid_file.is_file(), "Child did not record PIDs before timeout"
    pids = [int(line.strip()) for line in pid_file.read_text(encoding="utf-8").splitlines() if line.strip().isdigit()]
    assert len(pids) == 2
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not any(_pid_alive_windows(p) for p in pids):
            break
        time.sleep(0.2)
    alive = [p for p in pids if _pid_alive_windows(p)]
    assert alive == [], f"Orphaned Windows processes remained alive after taskkill: {alive}"
