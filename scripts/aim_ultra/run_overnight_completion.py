#!/usr/bin/env python3
"""Checkpoint-resumable, lock-protected overnight verification runner for AMDE AIM ULTRA."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = REPO_ROOT / "docs" / "aim-ultra" / "AUTONOMOUS_RECOVERY_STATE.json"
RUNTIME_DIR = REPO_ROOT / ".pytest_cache" / "aim_ultra_overnight"
LOCK_FILE = RUNTIME_DIR / "mission.lock"
LOG_DIR = RUNTIME_DIR / "logs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_lock() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        try:
            existing = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
            pid = int(existing.get("pid", 0))
            if _pid_alive(pid) and pid != os.getpid():
                raise SystemExit(f"Mission already active (PID {pid}); refusing duplicate launch.")
        except (ValueError, json.JSONDecodeError):
            pass
    _atomic_write_json(LOCK_FILE, {"pid": os.getpid(), "started_at_utc": _utc_now()})


def _release_lock() -> None:
    if LOCK_FILE.exists():
        try:
            LOCK_FILE.unlink()
        except OSError:
            pass


def _git_out(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _load_or_init_state(mission_id: str) -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    branch = _git_out("rev-parse", "--abbrev-ref", "HEAD")
    head = _git_out("rev-parse", "HEAD")
    return {
        "schema_version": "aim_ultra.autonomous_recovery_state.v1",
        "mission_id": mission_id,
        "started_at_utc": _utc_now(),
        "repository_root": str(REPO_ROOT),
        "starting_branch": branch,
        "starting_commit": head,
        "current_branch": branch,
        "current_commit": head,
        "completed_phases": [],
        "active_phase": None,
        "failed_phases": {},
        "retry_counts": {},
        "commands_executed": [],
        "artifact_hashes": {},
        "outstanding_blockers": [],
        "next_action_after_interruption": "Run scripts/aim_ultra/run_overnight_completion.py --resume",
        "last_successful_checkpoint_utc": _utc_now(),
    }


def _run_phase(
    state: dict[str, Any],
    phase_id: str,
    cmd: list[str],
    *,
    env_extra: dict[str, str] | None = None,
    max_retries: int = 1,
) -> int:
    if phase_id in state["completed_phases"]:
        return 0
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    log_path = LOG_DIR / f"{phase_id}.log"
    rc = 1
    for attempt in range(max_retries + 1):
        state["active_phase"] = phase_id
        state["retry_counts"][phase_id] = attempt
        _atomic_write_json(STATE_PATH, state)
        started = _utc_now()
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
            rc = proc.returncode
        ended = _utc_now()
        state["commands_executed"].append(
            {
                "phase": phase_id,
                "attempt": attempt,
                "command": " ".join(cmd),
                "started_at_utc": started,
                "ended_at_utc": ended,
                "exit_code": rc,
                "log_path": str(log_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            }
        )
        if rc == 0:
            state["completed_phases"].append(phase_id)
            state["failed_phases"].pop(phase_id, None)
            state["active_phase"] = None
            state["last_successful_checkpoint_utc"] = ended
            _atomic_write_json(STATE_PATH, state)
            return 0
        state["failed_phases"][phase_id] = {"exit_code": rc, "ended_at_utc": ended}
        _atomic_write_json(STATE_PATH, state)
        if attempt < max_retries:
            time.sleep(2 ** (attempt + 1))
    state["active_phase"] = None
    _atomic_write_json(STATE_PATH, state)
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description="AMDE AIM ULTRA persistent overnight verification runner")
    parser.add_argument("--resume", action="store_true", help="Resume from last completed phase in recovery state")
    parser.add_argument("--mission-id", default="aim-ultra-overnight-completion")
    args = parser.parse_args()

    _acquire_lock()
    try:
        py = sys.executable
        state = _load_or_init_state(args.mission_id)
        if not args.resume:
            state["completed_phases"] = []
            state["failed_phases"] = {}
        env_src = {"PYTHONPATH": "src"}
        phases = [
            ("focused_c3_c4_ingestion", [py, "-m", "pytest", "tests/aim_ultra/test_c3_c4_and_qual001_ingestion.py", "-v"], env_src),
            ("quota_ops_unit", [py, "-m", "unittest", "tests/unit/test_quota_ops.py"], None),
            ("ledger_validate", [py, "scripts/quota_ops/core.py", "validate-ledger", "docs/quota-ops/ENGINEERING_LEDGER.json"], None),
            ("probe_cgroup_v2", [py, "scripts/aim_ultra/probe_cgroup_v2.py"], env_src),
            ("official_manifest_verify", [py, "scripts/aim_ultra/verify_research_manifest.py"], None),
            ("full_pytest_aim_ultra", [py, "-m", "pytest", "tests/aim_ultra", "-q"], env_src),
        ]
        overall_rc = 0
        for pid, cmd, extra in phases:
            rc = _run_phase(state, pid, cmd, env_extra=extra, max_retries=1)
            if rc != 0:
                overall_rc = rc
        state["current_branch"] = _git_out("rev-parse", "--abbrev-ref", "HEAD")
        state["current_commit"] = _git_out("rev-parse", "HEAD")
        state["artifact_hashes"]["SHA256SUMS.txt"] = _sha256_file(REPO_ROOT / "SHA256SUMS.txt")
        state["artifact_hashes"]["manifests/research/SHA256SUMS_AIM_ULTRA.txt"] = _sha256_file(
            REPO_ROOT / "manifests" / "research" / "SHA256SUMS_AIM_ULTRA.txt"
        )
        state["next_action_after_interruption"] = "NONE_ALL_LOCAL_PHASES_COMPLETE" if overall_rc == 0 else "INSPECT_FAILED_PHASE_LOGS"
        _atomic_write_json(STATE_PATH, state)
        return overall_rc
    finally:
        _release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
