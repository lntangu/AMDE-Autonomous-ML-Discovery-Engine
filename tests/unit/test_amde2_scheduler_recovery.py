"""Deterministic unit regression tests for AMDE 2.0 Windows Task Scheduler handling."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from amde.runtime import amde2


def _make_campaign_layout(root: Path, campaign_id: str) -> dict[str, Path]:
    paths = amde2._paths(root, campaign_id)
    paths["base"].mkdir(parents=True, exist_ok=True)
    paths["control"].mkdir(parents=True, exist_ok=True)
    plan = {"schema": amde2.PLAN_SCHEMA, "campaign_id": campaign_id, "root": str(root.resolve())}
    plan["plan_hash"] = amde2._json_hash(plan)
    amde2._atomic_json(paths["plan"], plan)
    amde2._atomic_json(paths["state"], {"campaign_id": campaign_id, "status": "stopped", "workers": {}})
    return paths


class AMDE2SchedulerRecoveryTests(unittest.TestCase):
    def test_scheduler_enabled_starts_task_without_duplicate_guardian(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-ok-") as tmp:
            root = Path(tmp)
            cid = "sched_ok_01"
            paths = _make_campaign_layout(root, cid)
            calls: list[list[str]] = []

            def fake_cmd(cmd, *, timeout):
                calls.append(list(cmd))
                if "/Query" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="TaskName: AMDE2-sched_ok_01\n", stderr="")
                if "/Run" in cmd:
                    amde2._atomic_json(paths["guardian"], {"pid": 43210, "campaign_id": cid})
                    return subprocess.CompletedProcess(cmd, 0, stdout="SUCCESS\n", stderr="")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with (
                patch.object(amde2, "_is_windows", return_value=True),
                patch.dict(os.environ, {}, clear=False),
                patch.object(amde2, "_run_scheduler_command", side_effect=fake_cmd),
                patch.object(amde2, "_pid_matches", side_effect=lambda pid, r, c, s: pid == 43210 and c == cid),
                patch.object(amde2, "launch_guardian", side_effect=AssertionError("must not launch fallback guardian")),
            ):
                os.environ.pop("AMDE2_DISABLE_TASK_SCHEDULER", None)
                res = amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
            self.assertEqual(res, 0)
            self.assertEqual(len(calls), 2)
            self.assertIn("/Query", calls[0])
            self.assertIn("/Run", calls[1])

    def test_scheduler_absent_falls_back_to_launch_guardian(self) -> None:
        for exc_or_rc in (FileNotFoundError("schtasks.exe missing"), 1):
            with tempfile.TemporaryDirectory(prefix="amde2-sched-abs-") as tmp:
                root = Path(tmp)
                cid = "sched_abs_01"
                _make_campaign_layout(root, cid)

                def fake_cmd(cmd, *, timeout):
                    if isinstance(exc_or_rc, Exception):
                        raise exc_or_rc
                    return subprocess.CompletedProcess(cmd, exc_or_rc, stdout="", stderr="ERROR: cannot find task")

                with (
                    patch.object(amde2, "_is_windows", return_value=True),
                    patch.object(amde2, "_run_scheduler_command", side_effect=fake_cmd),
                    patch.object(amde2, "launch_guardian", return_value=0) as mock_launch,
                ):
                    res = amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
                self.assertEqual(res, 0)
                mock_launch.assert_called_once_with(root.resolve(), cid)

    def test_scheduler_disabled_env_uses_safe_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-dis-") as tmp:
            root = Path(tmp)
            cid = "sched_dis_01"
            _make_campaign_layout(root, cid)
            with (
                patch.object(amde2, "_is_windows", return_value=True),
                patch.dict(os.environ, {"AMDE2_DISABLE_TASK_SCHEDULER": "1"}),
                patch.object(amde2, "_run_scheduler_command", side_effect=AssertionError("must not invoke schtasks")),
                patch.object(amde2, "launch_guardian", return_value=0) as mock_launch,
            ):
                res = amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
            self.assertEqual(res, 0)
            mock_launch.assert_called_once()

    def test_scheduler_query_timeout_falls_back_safely(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-qto-") as tmp:
            root = Path(tmp)
            cid = "sched_qto_01"
            paths = _make_campaign_layout(root, cid)

            def fake_timeout(cmd, *, timeout):
                raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout)

            with (
                patch.object(amde2, "_is_windows", return_value=True),
                patch.object(amde2, "_run_scheduler_command", side_effect=fake_timeout),
                patch.object(amde2, "launch_guardian", return_value=0) as mock_launch,
            ):
                res = amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
            self.assertEqual(res, 0)
            mock_launch.assert_called_once()
            events = paths["events"].read_text(encoding="utf-8")
            self.assertIn("task_scheduler_query_timeout_fallback", events)

    def test_scheduler_run_timeout_adopts_live_guardian_no_duplicate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-adopt-") as tmp:
            root = Path(tmp)
            cid = "sched_adopt_01"
            paths = _make_campaign_layout(root, cid)

            def fake_cmd(cmd, *, timeout):
                if "/Query" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Ready", stderr="")
                if "/Run" in cmd:
                    amde2._atomic_json(paths["guardian"], {"pid": 55111, "campaign_id": cid})
                    raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout)
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with (
                patch.object(amde2, "_is_windows", return_value=True),
                patch.object(amde2, "_run_scheduler_command", side_effect=fake_cmd),
                patch.object(amde2, "_pid_matches", side_effect=lambda pid, r, c, s: pid == 55111 and c == cid),
                patch.object(amde2, "launch_guardian", side_effect=AssertionError("must not spawn duplicate")),
            ):
                res = amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
            self.assertEqual(res, 0)
            events = paths["events"].read_text(encoding="utf-8")
            self.assertIn("task_scheduler_guardian_adopted", events)

    def test_scheduler_run_timeout_without_guardian_ends_task_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-fail-") as tmp:
            root = Path(tmp)
            cid = "sched_fail_01"
            paths = _make_campaign_layout(root, cid)
            calls: list[list[str]] = []

            def fake_cmd(cmd, *, timeout):
                calls.append(list(cmd))
                if "/Query" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Ready", stderr="")
                if "/Run" in cmd:
                    raise subprocess.TimeoutExpired(cmd=list(cmd), timeout=timeout)
                if "/End" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="Ended", stderr="")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with (
                patch.object(amde2, "_is_windows", return_value=True),
                patch.object(amde2, "_run_scheduler_command", side_effect=fake_cmd),
                patch.object(amde2, "_pid_matches", return_value=False),
                patch.object(amde2, "launch_guardian", side_effect=AssertionError("must not spawn duplicate")),
                patch("amde.runtime.amde2.time.sleep", return_value=None),
                patch("amde.runtime.amde2.time.monotonic", side_effect=itertools.chain([0.0, 0.1], itertools.repeat(10.0))),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    amde2.resume_campaign(SimpleNamespace(root=str(root), campaign_id=cid, force_recover=False))
            self.assertIn("prevent duplicate guardians", str(ctx.exception))
            self.assertTrue(any("/End" in c for c in calls), f"Expected /End cleanup call in {calls}")
            self.assertIn("task_scheduler_start_timeout", paths["events"].read_text(encoding="utf-8"))

    def test_campaign_isolation_and_duplicate_guardian_lock_guard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="amde2-sched-iso-") as tmp:
            root = Path(tmp)
            cid_a = "camp_a"
            paths_a = _make_campaign_layout(root, cid_a)
            # Another campaign PID must NOT satisfy campaign A or block launch_guardian for campaign A
            amde2._atomic_json(paths_a["guardian"], {"pid": 99001, "campaign_id": "camp_b"})
            amde2._atomic_json(paths_a["guardian_lock"], {"pid": 99002, "run_id": cid_a})

            def pid_matcher(pid, r, c, script):
                # Only PID 99002 belongs to camp_a; 99001 belongs to camp_b
                return pid == 99002 and c == cid_a and script == "amde2.py"

            with patch.object(amde2, "_pid_matches", side_effect=pid_matcher):
                rc = amde2.launch_guardian(root.resolve(), cid_a)
            self.assertEqual(rc, 1)  # Blocked duplicate via guardian_lock match

            # Removing guardian_lock while leaving foreign 99001 must NOT pass _guardian_is_running_for_campaign
            paths_a["guardian_lock"].unlink()
            with patch.object(amde2, "_pid_matches", side_effect=pid_matcher):
                self.assertIsNone(amde2._guardian_is_running_for_campaign(root.resolve(), cid_a, paths_a))


if __name__ == "__main__":
    unittest.main()
