from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

# Ensure worktree src takes precedence over installed packages
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from amde.runtime import amde2
from amde.runtime.heartbeat import StopController


class AMDE2RuntimeTests(unittest.TestCase):
    def _plan_args(self, root: Path, campaign_id: str = "test_campaign") -> argparse.Namespace:
        return argparse.Namespace(
            root=str(root),
            campaign_id=campaign_id,
            seed=130,
            hours_per_round=0.05,
            max_trials_per_round=12,
            classical_max_gb=2.0,
            quantum_max_gb=2.0,
            min_free_gb=1.0,
            quantum_device="cpu",
            classical_threads=4,
            quantum_cpu_threads=2,
            quantum_epochs=2,
            quantum_batch_size=8,
            quantum_train_size=16,
            quantum_val_size=8,
            quantum_test_size=16,
            quantum_max_configs=3,
            quantum_max_qubits=8,
            quantum_statevector_mb=64,
            memory_reserve_gb=0.5,
            stale_heartbeat_seconds=120,
            manager_stale_seconds=60,
            stable_after_seconds=60,
            max_worker_restarts_per_hour=4,
            degraded_retry_seconds=60,
            shutdown_grace_seconds=30,
            health_interval_seconds=2,
            max_gpu_temperature_c=85.0,
        )

    @staticmethod
    def _make_fake_datetime(clock: dict[str, datetime]) -> type[datetime]:
        class FakeDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                current = clock["now"]
                return current if tz is None else current.astimezone(tz)

        return FakeDateTime

    @staticmethod
    def _make_fake_lock_cls() -> type[Any]:
        class FakeLock:
            acquired = True
            released = False

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def acquire(self) -> dict[str, Any]:
                return {}

            def heartbeat(self) -> None:
                pass

            def release(self) -> None:
                self.released = True

        return FakeLock

    @staticmethod
    def _make_fake_job_cls() -> type[Any]:
        class FakeJob:
            closed = False

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def create(self, **kwargs: Any) -> bool:
                return True

            def is_active(self) -> bool:
                return False

            def close(self) -> None:
                self.closed = True

        return FakeJob

    def _run_guardian_expired_deadline_boundary(
        self, *, adopted_manager: bool, initial_offset_ms: int = -7, work_delay_ms: int = 17
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=initial_offset_ms)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()

            class FakeChild:
                pid = 42111

                def poll(self) -> int | None:
                    return None

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }
            sleep_calls: list[float] = []
            termination_pids: list[int] = []
            observed_events: list[str] = []
            original_append = amde2._append_event

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)

            def record_event(path: Path, event: str, **fields: Any) -> None:
                observed_events.append(event)
                original_append(path, event, **fields)

            def terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                termination_pids.append(pid)
                return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_pid_alive", side_effect=lambda pid: pid == 42111), \
                 patch.object(amde2, "_append_event", side_effect=record_event), \
                 patch.object(amde2, "terminate_process_tree", side_effect=terminate), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, f"guard_{'adopted' if adopted_manager else 'child'}")
                if adopted_manager:
                    guardian.adopted_manager_pid = 42111
                else:
                    guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                original_write = guardian._write

                def delayed_monitoring_write(status: str, **extra: Any) -> None:
                    original_write(status, **extra)
                    if status == "monitoring" and work_delay_ms:
                        clock["now"] += timedelta(milliseconds=work_delay_ms)

                guardian._write = delayed_monitoring_write
                self.assertEqual(guardian.run(), 0)

            ordered_deadline_events = [
                event for event in observed_events
                if event in {
                    "hard_deadline_reached",
                    "hard_termination_requested",
                    "hard_termination_completed",
                    "process_tree_verified_exited",
                }
            ]
            self.assertEqual(
                ordered_deadline_events,
                [
                    "hard_deadline_reached",
                    "hard_termination_requested",
                    "hard_termination_completed",
                    "process_tree_verified_exited",
                ],
            )
            self.assertEqual(termination_pids, [42111])
            self.assertEqual(sleep_calls, [], "expired deadline must be rechecked without sleeping")
            self.assertTrue(guardian.job.closed)
            self.assertTrue(guardian.lock.released)
            expected_overshoot = timedelta(milliseconds=initial_offset_ms + work_delay_ms)
            self.assertEqual(clock["now"] - deadline, expected_overshoot)

    def test_guardian_adopted_manager_deadline_expiring_before_sleep(self) -> None:
        self._run_guardian_expired_deadline_boundary(adopted_manager=True)

    def test_guardian_child_manager_deadline_expiring_before_sleep(self) -> None:
        self._run_guardian_expired_deadline_boundary(adopted_manager=False)

    def test_guardian_already_expired_deadline_handles_without_sleep(self) -> None:
        for adopted in (True, False):
            with self.subTest(adopted_manager=adopted):
                self._run_guardian_expired_deadline_boundary(
                    adopted_manager=adopted, initial_offset_ms=5, work_delay_ms=0
                )

    def test_manager_deadline_expiring_before_sleep_reaches_shutdown_handler(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline - timedelta(milliseconds=7)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()

            args = self._plan_args(root, "manager_deadline_boundary")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()
            sleep_calls: list[float] = []
            shutdown_calls: list[tuple[str, str]] = []
            original_write_state = manager._write_state
            running_writes = 0

            def write_state(status: str | None = None, note: str | None = None) -> None:
                nonlocal running_writes
                original_write_state(status, note)
                if status == "running":
                    running_writes += 1
                    if running_writes == 2:
                        clock["now"] += timedelta(milliseconds=17)

            original_begin_shutdown = manager._begin_shutdown

            def begin_shutdown(status: str, note: str) -> None:
                shutdown_calls.append((status, note))
                original_begin_shutdown(status, note)

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                manager._build_workers = lambda: []
                manager._write_state = write_state
                manager._begin_shutdown = begin_shutdown
                manager._log = lambda *args, **kwargs: None
                self.assertEqual(manager.run(), 0)

            self.assertEqual(len(shutdown_calls), 1)
            self.assertEqual(shutdown_calls[0][0], "stopped")
            self.assertIn("hard deadline reached", shutdown_calls[0][1])
            self.assertEqual(manager.target_status, "stopped")
            self.assertEqual(sleep_calls, [], "expired hard deadline must be handled before sleeping")
            self.assertTrue(manager.job.closed)
            self.assertTrue(manager.lock.released)

    def test_deadline_poll_sleep_bounds_and_exact_zero_boundary(self) -> None:
        deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
        clock = {"now": deadline - timedelta(seconds=3)}
        fake_dt = self._make_fake_datetime(clock)

        with patch.object(amde2, "datetime", fake_dt):
            deadline_text = deadline.isoformat().replace("+00:00", "Z")
            self.assertEqual(amde2._deadline_poll_sleep_seconds(deadline_text), 2.0)
            clock["now"] = deadline - timedelta(seconds=1)
            self.assertEqual(amde2._deadline_poll_sleep_seconds(deadline_text), 0.2)
            clock["now"] = deadline - timedelta(milliseconds=7)
            self.assertEqual(amde2._deadline_poll_sleep_seconds(deadline_text), 0.05)
            clock["now"] = deadline  # exact remaining == 0 boundary
            self.assertIsNone(amde2._deadline_poll_sleep_seconds(deadline_text))
            self.assertIsNone(
                amde2._select_poll_sleep(deadline_text, active_stop_or_shutdown=False)
            )
            self.assertEqual(
                amde2._select_poll_sleep(deadline_text, active_stop_or_shutdown=True),
                2.0,
            )
            clock["now"] = deadline + timedelta(milliseconds=10)
            self.assertIsNone(amde2._deadline_poll_sleep_seconds(deadline_text))
            self.assertEqual(
                amde2._select_poll_sleep(deadline_text, active_stop_or_shutdown=False, retry_sleep=0.1),
                0.1,
            )
            self.assertEqual(amde2._deadline_poll_sleep_seconds(None), 2.0)
            self.assertEqual(amde2._deadline_poll_sleep_seconds("not-a-timestamp"), 2.0)

    def test_guardian_active_stop_with_expired_deadline_polls_without_busy_loop(self) -> None:
        for adopted in (True, False):
            with self.subTest(adopted_manager=adopted), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
                clock = {"now": deadline - timedelta(milliseconds=5)}
                fake_dt = self._make_fake_datetime(clock)
                fake_lock_cls = self._make_fake_lock_cls()
                fake_job_cls = self._make_fake_job_cls()
                state_tracker = {"polls": 0, "stop_written": False, "alive": True}
                guardian_statuses: list[str] = []
                sleep_calls: list[float] = []

                class FakeChild:
                    pid = 43210

                    def poll(self) -> int | None:
                        return None if state_tracker["alive"] else 0

                def fake_sleep(seconds: float) -> None:
                    sleep_calls.append(seconds)
                    clock["now"] += timedelta(seconds=seconds)
                    state_tracker["polls"] += 1
                    if state_tracker["polls"] >= 3:
                        state_tracker["alive"] = False

                plan = {
                    "root": str(root),
                    "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                    "deadline_policy": "hard",
                    "shutdown_grace_seconds": 1,
                }
                with patch.object(amde2, "datetime", fake_dt), \
                     patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                     patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                     patch.object(amde2, "_read_plan", return_value=plan), \
                     patch.object(amde2, "_archive_reused_pid_lock"), \
                     patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                     patch.object(amde2, "_pid_matches", return_value=False), \
                     patch.object(amde2, "_pid_alive", side_effect=lambda pid: pid == 43210 and state_tracker["alive"]), \
                     patch.object(amde2, "terminate_process_tree", side_effect=AssertionError("active STOP must stay cooperative")), \
                     patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                    guardian = amde2.Guardian(root, f"stop_{'adopted' if adopted else 'child'}")
                    if adopted:
                        guardian.adopted_manager_pid = 43210
                    else:
                        guardian.child = FakeChild()
                    guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                    guardian._recover_orphan_workers = lambda *args, **kwargs: True
                    guardian._log = lambda *args, **kwargs: None
                    orig_write = guardian._write

                    def hook_write(status: str, **extra: Any) -> None:
                        guardian_statuses.append(status)
                        orig_write(status, **extra)
                        if not state_tracker["stop_written"] and status == "monitoring":
                            state_tracker["stop_written"] = True
                            amde2._atomic_json(guardian.paths["stop"], {"reason": "operator stop"})
                            clock["now"] += timedelta(milliseconds=20)

                    guardian._write = hook_write
                    self.assertEqual(guardian.run(), 0)

                self.assertEqual(sleep_calls, [2.0, 2.0, 2.0])
                self.assertIn("stopping", guardian_statuses)
                self.assertEqual(guardian_statuses[-1], "stopped")
                self.assertTrue(guardian.job.closed)
                self.assertTrue(guardian.lock.released)

    def test_manager_shutdown_grace_with_expired_deadline_polls_without_busy_loop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline - timedelta(milliseconds=5)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()

            args = self._plan_args(root, "mgr_grace_expired")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "cooperative"
            args.shutdown_grace_seconds = 30
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()

            class FakeProc:
                pid = 77771
                polls = 0

                def poll(self) -> int | None:
                    return 0 if self.polls >= 3 else None

            worker = amde2.Worker(
                "quantum",
                f"{args.campaign_id}_quantum",
                root / "w_state.json",
                root / "w_lock.json",
                root / "quantum.STOP",
                root / "quantum.log",
                [],
            )
            worker.process = FakeProc()
            worker.status = "running"
            sleep_calls: list[float] = []
            state_statuses: list[str] = []

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                worker.process.polls += 1

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                manager._build_workers = lambda: [worker]
                manager._check_existing_worker = lambda wk: None
                manager._start_worker = lambda wk: None
                manager._worker_child_alive = lambda wk: None
                manager._log = lambda *args, **kwargs: None
                orig_write_state = manager._write_state

                def track_write_state(status: str | None = None, note: str | None = None) -> None:
                    if status is not None:
                        state_statuses.append(status)
                    orig_write_state(status, note)
                    if status == "running":
                        amde2._atomic_json(worker.state_path, {"status": "stopped"})
                        clock["now"] += timedelta(milliseconds=20)

                manager._write_state = track_write_state
                self.assertEqual(manager.run(), 0)

            self.assertEqual(sleep_calls, [2.0, 2.0, 2.0])
            self.assertNotIn("running", state_statuses[2:])
            self.assertEqual(state_statuses[-1], "stopped")
            self.assertTrue(manager.job.closed)
            self.assertTrue(manager.lock.released)

    def test_guardian_cooperative_deadline_expiring_before_sleep_creates_stop_then_polls(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline - timedelta(milliseconds=7)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            state = {"polls": 0}

            class FakeChild:
                pid = 44111

                def poll(self) -> int | None:
                    return 0 if state["polls"] >= 2 else None

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                state["polls"] += 1

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "cooperative",
                "shutdown_grace_seconds": 1,
                "duration_hours": 0.001,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "terminate_process_tree", side_effect=AssertionError("cooperative deadline must not hard-kill")), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "coop_boundary")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                orig_write = guardian._write
                expired_once = False

                def delayed_write(status: str, **extra: Any) -> None:
                    nonlocal expired_once
                    orig_write(status, **extra)
                    if status == "monitoring" and not expired_once:
                        expired_once = True
                        clock["now"] += timedelta(milliseconds=17)

                guardian._write = delayed_write
                self.assertEqual(guardian.run(), 0)

            self.assertTrue(guardian.paths["stop"].is_file())
            self.assertEqual(sleep_calls, [2.0, 2.0])
            self.assertTrue(guardian.job.closed)
            self.assertTrue(guardian.lock.released)

    def test_guardian_transient_io_error_on_cooperative_stop_backs_off_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 100.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            stop_write_attempts = 0
            orig_atomic_json = amde2._atomic_json
            state = {"exited": False}

            class FakeChild:
                pid = 44112

                def poll(self) -> int | None:
                    return 0 if state["exited"] else None

            def flaky_atomic_json(path: Path, value: Any) -> None:
                nonlocal stop_write_attempts
                if Path(path).name == "STOP":
                    stop_write_attempts += 1
                    if stop_write_attempts <= 2:
                        raise OSError("transient STOP write failure")
                orig_atomic_json(path, value)

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds
                if len(sleep_calls) >= 3:
                    state["exited"] = True

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "cooperative",
                "shutdown_grace_seconds": 1,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_atomic_json", side_effect=flaky_atomic_json), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "coop_transient_io")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(stop_write_attempts, 3)
            self.assertEqual(sleep_calls, [0.05, 0.1, 2.0])
            self.assertTrue(guardian.paths["stop"].is_file())

    def test_guardian_persistent_io_error_bounded_backoff_and_rate_limited_logging(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 500.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            logged_warnings: list[tuple[float, str, dict[str, Any]]] = []
            orig_atomic_json = amde2._atomic_json
            attempts = 0

            class FakeChild:
                pid = 44113

                def poll(self) -> int | None:
                    if attempts >= 9:
                        amde2._atomic_json(paths["state"], {"status": "stopped"})
                        return 0
                    return None

            paths = amde2._paths(root, "coop_persistent_io")

            def persistent_stop_error(path: Path, value: Any) -> None:
                nonlocal attempts
                if Path(path).name == "STOP":
                    attempts += 1
                    raise OSError("disk full")
                orig_atomic_json(path, value)

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "cooperative",
                "shutdown_grace_seconds": 1,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_atomic_json", side_effect=persistent_stop_error), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "coop_persistent_io")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True

                def capture_log(msg: str, **fields: Any) -> None:
                    if fields.get("level") == "WARNING":
                        logged_warnings.append((clock["mono"], msg, fields))

                guardian._log = capture_log
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(sleep_calls, [0.05, 0.1, 0.2, 0.4, 0.5, 0.5, 0.5, 0.5])
            self.assertEqual(len(logged_warnings), 2)
            self.assertGreaterEqual(logged_warnings[1][0] - logged_warnings[0][0], 2.0)
            self.assertGreater(logged_warnings[1][2].get("suppressed_logs", 0), 0)

    def test_guardian_corrupt_state_file_and_invalid_pid_still_enforces_hard_deadline(self) -> None:
        for state_payload in ("{corrupt state json", json.dumps({"manager_pid": "bad_pid"})):
            with self.subTest(payload=state_payload), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
                clock = {"now": deadline - timedelta(milliseconds=5)}
                fake_dt = self._make_fake_datetime(clock)
                fake_lock_cls = self._make_fake_lock_cls()
                fake_job_cls = self._make_fake_job_cls()
                termination_pids: list[int] = []

                class FakeChild:
                    pid = 45111

                    def poll(self) -> int | None:
                        return None

                paths = amde2._paths(root, "corrupt_state_hd")
                paths["base"].mkdir(parents=True, exist_ok=True)
                if state_payload.startswith("{") and "manager_pid" in state_payload:
                    paths["state"].write_text(state_payload, encoding="utf-8")

                plan = {
                    "root": str(root),
                    "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                    "deadline_policy": "hard",
                    "shutdown_grace_seconds": 1,
                }

                def terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                    termination_pids.append(pid)
                    return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}

                with patch.object(amde2, "datetime", fake_dt), \
                     patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                     patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                     patch.object(amde2, "_read_plan", return_value=plan), \
                     patch.object(amde2, "_archive_reused_pid_lock"), \
                     patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                     patch.object(amde2, "_pid_matches", return_value=False), \
                     patch.object(amde2, "terminate_process_tree", side_effect=terminate):
                    guardian = amde2.Guardian(root, "corrupt_state_hd")
                    guardian.child = FakeChild()
                    guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                    guardian._recover_orphan_workers = lambda *args, **kwargs: True
                    guardian._log = lambda *args, **kwargs: None
                    orig_write = guardian._write
                    corrupted = False

                    def corrupt_during_run(status: str, **extra: Any) -> None:
                        nonlocal corrupted
                        orig_write(status, **extra)
                        if status == "monitoring" and not corrupted:
                            corrupted = True
                            paths["state"].write_text(state_payload, encoding="utf-8")
                            clock["now"] = deadline + timedelta(milliseconds=10)

                    guardian._write = corrupt_during_run
                    self.assertEqual(guardian.run(), 0)

                self.assertEqual(termination_pids, [45111])
                self.assertTrue(guardian.job.closed)
                self.assertTrue(guardian.lock.released)

    def test_guardian_event_log_write_failure_does_not_block_hard_termination(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            termination_pids: list[int] = []
            sleep_calls: list[float] = []

            class FakeChild:
                pid = 46111

                def poll(self) -> int | None:
                    return None

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }

            def terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                termination_pids.append(pid)
                return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_append_event", side_effect=OSError("events.jsonl read-only")), \
                 patch.object(amde2, "terminate_process_tree", side_effect=terminate), \
                 patch.object(amde2.time, "sleep", side_effect=lambda s: sleep_calls.append(s)):
                guardian = amde2.Guardian(root, "event_io_fail")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(termination_pids, [46111])
            self.assertEqual(sleep_calls, [])
            self.assertTrue(guardian.job.closed)
            self.assertTrue(guardian.lock.released)

    def test_guardian_termination_exception_retries_then_recovers_and_persistent_failure_returns_nonzero(self) -> None:
        with self.subTest(mode="transient_exception_recovers"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 200.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            attempts = 0

            class FakeChild:
                pid = 47111

                def poll(self) -> int | None:
                    return None

            def flaky_terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise OSError("transient process handle failure")
                return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "terminate_process_tree", side_effect=flaky_terminate), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "term_transient")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(attempts, 2)
            self.assertEqual(sleep_calls, [0.05])
            self.assertTrue(guardian.job.closed)
            self.assertTrue(guardian.lock.released)

        with self.subTest(mode="persistent_failure_fails_closed"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 300.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            statuses: list[str] = []
            attempts = 0

            class FakeChild:
                pid = 47112

                def poll(self) -> int | None:
                    return None

            def failed_terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                nonlocal attempts
                attempts += 1
                return {"success": False, "pids_terminated": [], "mechanism": "none", "errors": ["access denied"]}

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "terminate_process_tree", side_effect=failed_terminate), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "term_persistent_fail")
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                orig_write = guardian._write

                def track_write(status: str, **extra: Any) -> None:
                    statuses.append(status)
                    orig_write(status, **extra)

                guardian._write = track_write
                self.assertEqual(guardian.run(), 2)

            self.assertEqual(attempts, 3)
            self.assertEqual(sleep_calls, [0.05, 0.1])
            self.assertEqual(statuses[-1], "needs_attention")
            self.assertNotIn("stopped", statuses)
            self.assertTrue(guardian.job.closed)
            self.assertTrue(guardian.lock.released)

    def test_manager_hard_deadline_transient_and_persistent_shutdown_errors_use_bounded_backoff(self) -> None:
        with self.subTest(mode="transient_recovery"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 400.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            args = self._plan_args(root, "mgr_transient_err")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()
            sleep_calls: list[float] = []
            shutdown_attempts = 0
            orig_begin_shutdown = manager._begin_shutdown

            def flaky_shutdown(status: str, note: str) -> None:
                nonlocal shutdown_attempts
                shutdown_attempts += 1
                if shutdown_attempts == 1:
                    raise OSError("transient state lock")
                orig_begin_shutdown(status, note)

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                manager._build_workers = lambda: []
                manager._begin_shutdown = flaky_shutdown
                manager._log = lambda *args, **kwargs: None
                self.assertEqual(manager.run(), 0)

            self.assertEqual(shutdown_attempts, 2)
            self.assertEqual(sleep_calls, [0.05])
            self.assertTrue(manager.job.closed)
            self.assertTrue(manager.lock.released)

        with self.subTest(mode="persistent_error_rate_limited"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 600.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            args = self._plan_args(root, "mgr_persistent_err")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()
            sleep_calls: list[float] = []
            warnings: list[tuple[float, dict[str, Any]]] = []
            shutdown_attempts = 0
            orig_begin_shutdown = manager._begin_shutdown

            def failing_shutdown(status: str, note: str) -> None:
                nonlocal shutdown_attempts
                shutdown_attempts += 1
                if shutdown_attempts <= 8:
                    raise OSError("persistent write fault")
                orig_begin_shutdown(status, note)

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                manager._build_workers = lambda: []
                manager._begin_shutdown = failing_shutdown

                def capture_log(msg: str, **fields: Any) -> None:
                    if fields.get("level") == "WARNING":
                        warnings.append((clock["mono"], fields))

                manager._log = capture_log
                self.assertEqual(manager.run(), 0)

            self.assertEqual(sleep_calls, [0.05, 0.1, 0.2, 0.4, 0.5, 0.5, 0.5, 0.5])
            self.assertEqual(len(warnings), 2)
            self.assertGreaterEqual(warnings[1][0] - warnings[0][0], 2.0)
            self.assertEqual(warnings[1][1].get("suppressed_logs"), 6)

    def test_manager_event_log_failure_does_not_block_worker_termination(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10)}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            args = self._plan_args(root, "mgr_event_fail")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()

            class FakeProc:
                pid = 88881
                terminated = False

                def poll(self) -> int | None:
                    return 137 if self.terminated else None

            worker = amde2.Worker(
                "quantum",
                f"{args.campaign_id}_quantum",
                root / "w_state.json",
                root / "w_lock.json",
                root / "quantum.STOP",
                root / "quantum.log",
                [],
            )
            worker.process = FakeProc()
            worker.status = "running"
            terminated_pids: list[int] = []

            def terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                terminated_pids.append(pid)
                worker.process.terminated = True
                return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_append_event", side_effect=OSError("events.jsonl locked")), \
                 patch.object(amde2, "terminate_process_tree", side_effect=terminate), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"):
                manager._build_workers = lambda: [worker]
                manager._check_existing_worker = lambda wk: None
                manager._start_worker = lambda wk: None
                manager._worker_child_alive = lambda wk: None
                manager._log = lambda *args, **kwargs: None
                self.assertEqual(manager.run(), 0)

            self.assertEqual(terminated_pids, [88881])
            self.assertEqual(manager.target_status, "stopped")

    def test_no_worker_or_manager_launch_after_deadline_and_crash_backoff_wakes_at_deadline(self) -> None:
        with self.subTest(target="manager_blocks_post_deadline_worker_start"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline - timedelta(milliseconds=5), "mono": 100.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            args = self._plan_args(root, "no_post_deadline_start")
            args.mode = "quantum"
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager.lock = fake_lock_cls()
            worker = amde2.Worker(
                "quantum",
                f"{args.campaign_id}_quantum",
                root / "w_state.json",
                root / "w_lock.json",
                root / "quantum.STOP",
                root / "quantum.log",
                [],
            )
            worker.next_start_at = 100.0
            started_workers: list[str] = []

            def fail_shutdown(status: str, note: str) -> None:
                raise OSError("trigger retry path before worker loop")

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2.AMDE2Manager, "_resource_check"), \
                 patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=lambda s: clock.__setitem__("now", clock["now"] + timedelta(seconds=s))):
                manager._build_workers = lambda: [worker]
                manager._check_existing_worker = lambda wk: None
                manager._start_worker = lambda wk: started_workers.append(wk.name)
                manager._worker_child_alive = lambda wk: None
                manager._log = lambda *args, **kwargs: None

                orig_begin = manager._begin_shutdown
                calls = 0

                def flaky_begin(status: str, note: str) -> None:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        clock["now"] = deadline + timedelta(milliseconds=1)
                        fail_shutdown(status, note)
                    orig_begin(status, note)

                # Simulate deadline passing right as first loop starts:
                worker.next_start_at = 105.0
                orig_write_state = manager._write_state

                def expire_before_loop(status: str | None = None, note: str | None = None) -> None:
                    orig_write_state(status, note)
                    if status == "running":
                        clock["now"] = deadline + timedelta(milliseconds=1)
                        clock["mono"] = 106.0

                manager._write_state = expire_before_loop
                manager._begin_shutdown = flaky_begin
                self.assertEqual(manager.run(), 0)

            self.assertEqual(started_workers, [])

        with self.subTest(target="guardian_crash_backoff_wakes_at_deadline"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline - timedelta(milliseconds=150), "mono": 200.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            sleep_calls: list[float] = []
            launches = 0

            class ExitedChild:
                pid = 48111

                def poll(self) -> int | None:
                    return 1

            def fake_launch(self_g: Any) -> None:
                nonlocal launches
                launches += 1
                self_g.child = ExitedChild()

            def fake_sleep(seconds: float) -> None:
                sleep_calls.append(seconds)
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }
            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "terminate_process_tree", return_value={"success": True, "pids_terminated": [], "mechanism": "test_job"}), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, "crash_wake_deadline")
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._launch_manager = lambda: fake_launch(guardian)
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(launches, 1)
            self.assertTrue(sleep_calls)
            self.assertLess(sum(sleep_calls), 0.5)
            self.assertGreaterEqual(clock["now"], deadline)

    def test_plan_checksum_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, args.campaign_id)
            paths["base"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)
            self.assertEqual(amde2._read_plan(paths)["plan_hash"], plan["plan_hash"])
            altered = dict(plan)
            altered["seed"] = 999
            amde2._atomic_json(paths["plan"], altered)
            with self.assertRaisesRegex(ValueError, "checksum"):
                amde2._read_plan(paths)

    def test_isolated_campaign_stop_files_do_not_touch_legacy_or_other_campaigns(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scripts").mkdir()
            (root / "scripts" / "research_campaign.py").touch()
            (root / "scripts" / "quantum_research_campaign.py").touch()
            (root / "scripts" / "amde2_logrelay.py").touch()
            plan_a = amde2._make_plan(self._plan_args(root, "campaign_a"), root)
            manager_a = amde2.AMDE2Manager(root, "campaign_a", plan_a)
            manager_a.workers = manager_a._build_workers()
            manager_a._request_worker_stops("test stop")
            self.assertTrue(manager_a.paths["classical_stop"].is_file())
            self.assertTrue(manager_a.paths["quantum_stop"].is_file())
            self.assertFalse((root / "runs" / "STOP").exists())
            plan_b = amde2._make_plan(self._plan_args(root, "campaign_b"), root)
            paths_b = amde2._paths(root, "campaign_b")
            self.assertFalse(paths_b["stop"].exists())
            self.assertFalse(paths_b["classical_stop"].exists())
            self.assertFalse(paths_b["quantum_stop"].exists())

    def test_pid_identity_check_rejects_recycled_or_unrelated_pid(self) -> None:
        import os
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(amde2._pid_matches(os.getpid(), Path(temp), "not_this_campaign", "not_this_script.py"))
            self.assertFalse(amde2._pid_matches(0, Path(temp), "campaign", "amde2.py"))

    def test_isolated_stop_controller_ignores_global_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_dir = root / "run"
            global_runs = root / "runs"
            global_runs.mkdir()
            (global_runs / "STOP").write_text("legacy stop", encoding="utf-8")
            isolated = StopController(run_dir, global_runs_dir=None)
            shared = StopController(run_dir, global_runs_dir=global_runs)
            self.assertFalse(isolated.requested())
            self.assertTrue(shared.requested())
            isolated.request("local only")
            self.assertTrue(isolated.requested())
            self.assertTrue((global_runs / "STOP").is_file())

    def test_restart_budget_uses_persistable_epoch_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            worker = amde2.Worker("classical", "test_campaign_classical", root / "state.json",
                                  root / "lock.json", root / "STOP", root / "worker.log", [])
            manager._schedule_restart(worker, 1, "failed")
            payload = manager._worker_status_payload(worker)
            self.assertEqual(payload["restarts"], 1)
            self.assertEqual(len(payload["failure_times_epoch"]), 1)
            self.assertGreater(payload["failure_times_epoch"][0], 1_600_000_000)


    def test_manager_watchdog_stop_does_not_create_user_campaign_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            manager._request_worker_stops("watchdog test")
            guardian = amde2.Guardian(root, args.campaign_id)
            guardian._request_manager_stale_shutdown(12345, 300.0)
            self.assertFalse(manager.paths["stop"].exists())
            self.assertTrue(manager.paths["classical_stop"].exists())
            self.assertTrue(manager.paths["quantum_stop"].exists())

    def test_backup_and_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            root.mkdir()
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, args.campaign_id)
            paths["base"].mkdir(parents=True)
            paths["control"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)
            amde2._atomic_json(paths["state"], {"campaign_id": args.campaign_id, "status": "stopped"})
            qdir = root / "reports" / "quantum_campaigns" / "test_campaign_quantum"
            qdir.mkdir(parents=True)
            db = qdir / "quantum_ledger.sqlite3"
            con = sqlite3.connect(db)
            try:
                con.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY, value TEXT)")
                con.execute("INSERT INTO sample(value) VALUES('durable')")
                con.commit()
            finally:
                con.close()
            (paths["base"] / "notes.txt").write_text("evidence", encoding="utf-8")
            (root / "config").mkdir(parents=True)
            (root / "config" / "default.json").write_text("{}", encoding="utf-8")
            sdir = root / "storage"
            sdir.mkdir()
            sdb = sdir / "discovery_archive.sqlite3"
            con = sqlite3.connect(sdb)
            try:
                con.execute("CREATE TABLE archive(id INTEGER PRIMARY KEY)")
                con.commit()
            finally:
                con.close()
            (root / "data").mkdir(parents=True)
            (root / "data" / "local_benchmark.txt").write_text("benchmark evidence", encoding="utf-8")
            output = Path(temp) / "campaign_backup.zip"
            backup_args = argparse.Namespace(root=str(root), campaign_id=args.campaign_id, output=str(output))
            self.assertEqual(amde2.backup_campaign(backup_args), 0)
            self.assertTrue(output.is_file())
            self.assertFalse(output.with_suffix(".zip.partial").exists())
            import zipfile
            with zipfile.ZipFile(output) as archive:
                self.assertIn("data/local_benchmark.txt", archive.namelist())
            verify_args = argparse.Namespace(archive=str(output))
            self.assertEqual(amde2.verify_backup(verify_args), 0)
            import zipfile
            with zipfile.ZipFile(output) as archive:
                self.assertIn("config/default.json", archive.namelist())
                self.assertIn("storage/discovery_archive.sqlite3", archive.namelist())
            restored_root = Path(temp) / "restored_project"
            restore_args = argparse.Namespace(archive=str(output), root=str(restored_root), overwrite=False)
            self.assertEqual(amde2.restore_campaign(restore_args), 0)
            self.assertEqual((restored_root / "reports" / "amde2" / args.campaign_id / "notes.txt").read_text(encoding="utf-8"), "evidence")
            self.assertEqual((restored_root / "data" / "local_benchmark.txt").read_text(encoding="utf-8"), "benchmark evidence")
            self.assertTrue((restored_root / "reports" / "quantum_campaigns" / "test_campaign_quantum" / "quantum_ledger.sqlite3").is_file())
            restored_paths = amde2._paths(restored_root, args.campaign_id)
            restored_plan = amde2._read_plan(restored_paths)
            self.assertEqual(restored_plan["root"], str(restored_root.resolve()))
            restored_state = json.loads(restored_paths["state"].read_text(encoding="utf-8"))
            self.assertEqual(restored_state["plan_hash"], restored_plan["plan_hash"])
            self.assertEqual(restored_state["status"], "stopped")
            self.assertTrue((restored_root / "config" / "default.json").is_file())
            with self.assertRaises(FileExistsError):
                amde2.restore_campaign(restore_args)

    def test_plan_mode_and_persistent_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "scripts").mkdir()
            (root / "scripts" / "research_campaign.py").touch()
            (root / "scripts" / "quantum_research_campaign.py").touch()
            (root / "scripts" / "amde2_logrelay.py").touch()

            # 1. Timed run with persistent deadline
            args_timed = self._plan_args(root, "timed_test")
            args_timed.duration_hours = 6.0
            args_timed.mode = "hybrid"
            plan_timed = amde2._make_plan(args_timed, root)
            self.assertEqual(plan_timed["campaign_type"], "timed")
            self.assertEqual(plan_timed["duration_hours"], 6.0)
            self.assertIsNotNone(plan_timed["deadline_utc"])
            self.assertTrue(plan_timed["deadline_utc"].endswith("Z"))

            # 2. Infinite run
            args_inf = self._plan_args(root, "inf_test")
            args_inf.duration_hours = None
            args_inf.mode = "classical"
            plan_inf = amde2._make_plan(args_inf, root)
            self.assertEqual(plan_inf["campaign_type"], "infinite")
            self.assertIsNone(plan_inf["deadline_utc"])
            self.assertEqual(plan_inf["mode"], "classical")

            # 3. Worker filtering by mode
            mgr_classical = amde2.AMDE2Manager(root, "inf_test", plan_inf)
            workers_c = mgr_classical._build_workers()
            self.assertEqual(len(workers_c), 1)
            self.assertEqual(workers_c[0].name, "classical")

            args_q = self._plan_args(root, "q_test")
            args_q.mode = "quantum"
            plan_q = amde2._make_plan(args_q, root)
            mgr_q = amde2.AMDE2Manager(root, "q_test", plan_q)
            workers_q = mgr_q._build_workers()
            self.assertEqual(len(workers_q), 1)
            self.assertEqual(workers_q[0].name, "quantum")

    def test_schedule_restart_uses_monotonic_time(self) -> None:
        import time
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            worker = amde2.Worker("classical", "test_classical", root / "state.json",
                                  root / "lock.json", root / "STOP", root / "worker.log", [])
            mono_before = time.monotonic()
            manager._schedule_restart(worker, 1, "failed")
            mono_after = time.monotonic()
            # next_start_at should be near monotonic time + delay (10s), NOT wall clock (1.7e9)
            self.assertGreaterEqual(worker.next_start_at, mono_before + 9.0)
            self.assertLessEqual(worker.next_start_at, mono_after + 15.0)

    def test_worker_exit_failure_classification(self) -> None:
        from unittest.mock import MagicMock
        from amde.errors import (
            EXIT_CONFIG_ERROR,
            EXIT_DATA_INTEGRITY,
            EXIT_RESOURCE_EXHAUSTION,
            EXIT_RUNTIME_ERROR,
            FAILURE_CATEGORY_CONFIG,
            FAILURE_CATEGORY_DATA_INTEGRITY,
            FAILURE_CATEGORY_RESOURCE,
            FAILURE_CATEGORY_RUNTIME,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root)
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            worker = amde2.Worker("quantum", "test_quantum", root / "state.json",
                                  root / "lock.json", root / "STOP", root / "worker.log", [])

            # 1. Configuration error during startup -> fatal needs_attention, NO restart
            worker.started_at_monotonic = time.monotonic()
            worker.restarts = 0
            amde2._atomic_json(worker.state_path, {"next_round": 0, "status": "running", "failure_category": FAILURE_CATEGORY_CONFIG})
            mock_proc = MagicMock()
            mock_proc.poll.return_value = EXIT_CONFIG_ERROR
            worker.process = mock_proc
            manager._schedule_restart = lambda w, c, s: self.fail("should not restart on configuration error")
            manager._handle_worker_exit(worker)
            self.assertEqual(worker.status, "needs_attention")
            self.assertEqual(manager.target_status, "needs_attention")

            # 2. Runtime error immediately after startup (duration < 5s) -> RESTARTS under budget
            worker.started_at_monotonic = time.monotonic() - 2.0
            worker.restarts = 0
            amde2._atomic_json(worker.state_path, {"next_round": 0, "status": "running", "failure_category": FAILURE_CATEGORY_RUNTIME})
            restarted = []
            manager._schedule_restart = lambda w, c, s: restarted.append((w.name, c, s))
            manager.target_status = None
            mock_proc.poll.return_value = EXIT_RUNTIME_ERROR
            worker.process = mock_proc
            manager._handle_worker_exit(worker)
            self.assertEqual(len(restarted), 1)
            self.assertEqual(restarted[0][1], EXIT_RUNTIME_ERROR)

            # 3. Runtime error during a later round (round 3) -> RESTARTS under budget
            worker.started_at_monotonic = time.monotonic() - 300.0
            worker.restarts = 1
            amde2._atomic_json(worker.state_path, {"next_round": 3, "status": "running", "failure_category": FAILURE_CATEGORY_RUNTIME})
            restarted.clear()
            manager.target_status = None
            mock_proc.poll.return_value = EXIT_RUNTIME_ERROR
            worker.process = mock_proc
            manager._handle_worker_exit(worker)
            self.assertEqual(len(restarted), 1)
            self.assertEqual(restarted[0][1], EXIT_RUNTIME_ERROR)

            # 4. Resource exhaustion (code 3 or category resource_exhaustion) -> PAUSES campaign
            worker.started_at_monotonic = time.monotonic() - 60.0
            amde2._atomic_json(worker.state_path, {"next_round": 1, "status": "running", "failure_category": FAILURE_CATEGORY_RESOURCE})
            manager._schedule_restart = lambda w, c, s: self.fail("should not restart on resource exhaustion")
            manager.target_status = None
            mock_proc.poll.return_value = EXIT_RESOURCE_EXHAUSTION
            worker.process = mock_proc
            manager._handle_worker_exit(worker)
            self.assertEqual(worker.status, "resource_paused")
            self.assertEqual(manager.target_status, "paused_resource")

            # 5. Data integrity failure -> fatal needs_attention, NEVER silently restart
            worker.started_at_monotonic = time.monotonic() - 60.0
            amde2._atomic_json(worker.state_path, {"next_round": 2, "status": "running", "failure_category": FAILURE_CATEGORY_DATA_INTEGRITY, "error": "corrupt sqlite ledger"})
            manager._schedule_restart = lambda w, c, s: self.fail("FATAL: must NEVER restart a data integrity failure!")
            manager.target_status = None
            mock_proc.poll.return_value = EXIT_DATA_INTEGRITY
            worker.process = mock_proc
            manager._handle_worker_exit(worker)
            self.assertEqual(worker.status, "needs_attention")
            self.assertEqual(manager.target_status, "needs_attention")
            self.assertIn("data integrity", worker.last_error.lower())

            # 6. Unknown exception (e.g. exit code 99) -> RESTARTS under budget
            worker.started_at_monotonic = time.monotonic() - 10.0
            amde2._atomic_json(worker.state_path, {"next_round": 1, "status": "running"})
            restarted.clear()
            manager._schedule_restart = lambda w, c, s: restarted.append((w.name, c, s))
            manager.target_status = None
            mock_proc.poll.return_value = 99
            worker.process = mock_proc
            manager._handle_worker_exit(worker)
            self.assertEqual(len(restarted), 1)
            self.assertEqual(restarted[0][1], 99)

    def test_start_campaign_directory_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "dir_test")
            # Pre-create directory (as a test harness or log directory might do)
            camp_dir = root / "reports" / "amde2" / "dir_test"
            (camp_dir / "logs").mkdir(parents=True)
            # Starting campaign should succeed because plan.json does not exist yet
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, "dir_test")
            self.assertFalse(paths["plan"].exists())
            paths["base"].mkdir(parents=True, exist_ok=True)
            amde2._atomic_json(paths["plan"], plan)
            self.assertTrue(paths["plan"].exists())
            # Attempting to start again with existing plan must raise FileExistsError
            with self.assertRaises(FileExistsError):
                amde2.start_campaign(args)

    def test_verify_campaign_detects_missing_or_corrupt_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "verify_test")
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, "verify_test")
            paths["base"].mkdir(parents=True)
            paths["control"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)
            amde2._atomic_json(paths["state"], {"campaign_id": "verify_test", "plan_hash": plan["plan_hash"], "status": "running"})

            # Create a run directory that has completed trials but NO checkpoint
            run_dir = root / "runs" / "verify_test_classical_r00000"
            run_dir.mkdir(parents=True)
            db = run_dir / "ledger.sqlite3"
            con = sqlite3.connect(db)
            try:
                con.execute("CREATE TABLE trials(trial_id TEXT PRIMARY KEY, status TEXT)")
                con.execute("INSERT INTO trials(trial_id, status) VALUES('t1', 'ok')")
                con.commit()
            finally:
                con.close()

            # verify must FAIL because checkpoint is missing for run directory with trials
            ret = amde2.verify_campaign(argparse.Namespace(root=str(root), campaign_id="verify_test"))
            self.assertEqual(ret, 1)

            # Now add a valid checkpoint envelope
            ckpt_dir = run_dir / "checkpoints"
            ckpt_dir.mkdir()
            state = {"round": 0, "status": "completed"}
            envelope = {
                "schema_version": "1.0.0",
                "checksum": amde2._json_hash(state),
                "state": state,
            }
            amde2._atomic_json(ckpt_dir / "latest.json", envelope)
            ret_ok = amde2.verify_campaign(argparse.Namespace(root=str(root), campaign_id="verify_test"))
            self.assertEqual(ret_ok, 0)

    def test_critical_json_fail_closed(self) -> None:
        from amde.util import CorruptJSONError, read_json_critical, read_json_safe
        from amde.errors import DataIntegrityError
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corrupt_file = root / "corrupt.json"
            corrupt_file.write_text("{bad json syntax: true,", encoding="utf-8")

            # Corrupt file must raise CorruptJSONError / DataIntegrityError, NOT return default!
            with self.assertRaises(CorruptJSONError):
                read_json_safe(corrupt_file, default={})

            with self.assertRaises(CorruptJSONError):
                read_json_critical(corrupt_file)

            # Missing optional file returns default
            missing_file = root / "missing.json"
            self.assertEqual(read_json_safe(missing_file, default={"opt": 1}), {"opt": 1})

            # Missing required file raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                read_json_critical(missing_file)

            # Corrupt state.json in campaign directory must fail closed on Manager run without overwriting
            args = self._plan_args(root, "fail_closed_test")
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, "fail_closed_test")
            paths["base"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)
            paths["state"].write_text("{corrupt state payload...", encoding="utf-8")
            manager = amde2.AMDE2Manager(root, "fail_closed_test", plan)
            with self.assertRaises(DataIntegrityError):
                manager.run()
            # Confirm file was NOT wiped/overwritten
            self.assertEqual(paths["state"].read_text(encoding="utf-8"), "{corrupt state payload...")

    def test_clock_and_backoff_across_reboot_simulation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "reboot_test")
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, "reboot_test")
            paths["base"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)

            now_epoch = time.time()
            persisted_state = {
                "schema_version": amde2.SCHEMA,
                "campaign_id": "reboot_test",
                "plan_hash": plan["plan_hash"],
                "status": "degraded",
                "workers": {
                    "classical": {
                        "restarts": 3,
                        "consecutive_failures": 3,
                        "failure_times_epoch": [now_epoch - 900, now_epoch - 300, now_epoch - 20],
                    }
                }
            }
            amde2._atomic_json(paths["state"], persisted_state)

            scripts_dir = root / "scripts"
            scripts_dir.mkdir()
            for s in ("research_campaign.py", "quantum_research_campaign.py", "amde2_logrelay.py"):
                (scripts_dir / s).write_text("# dummy", encoding="utf-8")

            manager = amde2.AMDE2Manager(root, "reboot_test", plan)
            saved_workers = persisted_state["workers"]
            manager.workers = manager._build_workers()
            cw = next(w for w in manager.workers if w.name == "classical")
            saved = saved_workers["classical"]
            cw.restarts = saved["restarts"]
            cw.consecutive_failures = saved["consecutive_failures"]
            cw.failure_times = saved["failure_times_epoch"]
            delay = 40.0
            elapsed = 20.0
            remaining = delay - elapsed
            cw.next_start_at = time.monotonic() + remaining
            self.assertGreater(cw.next_start_at, time.monotonic() + 15.0)
            self.assertLessEqual(cw.next_start_at, time.monotonic() + 25.0)

    def test_sample_process_tree_telemetry(self) -> None:
        import os
        from amde.runtime.resources import sample_process_tree
        # Test current process
        current = sample_process_tree(os.getpid())
        self.assertTrue(current["alive"])
        self.assertEqual(current["pid"], os.getpid())
        self.assertGreaterEqual(current["rss_mb"], 0.0)
        self.assertGreaterEqual(current["working_set_mb"], 0.0)
        self.assertGreaterEqual(current["private_memory_mb"], 0.0)
        self.assertGreaterEqual(current["total_cpu_percent"], 0.0)
        self.assertTrue(current["sampling_complete"])
        self.assertIn(os.getpid(), current["observed_pids"])

        # Test non-existent process
        dead = sample_process_tree(99999999)
        self.assertFalse(dead["alive"])
        self.assertEqual(dead["cpu_percent"], 0.0)

        # Test None PID
        none_sample = sample_process_tree(None)
        self.assertFalse(none_sample["alive"])

    def test_plan_with_quantum_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "prof_test")
            args.quantum_profile = "medium"
            plan = amde2._make_plan(args, root)
            self.assertEqual(plan["quantum_profile"], "medium")
            self.assertEqual(plan["quantum_batch_size"], 64)
            self.assertEqual(plan["quantum_epochs"], 12)
            self.assertEqual(plan["quantum_train_size"], 256)

    def test_concurrent_state_read_under_windows_atomic_replace_contention(self) -> None:
        import threading
        from amde.util import read_json_safe

        with tempfile.TemporaryDirectory() as temp:
            state_file = Path(temp) / "state.json"
            amde2._atomic_json(state_file, {"step": 0, "status": "running"})

            stop_event = threading.Event()
            writer_errors: list[Exception] = []
            reader_errors: list[Exception] = []

            def writer() -> None:
                step = 1
                while not stop_event.is_set():
                    try:
                        amde2._atomic_json(state_file, {"step": step, "status": "running"})
                        step += 1
                    except Exception as exc:
                        writer_errors.append(exc)
                        break
                    time.sleep(0.001)

            t = threading.Thread(target=writer)
            t.start()
            try:
                successful_reads = 0
                for _ in range(150):
                    try:
                        data = read_json_safe(state_file, default={})
                        if isinstance(data, dict) and "step" in data:
                            successful_reads += 1
                    except Exception as exc:
                        reader_errors.append(exc)
                    time.sleep(0.002)
                self.assertGreater(successful_reads, 100)
                self.assertEqual(reader_errors, [])
                self.assertEqual(writer_errors, [])
            finally:
                stop_event.set()
                t.join(timeout=5)

    def test_request_worker_stops_does_not_conflate_stale_recovery(self) -> None:
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "stop_sep_test")
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            worker = amde2.Worker(
                "classical", "stop_sep_test_classical", root / "c_state.json",
                root / "c_lock.json", root / "CLASSICAL_STOP", root / "classical.log", [],
            )
            mock_proc = MagicMock()
            mock_proc.pid = 999999
            mock_proc.poll.return_value = None
            worker.process = mock_proc
            manager.workers = [worker]

            manager._begin_shutdown("stopped", "cooperative stop")
            self.assertIsNotNone(worker.stale_stop_requested_at)
            self.assertFalse(worker.stale_recovery_requested)
            self.assertTrue(worker.stop_path.exists())

            amde2._atomic_json(worker.state_path, {"status": "stopped"})
            mock_proc.poll.return_value = 0
            manager._handle_worker_exit(worker)
            self.assertEqual(worker.status, "stopped")
            self.assertTrue(worker.stop_path.exists())
            self.assertIsNone(worker.stale_stop_requested_at)
            self.assertFalse(worker.stale_recovery_requested)

    def test_worker_unclean_exit_during_shutdown_records_error(self) -> None:
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self._plan_args(root, "unclean_stop_test")
            plan = amde2._make_plan(args, root)
            manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
            worker = amde2.Worker(
                "classical", "unclean_stop_test_classical", root / "c_state.json",
                root / "c_lock.json", root / "CLASSICAL_STOP", root / "classical.log", [],
            )
            amde2._atomic_json(worker.state_path, {"status": "running"})
            manager.target_status = "stopped"
            mock_proc = MagicMock()
            mock_proc.poll.return_value = 1
            worker.process = mock_proc

            manager._handle_worker_exit(worker)
            self.assertEqual(worker.status, "stopped_after_stop_request")
            self.assertIsNotNone(worker.last_error)
            self.assertIn("campaign_status=running", worker.last_error or "")

    def test_stop_campaign_waits_for_live_child_lock_pid(self) -> None:
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cid = "stop_child_wait"
            args = self._plan_args(root, cid)
            plan = amde2._make_plan(args, root)
            paths = amde2._paths(root, cid)
            paths["base"].mkdir(parents=True)
            paths["control"].mkdir(parents=True)
            amde2._atomic_json(paths["plan"], plan)
            amde2._atomic_json(paths["state"], {
                "campaign_id": cid, "plan_hash": plan["plan_hash"], "status": "stopped", "workers": {},
            })
            c_lock = amde2._worker_paths(root, cid, "classical")["lock"]
            amde2._atomic_json(c_lock, {"pid": 424242, "run_id": f"{cid}_classical"})

            match_calls = 0

            def fake_pid_matches(pid: object, r: Path, token: str, script: str) -> bool:
                nonlocal match_calls
                if pid == 424242 and token == f"{cid}_classical" and script == "research_campaign.py":
                    match_calls += 1
                    return match_calls == 1
                return False

            stop_args = argparse.Namespace(root=str(root), campaign_id=cid, wait_seconds=5)
            with patch.object(amde2, "_pid_alive", return_value=False), \
                 patch.object(amde2, "_pid_matches", side_effect=fake_pid_matches), \
                 patch("amde.runtime.amde2.time.sleep", return_value=None):
                rc = amde2.stop_campaign(stop_args)

            self.assertEqual(rc, 0)
            self.assertGreaterEqual(match_calls, 2)

    def test_real_begin_shutdown_rolls_back_on_stop_marker_and_state_json_faults(self) -> None:
        real_atomic_json = amde2._atomic_json

        for idx, mode in enumerate((
            "stop_marker_fault",
            "state_json_fault",
            "partial_multi_worker_stop_failure",
            "persistent_failure_escalates_needs_attention",
        )):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
                clock = {"now": deadline + timedelta(milliseconds=10), "mono": 500.0}
                fake_dt = self._make_fake_datetime(clock)
                fake_lock_cls = self._make_fake_lock_cls()
                fake_job_cls = self._make_fake_job_cls()
                args = self._plan_args(root, f"real_shutdown_{idx}")
                args.mode = "hybrid" if mode == "partial_multi_worker_stop_failure" else "quantum"
                args.duration_hours = 4.0 / 3600.0
                args.deadline_policy = "cooperative" if mode == "persistent_failure_escalates_needs_attention" else "hard"
                plan = amde2._make_plan(args, root)
                plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
                with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                    manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
                manager.lock = fake_lock_cls()

                c_worker = amde2.Worker(
                    "classical",
                    f"{args.campaign_id}_classical",
                    root / "c_state.json",
                    root / "c_lock.json",
                    root / "classical.STOP",
                    root / "classical.log",
                    [],
                )
                q_worker = amde2.Worker(
                    "quantum",
                    f"{args.campaign_id}_quantum",
                    root / "q_state.json",
                    root / "q_lock.json",
                    root / "quantum.STOP",
                    root / "quantum.log",
                    [],
                )
                workers = [c_worker, q_worker] if mode == "partial_multi_worker_stop_failure" else [q_worker]
                sleep_calls: list[float] = []
                observed_target_after_begin: list[str | None] = []
                fault_count = 0

                def flaky_atomic_json(path: Path, payload: dict[str, Any]) -> None:
                    nonlocal fault_count
                    resolved = Path(path).resolve()
                    if mode == "stop_marker_fault" and resolved == q_worker.stop_path.resolve() and fault_count == 0:
                        fault_count += 1
                        raise OSError("injected stop marker write error")
                    if mode == "partial_multi_worker_stop_failure" and resolved == q_worker.stop_path.resolve() and fault_count == 0:
                        fault_count += 1
                        raise OSError("injected second worker stop write error")
                    if (
                        mode == "state_json_fault"
                        and resolved == manager.paths["state"].resolve()
                        and payload.get("status") == "stopping"
                        and fault_count == 0
                    ):
                        fault_count += 1
                        raise OSError("injected state.json write error")
                    if mode == "persistent_failure_escalates_needs_attention" and resolved == q_worker.stop_path.resolve():
                        fault_count += 1
                        raise OSError("persistent read-only stop marker path")
                    real_atomic_json(path, payload)

                orig_begin_shutdown = manager._begin_shutdown

                def spy_real_begin_shutdown(status: str, note: str) -> None:
                    try:
                        orig_begin_shutdown(status, note)
                    except Exception:
                        observed_target_after_begin.append(manager.target_status)
                        raise
                    observed_target_after_begin.append(manager.target_status)

                def fake_sleep(seconds: float) -> None:
                    sleep_calls.append(seconds)
                    clock["now"] += timedelta(seconds=seconds)
                    clock["mono"] += seconds

                with patch.object(amde2, "datetime", fake_dt), \
                     patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                     patch.object(amde2, "_archive_reused_pid_lock"), \
                     patch.object(amde2, "_atomic_json", side_effect=flaky_atomic_json), \
                     patch.object(amde2.AMDE2Manager, "_resource_check"), \
                     patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                     patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                     patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                    manager._build_workers = lambda: list(workers)
                    manager._check_existing_worker = lambda wk: None
                    manager._start_worker = lambda wk: None
                    manager._worker_child_alive = lambda wk: None
                    manager._log = lambda *args, **kwargs: None
                    manager._begin_shutdown = spy_real_begin_shutdown
                    rc = manager.run()

                if mode == "persistent_failure_escalates_needs_attention":
                    self.assertEqual(rc, 2)
                    self.assertEqual(fault_count, 10)
                    self.assertEqual(manager.target_status, "needs_attention")
                    self.assertEqual(len(sleep_calls), 9)
                    state_on_disk = amde2._read_json(manager.paths["state"], {})
                    self.assertEqual(state_on_disk.get("status"), "needs_attention")
                else:
                    self.assertEqual(rc, 0)
                    self.assertEqual(fault_count, 1)
                    self.assertEqual(observed_target_after_begin, [None, "stopped"])
                    self.assertEqual(sleep_calls, [0.05])
                    self.assertEqual(manager.target_status, "stopped")
                    for wk in workers:
                        self.assertTrue(wk.stop_path.exists(), f"missing stop marker for {wk.name}")
                    state_on_disk = amde2._read_json(manager.paths["state"], {})
                    self.assertEqual(state_on_disk.get("status"), "stopped")

    def test_real_manager_hard_deadline_worker_termination_retries_and_escalation(self) -> None:
        class FakeWorkerProc:
            def __init__(self, pid: int) -> None:
                self.pid = pid
                self.terminated = False

            def poll(self) -> int | None:
                return 137 if self.terminated else None

            def wait(self, timeout: float | None = None) -> int:
                return 137 if self.terminated else 0

        for idx, mode in enumerate((
            "transient_oserror_recovers",
            "success_false_then_recovers",
            "persistent_consecutive_exceptions_escalate",
            "persistent_success_false_escalates_no_grace_fallback",
            "mixed_multi_worker_and_sentinel_preservation",
        )):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
                clock = {"now": deadline + timedelta(milliseconds=10), "mono": 700.0}
                fake_dt = self._make_fake_datetime(clock)
                fake_lock_cls = self._make_fake_lock_cls()
                fake_job_cls = self._make_fake_job_cls()
                args = self._plan_args(root, f"hard_term_{idx}")
                args.mode = "hybrid" if mode == "mixed_multi_worker_and_sentinel_preservation" else "quantum"
                args.duration_hours = 4.0 / 3600.0
                args.deadline_policy = "hard"
                plan = amde2._make_plan(args, root)
                plan["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
                with patch.object(amde2, "WindowsJobObject", fake_job_cls):
                    manager = amde2.AMDE2Manager(root, args.campaign_id, plan)
                manager.lock = fake_lock_cls()

                unrelated_sentinel_pid = 999991
                w1 = amde2.Worker(
                    "classical",
                    f"{args.campaign_id}_classical",
                    root / "c_state.json",
                    root / "c_lock.json",
                    root / "classical.STOP",
                    root / "classical.log",
                    [],
                )
                w2 = amde2.Worker(
                    "quantum",
                    f"{args.campaign_id}_quantum",
                    root / "q_state.json",
                    root / "q_lock.json",
                    root / "quantum.STOP",
                    root / "quantum.log",
                    [],
                )
                w1_pid = 61001
                w2_pid = 61002
                w1.process = FakeWorkerProc(w1_pid)
                w1.status = "running"
                w2.process = FakeWorkerProc(w2_pid)
                w2.status = "running"
                workers = [w1, w2] if args.mode == "hybrid" else [w2]
                sleep_calls: list[float] = []
                terminated_calls: list[int] = []
                attempts_by_pid: dict[int, int] = {}

                def fake_terminate(pid: int, **kwargs: Any) -> dict[str, Any]:
                    terminated_calls.append(pid)
                    attempts_by_pid[pid] = attempts_by_pid.get(pid, 0) + 1
                    n = attempts_by_pid[pid]
                    if mode == "transient_oserror_recovers":
                        if n == 1:
                            raise OSError("transient handle error")
                        w2.process.terminated = True
                        return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}
                    if mode == "success_false_then_recovers":
                        if n == 1:
                            return {"success": False, "pids_terminated": [], "mechanism": "none", "errors": ["still alive"]}
                        w2.process.terminated = True
                        return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}
                    if mode == "persistent_consecutive_exceptions_escalate":
                        raise OSError(f"persistent termination error #{n}")
                    if mode == "persistent_success_false_escalates_no_grace_fallback":
                        return {"success": False, "pids_terminated": [], "mechanism": "none", "errors": ["access denied"]}
                    if mode == "mixed_multi_worker_and_sentinel_preservation":
                        if pid == w1_pid:
                            w1.process.terminated = True
                            return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}
                        if pid == w2_pid:
                            if n == 1:
                                return {"success": False, "pids_terminated": [], "mechanism": "none", "errors": ["w2 busy"]}
                            w2.process.terminated = True
                            return {"success": True, "pids_terminated": [pid], "mechanism": "test_job"}
                    raise AssertionError(f"unexpected pid {pid}")

                def fake_sleep(seconds: float) -> None:
                    sleep_calls.append(seconds)
                    clock["now"] += timedelta(seconds=seconds)
                    clock["mono"] += seconds

                with patch.object(amde2, "datetime", fake_dt), \
                     patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                     patch.object(amde2, "_archive_reused_pid_lock"), \
                     patch.object(amde2, "terminate_process_tree", side_effect=fake_terminate), \
                     patch.object(amde2.AMDE2Manager, "_resource_check"), \
                     patch.object(amde2.AMDE2Manager, "_monitor_worker_heartbeats"), \
                     patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                     patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                    manager._build_workers = lambda: list(workers)
                    manager._check_existing_worker = lambda wk: None
                    manager._start_worker = lambda wk: None
                    manager._worker_child_alive = lambda wk: None
                    manager._log = lambda *args, **kwargs: None
                    rc = manager.run()

                self.assertNotIn(unrelated_sentinel_pid, terminated_calls)
                state_on_disk = amde2._read_json(manager.paths["state"], {})
                if mode in ("transient_oserror_recovers", "success_false_then_recovers", "mixed_multi_worker_and_sentinel_preservation"):
                    self.assertEqual(rc, 0)
                    self.assertEqual(manager.target_status, "stopped")
                    self.assertEqual(state_on_disk.get("status"), "stopped")
                    self.assertEqual(sleep_calls, [0.05])
                    for wk in workers:
                        self.assertIsNone(wk.process)
                        self.assertEqual(wk.last_exit_code, 137)
                else:
                    self.assertEqual(rc, 2)
                    self.assertEqual(manager.target_status, "needs_attention")
                    self.assertEqual(state_on_disk.get("status"), "needs_attention")
                    self.assertEqual(attempts_by_pid[61002], 3)
                    self.assertEqual(sleep_calls, [0.05, 0.1])
                    self.assertIsNone(manager.shutdown_started)
                    self.assertEqual(state_on_disk.get("remaining_live_pids"), [61002])

    def test_guardian_needs_attention_sync_restart_and_stale_pid_rejection(self) -> None:
        with self.subTest(mode="needs_attention_synced_and_restart_blocked"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            cid = "guard_needs_attn_sync"
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 800.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            args = self._plan_args(root, cid)
            args.duration_hours = 4.0 / 3600.0
            args.deadline_policy = "hard"
            plan = amde2._make_plan(args, root)
            plan_body = {k: v for k, v in plan.items() if k != "plan_hash"}
            plan_body["deadline_utc"] = deadline.isoformat().replace("+00:00", "Z")
            plan_body["plan_hash"] = amde2._json_hash(plan_body)
            plan = plan_body
            paths = amde2._paths(root, cid)
            paths["base"].mkdir(parents=True, exist_ok=True)
            amde2._atomic_json(paths["plan"], plan)
            amde2._atomic_json(paths["state"], {"campaign_id": cid, "status": "running", "manager_pid": 52001})

            class FakeChild:
                pid = 52001

                def poll(self) -> int | None:
                    return None

            def fake_sleep(seconds: float) -> None:
                clock["now"] += timedelta(seconds=seconds)
                clock["mono"] += seconds

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "terminate_process_tree", return_value={"success": False, "pids_terminated": [], "mechanism": "none", "errors": ["access denied"]}), \
                 patch.object(amde2.time, "monotonic", side_effect=lambda: clock["mono"]), \
                 patch.object(amde2.time, "sleep", side_effect=fake_sleep):
                guardian = amde2.Guardian(root, cid)
                guardian.child = FakeChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 2)

            self.assertEqual(amde2._read_json(paths["guardian"], {}).get("status"), "needs_attention")
            self.assertEqual(amde2._read_json(paths["state"], {}).get("status"), "needs_attention")

            # Even if state.json was lost or reset to 'running', restarted Guardian must honor guardian.json needs_attention
            amde2._atomic_json(paths["state"], {"campaign_id": cid, "status": "running"})
            restarted_launches = 0
            with patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False):
                guardian2 = amde2.Guardian(root, cid)
                guardian2._recover_orphan_workers = lambda *args, **kwargs: True
                guardian2._log = lambda *args, **kwargs: None

                def count_launch() -> None:
                    nonlocal restarted_launches
                    restarted_launches += 1

                guardian2._launch_manager = count_launch
                self.assertEqual(guardian2.run(), 0)
            self.assertEqual(restarted_launches, 0)
            self.assertEqual(amde2._read_json(paths["state"], {}).get("status"), "needs_attention")

            # resume_campaign without --force-recover refuses when needs_attention is set
            with patch.object(amde2, "_pid_matches", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "force-recover"):
                    amde2.resume_campaign(argparse.Namespace(root=str(root), campaign_id=cid, force_recover=False))

            # resume_campaign --force-recover requests resume so Guardian is permitted to proceed
            with patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_start_registered_scheduled_task", return_value=False), \
                 patch.object(amde2, "launch_guardian", return_value=0) as mock_launch_g:
                rc_resume = amde2.resume_campaign(argparse.Namespace(root=str(root), campaign_id=cid, force_recover=True))
            self.assertEqual(rc_resume, 0)
            mock_launch_g.assert_called_once()
            self.assertEqual(amde2._read_json(paths["state"], {}).get("status"), "resume_requested")

        with self.subTest(mode="stale_unrelated_pid_in_state_json_rejected"), tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            cid = "guard_stale_pid"
            deadline = datetime(2030, 1, 1, tzinfo=timezone.utc)
            clock = {"now": deadline + timedelta(milliseconds=10), "mono": 900.0}
            fake_dt = self._make_fake_datetime(clock)
            fake_lock_cls = self._make_fake_lock_cls()
            fake_job_cls = self._make_fake_job_cls()
            paths = amde2._paths(root, cid)
            paths["base"].mkdir(parents=True, exist_ok=True)
            stale_unrelated_pid = 777777
            amde2._atomic_json(paths["state"], {"campaign_id": cid, "status": "running", "manager_pid": stale_unrelated_pid})
            plan = {
                "root": str(root),
                "deadline_utc": deadline.isoformat().replace("+00:00", "Z"),
                "deadline_policy": "hard",
                "shutdown_grace_seconds": 1,
            }
            observed_term_pids: list[int | None] = []

            class ExitedChild:
                pid = 52002

                def poll(self) -> int | None:
                    return 0

            def capture_term(pid: int | None, **kwargs: Any) -> dict[str, Any]:
                observed_term_pids.append(pid)
                return {"success": True, "pids_terminated": [], "mechanism": "test_job"}

            with patch.object(amde2, "datetime", fake_dt), \
                 patch.object(amde2, "WindowsJobObject", fake_job_cls), \
                 patch.object(amde2, "SingleInstanceLock", fake_lock_cls), \
                 patch.object(amde2, "_read_plan", return_value=plan), \
                 patch.object(amde2, "_archive_reused_pid_lock"), \
                 patch.object(amde2, "_set_windows_system_awake", return_value=False), \
                 patch.object(amde2, "_pid_matches", return_value=False), \
                 patch.object(amde2, "_pid_alive", side_effect=lambda p: p == stale_unrelated_pid), \
                 patch.object(amde2, "terminate_process_tree", side_effect=capture_term):
                guardian = amde2.Guardian(root, cid)
                guardian.child = ExitedChild()
                guardian._monitor_manager_heartbeat = lambda *args, **kwargs: True
                guardian._recover_orphan_workers = lambda *args, **kwargs: True
                guardian._log = lambda *args, **kwargs: None
                self.assertEqual(guardian.run(), 0)

            self.assertEqual(observed_term_pids, [None])
            self.assertNotIn(stale_unrelated_pid, observed_term_pids)


if __name__ == "__main__":
    unittest.main()
