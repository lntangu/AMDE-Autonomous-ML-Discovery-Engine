"""Unit tests for Remediation D: Process Supervision and Timeout Handling in AMDE."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

from amde.runtime.supervisor import ProcessStatus, ProcessSupervisor


class TestProcessSupervisor(unittest.TestCase):
    """Verifies that ProcessSupervisor enforces hard deadlines, captures unbuffered logs, and cleans up trees."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.temp_dir.name)
        self.supervisor = ProcessSupervisor(log_dir=self.log_dir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_normal_completion(self):
        cmd = [sys.executable, "-c", "print('AMDE_SUPERVISOR_TEST_OK')"]
        res = self.supervisor.run(cmd, timeout_seconds=5.0)

        self.assertEqual(res.status, ProcessStatus.COMPLETED)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("AMDE_SUPERVISOR_TEST_OK", res.stdout)
        self.assertTrue(res.is_success)

        # Verify disk log file
        self.assertIsNotNone(res.log_file_path)
        log_content = Path(res.log_file_path).read_text(encoding="utf-8")
        self.assertIn("AMDE_SUPERVISOR_TEST_OK", log_content)

        # Verify structured event log
        self.assertIsNotNone(res.events_file_path)
        events_text = Path(res.events_file_path).read_text(encoding="utf-8")
        self.assertIn("PROCESS_START", events_text)
        self.assertIn("PROCESS_EXIT", events_text)

    def test_hard_timeout_enforcement(self):
        # Subprocess sleeps for 10 seconds, but timeout is 0.5 seconds
        cmd = [sys.executable, "-c", "import sys, time; print('STARTED_BEFORE_TIMEOUT'); sys.stdout.flush(); time.sleep(10)"]
        res = self.supervisor.run(cmd, timeout_seconds=0.5)

        self.assertEqual(res.status, ProcessStatus.TIMEOUT)
        self.assertFalse(res.is_success)
        self.assertLess(res.duration_seconds, 2.0)
        self.assertIn("STARTED_BEFORE_TIMEOUT", res.stdout)

        # Disk logs must still preserve output emitted before timeout
        log_content = Path(res.log_file_path).read_text(encoding="utf-8")
        self.assertIn("STARTED_BEFORE_TIMEOUT", log_content)

    def test_child_process_tree_termination(self):
        # Parent spawns a child that sleeps
        code = (
            "import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
            "print(f'CHILD_PID:{p.pid}')\n"
            "time.sleep(10)\n"
        )
        cmd = [sys.executable, "-c", code]
        res = self.supervisor.run(cmd, timeout_seconds=0.8)

        self.assertEqual(res.status, ProcessStatus.TIMEOUT)
        self.assertIn("CHILD_PID:", res.stdout)

    def test_failed_process_classification(self):
        cmd = [sys.executable, "-c", "import sys; print('FAILING_ON_PURPOSE'); sys.exit(42)"]
        res = self.supervisor.run(cmd, timeout_seconds=5.0)

        self.assertEqual(res.status, ProcessStatus.FAILED)
        self.assertEqual(res.exit_code, 42)
        self.assertIn("FAILING_ON_PURPOSE", res.stdout)

    def test_durable_logging_fsync_invocation(self):
        """Finding 07: Verifies durable logging calls os.fsync to flush kernel buffers to disk."""
        from unittest.mock import patch

        with patch("os.fsync", wraps=os.fsync) as mock_fsync:
            cmd = [sys.executable, "-c", "print('AMDE_FSYNC_DURABILITY_CHECK')"]
            res = self.supervisor.run(cmd, timeout_seconds=5.0)

            self.assertEqual(res.status, ProcessStatus.COMPLETED)
            self.assertTrue(mock_fsync.called, "os.fsync was not invoked during supervised execution")
            self.assertGreaterEqual(mock_fsync.call_count, 1)


if __name__ == "__main__":
    unittest.main()
