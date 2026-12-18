from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import gc2_final_report as gfr
import gc2_local_supervisor as gls


class GC2LocalSupervisorTests(unittest.TestCase):
    def test_build_frozen_tasks_produces_exact_1350_schedule_across_all_4_stages(self) -> None:
        tasks, digests = gls.build_frozen_tasks(REPO_ROOT, "AMDE-GC2-ULTIMATE-001", require_qualified_digests=False)
        self.assertEqual(len(tasks), 1350)
        by_stage: dict[str, int] = {}
        seen_ids: set[str] = set()
        seen_keys: set[tuple[str, str, str, int]] = set()
        for t in tasks:
            self.assertLessEqual(len(t["task_id"]), 128)
            self.assertNotIn(t["task_id"], seen_ids)
            seen_ids.add(t["task_id"])
            key = (t["stage"], t["entrant_id"], t["dataset_id"], int(t["seed"]))
            self.assertNotIn(key, seen_keys)
            seen_keys.add(key)
            by_stage[t["stage"]] = by_stage.get(t["stage"], 0) + 1
        self.assertEqual(by_stage["stage_a_screening"], 640)
        self.assertEqual(by_stage["stage_b_confirmatory"], 600)
        self.assertEqual(by_stage["stage_c_robustness"], 80)
        self.assertEqual(by_stage["stage_d_independent_replay"], 30)
        self.assertEqual(len(digests), 10)
        self.assertNotIn("tabicl_v2", digests)

    def test_preflight_fails_closed_when_secrets_identical_or_gvisor_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            journal = gls.SupervisorJournal(tp / "supervisor_state.sqlite")
            staging = tp / "staged"
            staging.mkdir()
            for i in range(62):
                (staging / f"oml_ds_{i}").mkdir()

            ok, reason = gls.run_preflight(
                repo_root=REPO_ROOT,
                staging_dir=staging,
                runtime_dir=tp,
                control_plane_url="http://127.0.0.1:8787",
                admin_token="same-secret-value-at-least-24-chars",
                referee_secret="same-secret-value-at-least-24-chars",
                journal=journal,
            )
            self.assertFalse(ok)
            self.assertIn("distinct", reason.lower())

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args) -> None:  # noqa: A002
                    return

                def do_GET(self) -> None:  # noqa: N802
                    body = json.dumps(
                        {
                            "status": "ok",
                            "deployment_profile": "SELF_HOSTED_LOCAL",
                            "read_only": False,
                            "local_d1": True,
                            "local_r2": True,
                            "event_chain": {"valid": True, "checked_events": 1},
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                cp_url = f"http://127.0.0.1:{srv.server_address[1]}"
                with patch.object(gls.shutil, "disk_usage", return_value=SimpleNamespace(total=200 * 1024**3, used=50 * 1024**3, free=150 * 1024**3)):
                    with patch.object(gls, "probe_live_gvisor_runtime", return_value=(False, "docker.sock permission denied")):
                        ok2, reason2 = gls.run_preflight(
                            repo_root=REPO_ROOT,
                            staging_dir=staging,
                            runtime_dir=tp,
                            control_plane_url=cp_url,
                            admin_token="admin-secret-value-at-least-24-chars",
                            referee_secret="referee-secret-diff-least-24-chars",
                            journal=journal,
                        )
                self.assertFalse(ok2)
                self.assertIn("runsc", reason2.lower())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_supervisor_refuses_non_localhost_url_and_persists_checkpoints_and_pause(self) -> None:
        with self.assertRaises(ValueError):
            gls._local_http_json("GET", "https://amde-gc2-control-plane.lnta17092012.workers.dev/api/v2/health")

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            journal = gls.SupervisorJournal(tp / "supervisor_state.sqlite")
            journal.upsert_checkpoint(
                task_id="t_1",
                campaign_id="AMDE-GC2-ULTIMATE-001",
                attempt_number=1,
                worker_state="EVALUATING",
                referee_state="COMPLETED",
                artifact_sha256="a" * 64,
                prediction_artifact_sha256="b" * 64,
            )
            rc = gls.main(["pause", "--runtime-dir", str(tp), "--control-plane-url", "http://127.0.0.1:1"])
            self.assertEqual(rc, 0)
            self.assertTrue((tp / "PAUSE.flag").exists())
            self.assertTrue((tp / "GC2_LOCAL_STATUS.json").exists())
            self.assertTrue((tp / "GC2_LOCAL_STATUS.md").exists())
            self.assertFalse((REPO_ROOT / "GC2_LOCAL_STATUS.md").exists())
            journal2 = gls.SupervisorJournal(tp / "supervisor_state.sqlite")
            self.assertEqual(journal2.get_state(), "PAUSED")

    def test_final_report_refuses_incomplete_and_emits_verified_checksum_bundle(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/api/v2/health"):
                    body = json.dumps(
                        {
                            "status": "ok",
                            "deployment_profile": "SELF_HOSTED_LOCAL",
                            "event_chain": {"valid": True, "checked_events": 2, "head_hash": "c" * 64},
                        }
                    ).encode()
                else:
                    body = json.dumps({"total": 0, "returned": 0, "runs": []}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "final_out"
                with self.assertRaises(RuntimeError):
                    gfr.generate_final_bundle(
                        repo_root=REPO_ROOT,
                        control_plane_url=url,
                        campaign_id="AMDE-GC2-ULTIMATE-001",
                        out_dir=out_dir,
                        allow_incomplete_snapshot=False,
                    )
                doc = gfr.generate_final_bundle(
                    repo_root=REPO_ROOT,
                    control_plane_url=url,
                    campaign_id="AMDE-GC2-ULTIMATE-001",
                    out_dir=out_dir,
                    allow_incomplete_snapshot=True,
                )
                self.assertEqual(doc["verdict"], "INCOMPLETE")
                sums_lines = (out_dir / "GC2_FINAL_CHECKSUMS.txt").read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(sums_lines), 5)
                for line in sums_lines:
                    expected_hex, fname = line.split("  ", 1)
                    self.assertEqual(hashlib.sha256((out_dir / fname).read_bytes()).hexdigest(), expected_hex)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
