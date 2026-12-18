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
        expected_tier_budgets = {"small": 60, "medium": 180, "large": 300}
        seen_tiers = set()
        for t in tasks:
            self.assertEqual(t["budget_s"], expected_tier_budgets[t["tier"]])
            seen_tiers.add(t["tier"])
        self.assertEqual(seen_tiers, {"small", "medium", "large"})

    def test_start_loop_uses_admin_token_for_reap_and_executes_one_iteration(self) -> None:
        calls: list[tuple[str, str]] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/api/v2/health"):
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
                elif self.path.startswith("/api/v2/campaigns/schedule-provenance"):
                    body = json.dumps(
                        {
                            "campaign_id": "AMDE-GC2-ULTIMATE-001",
                            "officiality": "OFFICIAL_SANDBOXED",
                            "status": "OPEN",
                            "task_count": 1350,
                            "order_indices_contiguous": True,
                            "scheduler_version": "LEGACY_FIXED_ORDER",
                            "schedule_provenance": "LEGACY_FIXED_ORDER",
                            "stored_schedule_sha256": None,
                            "stored_task_manifest_sha256": None,
                            "stored_frozen_config_sha256": None,
                            "recomputed_task_manifest_sha256": "a" * 64,
                        }
                    ).encode()
                else:
                    body = json.dumps(
                        {
                            "campaign_id": "AMDE-GC2-ULTIMATE-001",
                            "officiality": "OFFICIAL_SANDBOXED",
                            "queued_jobs": 1,
                            "running_jobs": 0,
                        }
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                ln = int(self.headers.get("Content-Length", "0") or "0")
                if ln > 0:
                    self.rfile.read(ln)
                auth = self.headers.get("Authorization", "")
                calls.append((self.path, auth))
                if self.path == "/api/v2/control/tasks/reap":
                    if auth != "Bearer admin-secret-value-at-least-24-chars":
                        self.send_response(401)
                        self.end_headers()
                        self.wfile.write(b'{"error":"Admin token required"}')
                        return
                    body = json.dumps({"reaped_count": 0, "reaped": []}).encode()
                elif self.path == "/api/v2/control/local/worker-token":
                    body = json.dumps({"worker_token": "wt-local-test-token"}).encode()
                elif self.path == "/api/v2/control/local/referee-session":
                    body = json.dumps({"referee_token": "rt-local-test-token"}).encode()
                elif self.path == "/api/v2/control/tasks/lease":
                    body = json.dumps(
                        {
                            "task": {
                                "task_id": "t_1",
                                "attempt_number": 1,
                                "lease_id": "lease_0123456789abcdef",
                                "campaign_id": "AMDE-GC2-ULTIMATE-001",
                            }
                        }
                    ).encode()
                elif self.path == "/api/v2/control/tasks/artifact":
                    body = json.dumps({"state": "EVALUATING", "artifact_sha256": "a" * 64}).encode()
                elif self.path == "/api/v2/control/referee/claim":
                    body = json.dumps({"task": None}).encode()
                else:
                    body = json.dumps({"ok": True}).encode()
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
                tp = Path(tmp)
                staging = tp / "staged"
                staging.mkdir()
                for i in range(62):
                    (staging / f"oml_ds_{i}").mkdir()
                journal = gls.SupervisorJournal(tp / "supervisor_state.sqlite")
                journal.set_meta("canary_status", "PASSED (REAL_GVISOR_CONTAINER)")
                fake_runner = SimpleNamespace(
                    execute_worker_task=lambda *a, **kw: {
                        "artifact": {
                            "task_id": "t_1",
                            "entrant_id": "amde_v7_1_automl",
                            "dataset_id": "oml_diabetes",
                            "seed": 101,
                            "y_test_pred": [0, 1],
                            "y_test_absent_verified": True,
                        }
                    }
                )
                with patch.dict(
                    "os.environ",
                    {
                        "GC2_ADMIN_TOKEN": "admin-secret-value-at-least-24-chars",
                        "GC2_SELF_HOSTED_REFEREE_SECRET": "referee-secret-diff-least-24-chars",
                    },
                ), patch.object(gls.shutil, "disk_usage", return_value=SimpleNamespace(total=200 * 1024**3, used=50 * 1024**3, free=150 * 1024**3)), patch.object(
                    gls, "probe_live_gvisor_runtime", return_value=(True, "ok")
                ), patch.object(gls, "run_qualification", return_value={"accepted": True}), patch.object(
                    gls, "GC2CampaignRunner", return_value=fake_runner
                ), patch.object(
                    gls.FederatedWorkerClient,
                    "submit_prediction_artifact",
                    return_value={"state": "EVALUATING", "artifact_sha256": "a" * 64},
                ), patch.object(
                    gls.RemoteRefereeClient,
                    "run_until_empty",
                    return_value=[{"accepted": True, "state": "COMPLETED"}],
                ):
                    rc = gls.main(
                        [
                            "start",
                            "--repo-root",
                            str(REPO_ROOT),
                            "--staging-dir",
                            str(staging),
                            "--runtime-dir",
                            str(tp),
                            "--control-plane-url",
                            url,
                            "--max-iterations",
                            "1",
                        ]
                    )
                self.assertEqual(rc, 0)
                reap_calls = [auth for path, auth in calls if path == "/api/v2/control/tasks/reap"]
                self.assertEqual(reap_calls, ["Bearer admin-secret-value-at-least-24-chars"])
        finally:
            srv.shutdown()
            srv.server_close()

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
        mock_runs = {"value": []}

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
                    body = json.dumps({"total": len(mock_runs["value"]), "returned": len(mock_runs["value"]), "runs": mock_runs["value"]}).encode()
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

                published_calls = []

                def _fake_http(method, url_arg, *, headers=None, body=None, timeout_s=20.0):
                    published_calls.append((method, url_arg, headers, body))
                    return 200, {"published": True}

                with unittest.mock.patch.object(gls, "_local_http_json", side_effect=_fake_http):
                    empty_doc = gls.publish_provisional_leaderboard(
                        repo_root=REPO_ROOT,
                        runtime_dir=out_dir,
                        control_plane_url=url,
                        admin_token="adm",
                        referee_secret="ref",
                        campaign_id="AMDE-GC2-ULTIMATE-001",
                    )
                    self.assertIsNone(empty_doc)
                    self.assertEqual(len(published_calls), 0)
                    mock_runs["value"] = [
                        {
                            "run_id": "AMDE-GC2-ULTIMATE-001_stage_a_screening_autogluon_tabular_oml_kr_vs_kp_s101_a1",
                            "campaign_id": "AMDE-GC2-ULTIMATE-001",
                            "officiality": "OFFICIAL_SANDBOXED",
                            "stage": "stage_a_screening",
                            "entrant_id": "autogluon_tabular",
                            "dataset_id": "oml_kr_vs_kp",
                            "task_type": "binary",
                            "primary_metric_name": "roc_auc",
                            "split_kind": "iid",
                            "seed": 101,
                            "state": "COMPLETED",
                            "score": 0.9999,
                            "skill_score": 0.9998,
                            "train_time_s": 90.0,
                            "budget_s": 180,
                            "referee_evaluated": True,
                        }
                    ]
                    prov_doc = gls.publish_provisional_leaderboard(
                        repo_root=REPO_ROOT,
                        runtime_dir=out_dir,
                        control_plane_url=url,
                        admin_token="adm",
                        referee_secret="ref",
                        campaign_id="AMDE-GC2-ULTIMATE-001",
                    )
                self.assertIsNotNone(prov_doc)
                self.assertTrue(prov_doc["provisional"])
                self.assertEqual(prov_doc["refereed_run_count"], 1)
                post_calls = [c for c in published_calls if c[0] == "POST"]
                self.assertEqual(len(post_calls), 1)
                self.assertTrue(post_calls[0][1].endswith("/api/v2/control/local/leaderboards/publish"))
                self.assertEqual(prov_doc["ranking_implementation_version"], "2.1.0-common-cohort")

                # Verify previous snapshot version transition archives into leaderboard_history/
                with unittest.mock.patch.object(
                    gls,
                    "_local_http_json",
                    side_effect=[
                        (200, {"ranking_implementation_version": "2.0.0-legacy", "refereed_run_count": 5, "leaderboards": {"predictive_quality": []}}),
                        (200, {"published": True}),
                    ],
                ):
                    gls.publish_provisional_leaderboard(
                        repo_root=REPO_ROOT,
                        runtime_dir=out_dir,
                        control_plane_url=url,
                        admin_token="adm",
                        referee_secret="ref",
                        campaign_id="AMDE-GC2-ULTIMATE-001",
                    )
                hist_files = list((out_dir / "leaderboard_history").glob("StageB_2.0.0-legacy_*.json"))
                self.assertEqual(len(hist_files), 1)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
