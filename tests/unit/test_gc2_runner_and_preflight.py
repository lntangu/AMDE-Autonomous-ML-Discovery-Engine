"""Unit tests for GC2 preflight fail-closed gating, campaign runner telemetry, and demo isolation (Step 6)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.datasets import make_classification

from amde.arena.gc2.protocol import CampaignStage, DataOfficiality, FailureClass
from amde.arena.gc2.runner import GC2CampaignRunner, evaluate_campaign_preflight, run_local_smoke_campaign
from amde.arena.gc2.store import ObservatoryStore

ROOT = Path(__file__).resolve().parents[2]


class GC2RunnerAndPreflightTests(unittest.TestCase):
    """Fail-closed official preflight gating, runner provenance, and non-official smoke isolation tests."""

    def test_preflight_fails_closed_when_containers_or_audit_not_ready(self) -> None:
        pf = evaluate_campaign_preflight(ROOT, mode="OFFICIAL_SANDBOXED")
        self.assertIn("gates", pf)
        for gate_name in (
            "adapters_qualified",
            "containers_verified",
            "datasets_staged_hashed",
            "stage_ab_disjointness",
            "budget_valid",
            "protocol_frozen",
            "holdout_disclosed",
            "evidence_store_verified",
            "worker_isolation_verified",
            "independent_readiness_audit",
        ):
            self.assertIn(gate_name, pf["gates"])
        # Because Docker Linux Engine is unavailable on this host, official readiness must fail closed
        img_doc = json.loads((ROOT / "docker" / "gc2" / "image_manifest.json").read_text(encoding="utf-8"))
        if not img_doc.get("docker_daemon_available"):
            self.assertFalse(pf["ready_for_official_campaign"])
            self.assertEqual(pf["gates"]["containers_verified"]["status"], "BLOCKED")
            self.assertIn("containers_verified", pf["blockers"])

    def test_official_runner_refuses_execution_when_preflight_blocked(self) -> None:
        img_doc = json.loads((ROOT / "docker" / "gc2" / "image_manifest.json").read_text(encoding="utf-8"))
        if img_doc.get("docker_daemon_available"):
            self.skipTest("Docker daemon is active in this environment")
        X, y = make_classification(n_samples=60, n_features=6, random_state=5)
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "obs.db")
            runner = GC2CampaignRunner(
                repo_root=ROOT,
                store=store,
                campaign_id="blocked_official_attempt",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
            )
            with self.assertRaisesRegex(RuntimeError, "blocked by preflight gates"):
                runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="amde_v7_1_automl",
                    dataset_id="oml_kr_vs_kp",
                    task_type="binary",
                    seed=101,
                    X_train=X[:36],
                    y_train=y[:36],
                    X_val=X[36:48],
                    y_val=y[36:48],
                    X_test=X[48:],
                    y_test=y[48:],
                    primary_metric="roc_auc",
                    time_budget_s=3.0,
                )

    def test_local_smoke_emits_real_telemetry_hash_chain_and_stays_isolated_from_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "smoke.db"
            out = run_local_smoke_campaign(repo_root=ROOT, db_path=db, entrants=("amde_v7_1_automl",), budget_s=3.0)
            self.assertEqual(out["officiality"], DataOfficiality.DEMO_NON_OFFICIAL.value)
            self.assertTrue(out["event_chain_valid"])
            self.assertEqual(len(out["results"]), 1)
            res = out["results"][0]
            self.assertEqual(res["state"], "COMPLETED")
            self.assertIn("bundle_sha256", res)

            store = ObservatoryStore(db)
            self.assertEqual(store.list_runs(include_demo=False)["total"], 0)
            self.assertEqual(store.list_runs(include_demo=True)["total"], 1)
            ver = store.verify_evidence_bundle(res["bundle_id"], include_demo=True)
            self.assertIsNotNone(ver)
            self.assertTrue(ver["passed"], msg=f"Bundle verification failed: {ver}")
            events = store.list_events(include_demo=True)
            self.assertGreaterEqual(len(events), 4)
            for ev in events:
                self.assertFalse(ev["progress_measurable"])
                self.assertIsNone(ev["progress_pct"])
                self.assertGreater(ev["telemetry"]["ram_mb"], 0.0)

    def test_runner_maps_adapter_and_probability_failures_cleanly_without_stranding(self) -> None:
        X, y = make_classification(n_samples=60, n_features=6, random_state=7)
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "obs.db")
            runner = GC2CampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=Path(tmp) / "evidence",
                campaign_id="fail_mapping_smoke",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
            )
            runner.register_campaign()

            # 1. Unsupported task -> UNSUPPORTED_TASK, terminal FAILED, RUN_FAILED event
            r_unsup = runner.execute_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id="amde_v7_1_automl",
                dataset_id="oml_kr_vs_kp",
                task_type="ranking_invalid",
                seed=101,
                X_train=X[:36],
                y_train=y[:36],
                X_val=X[36:48],
                y_val=y[36:48],
                X_test=X[48:],
                y_test=y[48:],
                primary_metric="roc_auc",
                time_budget_s=2.0,
            )
            self.assertEqual(r_unsup["state"], "FAILED")
            self.assertEqual(r_unsup["failure_class"], FailureClass.UNSUPPORTED_TASK.value)

            # 2. Adapter returning ok without probabilities on roc_auc -> MISSING_PROBABILITIES, terminal FAILED
            fake_adapter = mock.MagicMock()
            fake_adapter.run_task.return_value = mock.MagicMock(
                status="ok",
                y_test_pred=np.zeros(len(y[48:]), dtype=int),
                y_test_proba=None,
                train_time_s=0.1,
                peak_rss_mb=12.0,
                metadata={},
                error=None,
            )
            with mock.patch("amde.arena.gc2.runner.build_gc2_adapter", return_value=fake_adapter):
                r_noprob = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="amde_v7_1_automl",
                    dataset_id="oml_credit_g",
                    task_type="binary",
                    seed=101,
                    X_train=X[:36],
                    y_train=y[:36],
                    X_val=X[36:48],
                    y_val=y[36:48],
                    X_test=X[48:],
                    y_test=y[48:],
                    primary_metric="roc_auc",
                    time_budget_s=2.0,
                )
            self.assertEqual(r_noprob["state"], "FAILED")
            self.assertEqual(r_noprob["failure_class"], FailureClass.MISSING_PROBABILITIES.value)

            # 3. Unhandled adapter exception -> MODEL_FAILURE, never stranded in RUNNING
            boom_adapter = mock.MagicMock()
            boom_adapter.run_task.side_effect = RuntimeError("synthetic boom")
            with mock.patch("amde.arena.gc2.runner.build_gc2_adapter", return_value=boom_adapter):
                r_boom = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="amde_v7_1_automl",
                    dataset_id="oml_diabetes",
                    task_type="binary",
                    seed=101,
                    X_train=X[:36],
                    y_train=y[:36],
                    X_val=X[36:48],
                    y_val=y[36:48],
                    X_test=X[48:],
                    y_test=y[48:],
                    primary_metric="roc_auc",
                    time_budget_s=2.0,
                )
            self.assertEqual(r_boom["state"], "FAILED")
            self.assertEqual(r_boom["failure_class"], FailureClass.MODEL_FAILURE.value)
            runs = store.list_runs(include_demo=True)["runs"]
            self.assertTrue(all(r["state"] == "FAILED" for r in runs))
            self.assertTrue(store.verify_event_chain()["valid"])

    def test_official_sandboxed_dispatches_hardened_docker_container_without_y_test(self) -> None:
        X, y = make_classification(n_samples=60, n_features=6, random_state=11)
        y_train, y_val, y_test = y[:36], y[36:48], y[48:]
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            (fake_repo / "docker" / "gc2").mkdir(parents=True, exist_ok=True)
            manifest = {
                "docker_daemon_available": True,
                "qualification_status": "QUALIFIED_CONTAINER_FLEET",
                "images": [
                    {
                        "entrant_id": "flaml_automl",
                        "track": "main_complete_automl",
                        "image_tag": "amde/gc2-flaml_automl:2.0.0",
                        "image_digest": "sha256:" + "a" * 64,
                        "container_smoke_passed": True,
                    }
                ],
            }
            (fake_repo / "docker" / "gc2" / "image_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            captured_cmds: list[list[str]] = []
            y_test_staged: list[bool] = []

            def fake_docker_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
                captured_cmds.append(list(cmd))
                in_mount = [arg.split(":/input:ro")[0] for arg in cmd if isinstance(arg, str) and arg.endswith(":/input:ro")][0]
                out_mount = [arg.split(":/output:rw")[0] for arg in cmd if isinstance(arg, str) and arg.endswith(":/output:rw")][0]
                in_files = {p.name for p in Path(in_mount).iterdir()}
                y_test_staged.append("y_test.json" in in_files or "y_test" in in_files)
                probs = [[0.9, 0.1] if int(v) == 0 else [0.1, 0.9] for v in y_test]
                pred_payload = {
                    "entrant_id": "flaml_automl",
                    "status": "ok",
                    "train_time_s": 0.42,
                    "inference_time_s": 0.01,
                    "peak_rss_mb": 42.5,
                    "eval_trials": 3,
                    "error": None,
                    "metadata": {"package_version": "2.8.0"},
                    "y_test_pred": y_test.tolist(),
                    "y_test_proba": probs,
                }
                (Path(out_mount) / "predictions.json").write_text(json.dumps(pred_payload), encoding="utf-8")
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

            store = ObservatoryStore(Path(tmp) / "obs_official.db")
            runner = GC2CampaignRunner(
                repo_root=fake_repo,
                store=store,
                evidence_root=Path(tmp) / "ev_official",
                campaign_id="official_dispatch_test",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
            )
            runner.register_campaign()

            def _forbid_in_process(*args, **kwargs):  # type: ignore[no-untyped-def]
                raise AssertionError("In-process adapter must NOT execute in OFFICIAL_SANDBOXED mode")

            with (
                mock.patch("amde.arena.gc2.runner.evaluate_campaign_preflight", return_value={"ready_for_official_campaign": True, "blockers": []}),
                mock.patch("amde.arena.gc2.runner.build_gc2_adapter", side_effect=_forbid_in_process),
                mock.patch("amde.arena.gc2.runner.subprocess.run", side_effect=fake_docker_run),
            ):
                res = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="flaml_automl",
                    dataset_id="oml_kr_vs_kp",
                    task_type="binary",
                    seed=101,
                    X_train=X[:36],
                    y_train=y_train,
                    X_val=X[36:48],
                    y_val=y_val,
                    X_test=X[48:],
                    y_test=y_test,
                    primary_metric="roc_auc",
                    time_budget_s=5.0,
                )

            self.assertEqual(res["state"], "COMPLETED")
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            for required_flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "10001:10001"):
                self.assertIn(required_flag, cmd)
            self.assertIn("/opt/amde/scripts/gc2_container_worker.py", cmd)
            self.assertEqual(y_test_staged, [False])
            self.assertGreater(res["skill_score"], 0.9)


if __name__ == "__main__":
    unittest.main()
