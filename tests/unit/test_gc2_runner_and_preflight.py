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
            inspect_cmds: list[list[str]] = []
            y_test_staged: list[bool] = []

            def fake_docker_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
                if len(cmd) >= 3 and cmd[:3] == ["docker", "image", "inspect"]:
                    inspect_cmds.append(list(cmd))
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="sha256:" + "a" * 64 + "\n", stderr="")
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
            self.assertEqual(len(inspect_cmds), 1)
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            for required_flag in (
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "10001:10001",
                "--cpus=4",
                "--memory=8g",
                "--entrypoint",
            ):
                self.assertIn(required_flag, cmd)
            ep_idx = cmd.index("--entrypoint")
            self.assertEqual(cmd[ep_idx + 1], "python")
            expected_digest = "sha256:" + "a" * 64
            img_idx = cmd.index(expected_digest)
            self.assertEqual(cmd[ep_idx + 2], expected_digest)
            self.assertEqual(cmd[img_idx + 1], "/opt/amde/scripts/gc2_container_worker.py")
            self.assertEqual(y_test_staged, [False])
            self.assertGreater(res["skill_score"], 0.9)

            # Digest mismatch on docker image inspect must fail closed cleanly
            def fake_bad_inspect(cmd, **kwargs):  # type: ignore[no-untyped-def]
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="sha256:" + "b" * 64 + "\n", stderr="")

            with (
                mock.patch("amde.arena.gc2.runner.evaluate_campaign_preflight", return_value={"ready_for_official_campaign": True, "blockers": []}),
                mock.patch("amde.arena.gc2.runner.subprocess.run", side_effect=fake_bad_inspect),
            ):
                res_bad = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="flaml_automl",
                    dataset_id="oml_kr_vs_kp",
                    task_type="binary",
                    seed=102,
                    X_train=X[:36],
                    y_train=y_train,
                    X_val=X[36:48],
                    y_val=y_val,
                    X_test=X[48:],
                    y_test=y_test,
                    primary_metric="roc_auc",
                    time_budget_s=5.0,
                )
            self.assertEqual(res_bad["state"], "FAILED")
            self.assertEqual(res_bad["failure_class"], FailureClass.MODEL_FAILURE.value)
            self.assertIn("digest mismatch", res_bad["error"])

            # Pre-existing write-once bundle directory on disk must raise FileExistsError rather than overwriting
            dup_seed = 202
            pre_bundle_dir = runner.evidence_root / f"evb_official_dispatch_test_{CampaignStage.SCREENING.value}_flaml_automl_oml_kr_vs_kp_s{dup_seed}_a3"
            pre_bundle_dir.mkdir(parents=True, exist_ok=True)
            with (
                mock.patch("amde.arena.gc2.runner.evaluate_campaign_preflight", return_value={"ready_for_official_campaign": True, "blockers": []}),
                mock.patch("amde.arena.gc2.runner.subprocess.run", side_effect=fake_docker_run),
                self.assertRaises(FileExistsError),
            ):
                runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="flaml_automl",
                    dataset_id="oml_kr_vs_kp",
                    task_type="binary",
                    seed=dup_seed,
                    X_train=X[:36],
                    y_train=y_train,
                    X_val=X[36:48],
                    y_val=y_val,
                    X_test=X[48:],
                    y_test=y_test,
                    primary_metric="roc_auc",
                    time_budget_s=5.0,
                )

    def test_stage_container_inputs_and_worker_preserve_digit_categoricals_and_na(self) -> None:
        import pandas as pd
        from scripts.gc2_container_worker import main as worker_main
        from amde.arena.gc2.runner import _stage_container_inputs

        df = pd.DataFrame(
            {
                "digit_cat": pd.Categorical(["1", "2", "3", "1", None, "2"], categories=["1", "2", "3"]),
                "zero_pad": pd.Series(["001", "002", "003", None, "001", "002"], dtype="string"),
                "int_cat": pd.Categorical([10, 20, 10, None, 20, 10], categories=[10, 20]),
                "num": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
            }
        )
        y = np.array([0, 1, 0, 1, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            out_dir = Path(tmp) / "out"
            in_dir.mkdir()
            _stage_container_inputs(
                in_dir,
                entrant_id="amde_v7_1_automl",
                task_type="binary",
                seed=101,
                time_budget_s=4.0,
                max_evals=2,
                max_workers=1,
                X_train=df,
                y_train=y,
                X_val=df.iloc[:2],
                y_val=y[:2],
                X_test=df.iloc[4:],
            )
            self.assertFalse((in_dir / "y_test.json").exists())
            captured_X: list[pd.DataFrame] = []

            class DummyAdapter:
                def run_task(self, **kw):  # type: ignore[no-untyped-def]
                    captured_X.append(kw["X_train"].copy())
                    return mock.MagicMock(
                        entrant_id="amde_v7_1_automl",
                        status="ok",
                        train_time_s=0.1,
                        inference_time_s=0.01,
                        peak_rss_mb=10.0,
                        eval_trials=1,
                        error=None,
                        metadata={},
                        y_test_pred=np.array([0, 1]),
                        y_test_proba=np.array([[0.8, 0.2], [0.2, 0.8]]),
                    )

            with mock.patch("scripts.gc2_container_worker.build_gc2_adapter", return_value=DummyAdapter()):
                rc = worker_main(["--input-dir", str(in_dir), "--output-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            self.assertEqual(len(captured_X), 1)
            got = captured_X[0]
            self.assertIsInstance(got["digit_cat"].dtype, pd.CategoricalDtype)
            self.assertEqual(got["digit_cat"].isna().sum(), 1)
            self.assertEqual(got["digit_cat"].iloc[0], "1")
            self.assertEqual(got["zero_pad"].iloc[0], "001")
            self.assertTrue(pd.isna(got["zero_pad"].iloc[3]))
            self.assertEqual(got["int_cat"].isna().sum(), 1)
            self.assertEqual(got["int_cat"].iloc[0], 10)
            preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
            self.assertEqual(preds["status"], "ok")

    def test_gate10_does_not_false_positive_across_fail_heading_and_subtable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            docs = fake_repo / "docs" / "championship" / "global-v2"
            docs.mkdir(parents=True, exist_ok=True)
            (fake_repo / "SHA256SUMS.txt").write_text("", encoding="utf-8")
            fake_sha = "f" * 40
            (docs / "INDEPENDENT_REVIEW_REPORT.md").write_text(
                f"## Independent Review (Commit `{fake_sha}`)\n\n"
                "### Verdict: `FAIL`\n\n"
                "Sub-item table:\n- Item A: verdict: PASS\n",
                encoding="utf-8",
            )
            with mock.patch("amde.arena.gc2.runner._current_head_sha", return_value=fake_sha):
                pf = evaluate_campaign_preflight(fake_repo, mode="OFFICIAL_SANDBOXED")
            self.assertEqual(pf["gates"]["independent_readiness_audit"]["status"], "NOT_RUN")


if __name__ == "__main__":
    unittest.main()
