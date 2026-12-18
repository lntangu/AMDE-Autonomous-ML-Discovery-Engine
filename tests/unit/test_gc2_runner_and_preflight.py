"""Unit tests for GC2 preflight fail-closed gating, campaign runner telemetry, and demo isolation (Step 6)."""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from sklearn.datasets import make_classification

from amde.arena.gc2.adapters import GC2_ADAPTER_REGISTRY
from amde.arena.gc2.protocol import (
    FROZEN_TIER_RESOURCE_POLICY,
    CampaignStage,
    DataOfficiality,
    FailureClass,
    build_hardened_docker_resource_flags,
    get_tier_resource_policy,
)
from amde.arena.gc2.registry import AMDEv71AutoMLAdapter
from amde.arena.gc2.runner import (
    GC2CampaignRunner,
    evaluate_campaign_preflight,
    run_local_smoke_campaign,
    stage_minimal_runtime_payload,
)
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
            shutil.copytree(ROOT / "src", fake_repo / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copytree(ROOT / "scripts", fake_repo / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (fake_repo / ".git").mkdir(parents=True, exist_ok=True)
            (fake_repo / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n", encoding="utf-8")
            (fake_repo / ".env").write_text("SECRET_TOKEN=supersecret\n", encoding="utf-8")
            (fake_repo / "docs").mkdir(parents=True, exist_ok=True)
            (fake_repo / "docs" / "private.md").write_text("private notes\n", encoding="utf-8")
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
            payload_checks: list[dict[str, object]] = []

            def fake_docker_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
                if len(cmd) >= 2 and cmd[:2] == ["docker", "info"]:
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout='{"runsc":{},"runc":{}}\n', stderr="")
                if len(cmd) >= 3 and cmd[:3] == ["docker", "image", "inspect"]:
                    inspect_cmds.append(list(cmd))
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="sha256:" + "a" * 64 + "\n", stderr="")
                captured_cmds.append(list(cmd))
                in_mount = [arg.split(":/input:ro")[0] for arg in cmd if isinstance(arg, str) and arg.endswith(":/input:ro")][0]
                out_mount = [arg.split(":/output:rw")[0] for arg in cmd if isinstance(arg, str) and arg.endswith(":/output:rw")][0]
                amde_mount = [arg.split(":/opt/amde:ro")[0] for arg in cmd if isinstance(arg, str) and arg.endswith(":/opt/amde:ro")][0]
                amde_root = Path(amde_mount)
                payload_checks.append(
                    {
                        "same_as_repo": amde_root.resolve() == fake_repo.resolve(),
                        "has_worker": (amde_root / "scripts" / "gc2_container_worker.py").is_file(),
                        "has_git": (amde_root / ".git").exists(),
                        "has_env": (amde_root / ".env").exists(),
                        "has_docs": (amde_root / "docs").exists(),
                        "has_runner": (amde_root / "src" / "amde" / "arena" / "gc2" / "runner.py").exists(),
                        "has_datasets": (amde_root / "src" / "amde" / "arena" / "gc2" / "datasets.py").exists(),
                        "has_api": (amde_root / "src" / "amde" / "arena" / "gc2" / "api.py").exists(),
                        "has_cli": (amde_root / "src" / "amde" / "arena" / "gc2" / "cli.py").exists(),
                    }
                )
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
                "--memory-swap=8g",
                "OMP_NUM_THREADS=4",
                "OPENBLAS_NUM_THREADS=4",
                "MKL_NUM_THREADS=4",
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
            self.assertEqual(
                payload_checks,
                [
                    {
                        "same_as_repo": False,
                        "has_worker": True,
                        "has_git": False,
                        "has_env": False,
                        "has_docs": False,
                        "has_runner": False,
                        "has_datasets": False,
                        "has_api": False,
                        "has_cli": False,
                    }
                ],
            )
            self.assertGreater(res["skill_score"], 0.9)

            # Digest mismatch on docker image inspect must fail closed cleanly
            def fake_bad_inspect(cmd, **kwargs):  # type: ignore[no-untyped-def]
                if len(cmd) >= 2 and cmd[:2] == ["docker", "info"]:
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout='{"runsc":{}}\n', stderr="")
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

    def test_stage_minimal_runtime_payload_excludes_secrets_and_imports_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            shutil.copytree(ROOT / "src", fake_repo / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copytree(ROOT / "scripts", fake_repo / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for rel, body in (
                (".git/config", "[core]\n\tbare = false\n"),
                (".env", "CF_API_TOKEN=secret\n"),
                ("secrets.json", '{"token": "ghp_123"}\n'),
                ("docs/secret.md", "confidential\n"),
                ("tests/test_x.py", "x = 1\n"),
            ):
                p = fake_repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            payload = Path(tmp) / "payload"
            payload.mkdir()
            meta = stage_minimal_runtime_payload(fake_repo, payload, include_qualify_harness=False)
            self.assertGreater(meta["file_count"], 10)
            self.assertRegex(meta["payload_sha256"], r"^[0-9a-f]{64}$")
            for forbidden in (
                ".git",
                ".env",
                "secrets.json",
                "docs",
                "tests",
                "scripts/gc2_qualify_adapters.py",
                "src/amde/arena/gc2/runner.py",
                "src/amde/arena/gc2/datasets.py",
                "src/amde/arena/gc2/api.py",
                "src/amde/arena/gc2/cli.py",
            ):
                self.assertFalse((payload / forbidden).exists(), msg=f"Forbidden path leaked into payload: {forbidden}")

            # Verify staged payload supports standalone adapter & container worker imports
            sub_env = dict(os.environ)
            sub_env["PYTHONPATH"] = f"{payload / 'src'}{os.pathsep}{payload}"
            proc = subprocess.run(
                [sys.executable, "-c", "import amde.arena.gc2.adapters, scripts.gc2_container_worker; print('PAYLOAD_OK')"],
                cwd=str(payload),
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Payload import failed: {proc.stderr}")
            self.assertIn("PAYLOAD_OK", proc.stdout)

    def test_stage_minimal_runtime_payload_coexists_with_installed_wheel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / "payload"
            payload.mkdir()
            stage_minimal_runtime_payload(ROOT, payload, include_qualify_harness=True)

            fake_site = Path(tmp) / "fake_site"
            (fake_site / "amde" / "v6").mkdir(parents=True, exist_ok=True)
            (fake_site / "amde" / "arena" / "championships").mkdir(parents=True, exist_ok=True)
            (fake_site / "amde" / "wrapper.py").write_text('WHEEL_SENTINEL = "from_wheel"\n', encoding="utf-8")
            (fake_site / "amde" / "v6" / "_algir_native.py").write_text(
                'NATIVE_SENTINEL = "from_wheel_native"\n', encoding="utf-8"
            )
            (fake_site / "amde" / "arena" / "championships" / "__init__.py").write_text(
                'ARENA_WHEEL_SENTINEL = "from_wheel_arena"\n', encoding="utf-8"
            )

            sub_env = dict(os.environ)
            sub_env["PYTHONPATH"] = f"{payload / 'src'}{os.pathsep}{fake_site}"
            probe = """
import json
import amde
import amde.wrapper
import amde.v6
import amde.v6._algir_native
import amde.arena
import amde.arena.championships
import amde.arena.gc2.adapters
print(json.dumps({
    "amde_file": amde.__file__,
    "amde_path": list(amde.__path__),
    "wrapper_file": amde.wrapper.__file__,
    "wrapper_sentinel": amde.wrapper.WHEEL_SENTINEL,
    "native_file": amde.v6._algir_native.__file__,
    "native_sentinel": amde.v6._algir_native.NATIVE_SENTINEL,
    "arena_champ_file": amde.arena.championships.__file__,
    "arena_champ_sentinel": amde.arena.championships.ARENA_WHEEL_SENTINEL,
    "gc2_adapters_file": amde.arena.gc2.adapters.__file__,
    "leaked_helper": [
        "_gc2_extend_path" in dir(amde),
        "_gc2_extend_path" in dir(amde.v6),
        "_gc2_extend_path" in dir(amde.arena),
    ],
}))
""".strip()
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=str(tmp),
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Coexistence probe failed: {proc.stderr}")
            data = json.loads(proc.stdout.strip())
            self.assertTrue(Path(data["amde_file"]).resolve().is_relative_to((payload / "src" / "amde").resolve()))
            resolved_paths = [Path(p).resolve() for p in data["amde_path"]]
            self.assertIn((payload / "src" / "amde").resolve(), resolved_paths)
            self.assertIn((fake_site / "amde").resolve(), resolved_paths)
            self.assertEqual(Path(data["wrapper_file"]).resolve(), (fake_site / "amde" / "wrapper.py").resolve())
            self.assertEqual(data["wrapper_sentinel"], "from_wheel")
            self.assertEqual(Path(data["native_file"]).resolve(), (fake_site / "amde" / "v6" / "_algir_native.py").resolve())
            self.assertEqual(data["native_sentinel"], "from_wheel_native")
            self.assertEqual(
                Path(data["arena_champ_file"]).resolve(),
                (fake_site / "amde" / "arena" / "championships" / "__init__.py").resolve(),
            )
            self.assertEqual(data["arena_champ_sentinel"], "from_wheel_arena")
            self.assertEqual(
                Path(data["gc2_adapters_file"]).resolve(),
                (payload / "src" / "amde" / "arena" / "gc2" / "adapters.py").resolve(),
            )
            self.assertEqual(data["leaked_helper"], [False, False, False])

            # Repo source __init__.py files must remain unmodified; only staged copies are extended.
            for init_rel in ("src/amde/__init__.py", "src/amde/arena/__init__.py", "src/amde/v6/__init__.py"):
                self.assertNotIn("_gc2_extend_path", (ROOT / init_rel).read_text(encoding="utf-8"))
                self.assertIn("_gc2_extend_path", (payload / init_rel).read_text(encoding="utf-8"))

    def test_frozen_resource_parity_across_policy_dockerfiles_and_yaml(self) -> None:
        from docker.gc2.build_and_qualify import DEFAULT_DOCKER_RUN_FLAGS

        spec = yaml.safe_load((ROOT / "docs" / "championship" / "global-v2" / "benchmark_campaign_1367.yaml").read_text(encoding="utf-8"))
        yaml_tiers = spec["resource_policy_by_tier"]
        self.assertEqual(set(yaml_tiers.keys()), set(FROZEN_TIER_RESOURCE_POLICY.keys()))

        for tier in ("small", "medium", "large"):
            pol = get_tier_resource_policy(tier)
            self.assertEqual(pol["memory_swap"], pol["memory"])
            self.assertEqual(pol["cpus"], 4)
            self.assertEqual(pol["threads"], 4)
            self.assertEqual(yaml_tiers[tier]["time_budget_s"], pol["time_budget_s"])
            self.assertEqual(yaml_tiers[tier]["cpus"], pol["cpus"])
            self.assertEqual(yaml_tiers[tier]["memory"], pol["memory"])
            self.assertEqual(yaml_tiers[tier]["memory_swap"], pol["memory_swap"])
            self.assertEqual(yaml_tiers[tier]["threads"], pol["threads"])

            flags = build_hardened_docker_resource_flags(tier)
            self.assertIn(f"--cpus={pol['cpus']}", flags)
            self.assertIn(f"--memory={pol['memory']}", flags)
            self.assertIn(f"--memory-swap={pol['memory_swap']}", flags)
            self.assertIn(f"OMP_NUM_THREADS={pol['threads']}", flags)

        self.assertEqual(DEFAULT_DOCKER_RUN_FLAGS, build_hardened_docker_resource_flags("small"))
        self.assertIn("--memory-swap=4g", DEFAULT_DOCKER_RUN_FLAGS)
        self.assertIn("--cpus=4", DEFAULT_DOCKER_RUN_FLAGS)
        self.assertIn("OMP_NUM_THREADS=4", DEFAULT_DOCKER_RUN_FLAGS)

        dockerfiles = sorted((ROOT / "docker" / "gc2").glob("Dockerfile.*"))
        self.assertEqual(len(dockerfiles), 11)
        for df in dockerfiles:
            txt = df.read_text(encoding="utf-8")
            self.assertIn("OMP_NUM_THREADS=4", txt, msg=df.name)
            self.assertIn("OPENBLAS_NUM_THREADS=4", txt, msg=df.name)
            self.assertIn("MKL_NUM_THREADS=4", txt, msg=df.name)

    def test_post_fit_x_test_boundary_for_all_adapters(self) -> None:
        # 1. Verify source ordering: every external GC2 adapter calls .fit()/.train() strictly before X_test conversion
        external_ids = [k for k in GC2_ADAPTER_REGISTRY if k != "amde_v7_1_automl"]
        for eid in external_ids:
            cls = GC2_ADAPTER_REGISTRY[eid]
            src = inspect.getsource(cls.run_task)
            m_fit = re.search(r"\b(?:fit|fit_predict|train|run|compare_models)\s*\(", src)
            m_te = re.search(r"(?:_to_dataframe|_to_numeric_matrix)\(\s*X_test\b", src)
            self.assertIsNotNone(m_fit, msg=f"Missing fit call in {eid}")
            self.assertIsNotNone(m_te, msg=f"Missing X_test conversion in {eid}")
            assert m_fit is not None and m_te is not None
            self.assertGreater(m_te.start(), m_fit.start(), msg=f"{eid} inspects X_test before fitting completes")

        # 2. Live _XTestGuard proxy on AMDEv71AutoMLAdapter verifying fit completes before X_test access
        X, y = make_classification(n_samples=60, n_features=6, random_state=7)
        fit_state = {"done": False}
        X_test_arr = X[48:]

        class _XTestGuard:
            def __array__(self, dtype=None):  # type: ignore[no-untyped-def]
                if not fit_state["done"]:
                    raise AssertionError("X_test coerced before estimator fit completed!")
                return np.asarray(X_test_arr, dtype=dtype) if dtype is not None else np.asarray(X_test_arr)

            def __len__(self) -> int:
                if not fit_state["done"]:
                    raise AssertionError("len(X_test) queried before estimator fit completed!")
                return len(X_test_arr)

            def __getattr__(self, item: str):  # type: ignore[no-untyped-def]
                if not fit_state["done"]:
                    raise AssertionError(f"X_test.{item} accessed before estimator fit completed!")
                return getattr(X_test_arr, item)

        from amde.wrapper import AMDEClassifier

        orig_fit = AMDEClassifier.fit

        def tracked_fit(self_est, X_tr, y_tr, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = orig_fit(self_est, X_tr, y_tr, *args, **kwargs)
            fit_state["done"] = True
            return out

        with mock.patch.object(AMDEClassifier, "fit", tracked_fit):
            res = AMDEv71AutoMLAdapter().run_task(
                X_train=X[:36],
                y_train=y[:36],
                X_val=X[36:48],
                y_val=y[36:48],
                X_test=_XTestGuard(),  # type: ignore[arg-type]
                task_type="binary",
                seed=101,
                time_budget_s=2.0,
                max_evals=2,
                max_workers=1,
            )
        self.assertEqual(res.status, "ok", msg=f"Unexpected failure: {res.error}")
        self.assertTrue(fit_state["done"])

    def test_runner_events_conform_to_observatory_schema_and_register_metadata(self) -> None:
        import jsonschema

        schema = json.loads(
            (ROOT / "docs" / "championship" / "global-v2" / "observatory_event_schema.json").read_text(encoding="utf-8")
        )
        validator = jsonschema.Draft202012Validator(schema)
        X, y = make_classification(n_samples=60, n_features=6, random_state=19)
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "obs_schema.db")
            runner = GC2CampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=Path(tmp) / "ev",
                campaign_id="schema_check_campaign",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
            )
            runner.register_campaign()
            reg = runner.register_metadata_from_files()
            self.assertTrue(reg["valid_registry"])
            self.assertEqual(len(reg["eligible_main_track_ids"]), 10)
            self.assertEqual(reg["datasets_registered"], 62)

            res = runner.execute_attempt(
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
                max_evals=2,
            )
            self.assertEqual(res["state"], "COMPLETED")
            boom_adapter = mock.MagicMock()
            boom_adapter.run_task.side_effect = RuntimeError("synthetic failure for schema check")
            with mock.patch("amde.arena.gc2.runner.build_gc2_adapter", return_value=boom_adapter):
                r_fail = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="amde_v7_1_automl",
                    dataset_id="oml_diabetes",
                    task_type="binary",
                    seed=202,
                    X_train=X[:36],
                    y_train=y[:36],
                    X_val=X[36:48],
                    y_val=y[36:48],
                    X_test=X[48:],
                    y_test=y[48:],
                    primary_metric="roc_auc",
                    time_budget_s=2.0,
                    max_evals=2,
                )
            self.assertEqual(r_fail["state"], "FAILED")
            events = store.list_events(include_demo=True)
            self.assertGreaterEqual(len(events), 9)
            self.assertTrue(any(ev.get("event_type") == "RUN_FAILED" and ev.get("error_class") == FailureClass.MODEL_FAILURE.value for ev in events))
            for ev in events:
                validator.validate(ev)
            self.assertEqual(store.list_runs(include_demo=False)["total"], 0)
            self.assertEqual(store.get_overview(include_demo=False)["officiality"], "NO_OFFICIAL_RUNS_RECORDED")
            lb = store.compute_leaderboards_and_statistics(include_demo=True)
            pq_rows = {r["entrant_id"]: r for r in lb["leaderboards"]["predictive_quality"]}
            self.assertEqual(pq_rows["amde_v7_1_automl"]["status"], "OK")
            self.assertEqual(pq_rows["flaml_automl"]["status"], "NO_RECORDS")

    def test_amde_adapter_reports_dynamic_package_version(self) -> None:
        from amde import __version__ as amde_ver

        X, y = make_classification(n_samples=60, n_features=6, random_state=21)
        res = AMDEv71AutoMLAdapter().run_task(
            X_train=X[:36],
            y_train=y[:36],
            X_val=X[36:48],
            y_val=y[36:48],
            X_test=X[48:],
            task_type="binary",
            seed=101,
            time_budget_s=2.0,
            max_evals=2,
            max_workers=1,
        )
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.metadata.get("package_version"), amde_ver)

    def test_official_sandbox_timeout_cleans_up_container_and_gvisor_runtime_flag(self) -> None:
        X, y = make_classification(n_samples=60, n_features=6, random_state=31)
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            (fake_repo / "docker" / "gc2").mkdir(parents=True, exist_ok=True)
            shutil.copytree(ROOT / "src", fake_repo / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copytree(ROOT / "scripts", fake_repo / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            manifest = {
                "docker_daemon_available": True,
                "gvisor_runsc_available": True,
                "qualification_status": "QUALIFIED_GVISOR_SANDBOXED",
                "images": [
                    {
                        "entrant_id": "flaml_automl",
                        "track": "main_complete_automl",
                        "image_tag": "amde/gc2-flaml_automl:2.0.0",
                        "image_digest": "sha256:" + "c" * 64,
                        "container_smoke_passed": True,
                    }
                ],
            }
            (fake_repo / "docker" / "gc2" / "image_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            seen_cmds: list[list[str]] = []

            def fake_timeout_docker(cmd, **kwargs):  # type: ignore[no-untyped-def]
                seen_cmds.append(list(cmd))
                if len(cmd) >= 2 and cmd[:2] == ["docker", "info"]:
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout='{"runsc":{}}\n', stderr="")
                if cmd[:3] == ["docker", "image", "inspect"]:
                    return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="sha256:" + "c" * 64 + "\n", stderr="")
                if cmd[:2] == ["docker", "run"]:
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=5.0)
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

            store = ObservatoryStore(Path(tmp) / "obs_timeout.db")
            runner = GC2CampaignRunner(
                repo_root=fake_repo,
                store=store,
                evidence_root=Path(tmp) / "ev_timeout",
                campaign_id="timeout_cleanup_test",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
            )
            runner.register_campaign()
            with (
                mock.patch("amde.arena.gc2.runner.evaluate_campaign_preflight", return_value={"ready_for_official_campaign": True, "blockers": []}),
                mock.patch("amde.arena.gc2.runner.subprocess.run", side_effect=fake_timeout_docker),
            ):
                res = runner.execute_attempt(
                    stage=CampaignStage.SCREENING,
                    entrant_id="flaml_automl",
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
                    time_budget_s=5.0,
                )
            self.assertEqual(res["state"], "FAILED")
            self.assertEqual(res["failure_class"], FailureClass.TIMEOUT.value)
            run_cmd = [c for c in seen_cmds if c[:2] == ["docker", "run"]][0]
            rm_cmds = [c for c in seen_cmds if c[:3] == ["docker", "rm", "-f"]]
            self.assertIn("--runtime=runsc", run_cmd)
            self.assertIn("--name", run_cmd)
            cname = run_cmd[run_cmd.index("--name") + 1]
            self.assertEqual(len(rm_cmds), 1)
            self.assertEqual(rm_cmds[0], ["docker", "rm", "-f", cname])

    def test_runner_crash_recovery_reconciles_stranded_runs_and_restores_budget(self) -> None:
        X, y = make_classification(n_samples=60, n_features=6, random_state=33)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "crash_resume.db"
            ev = Path(tmp) / "ev_resume"
            store = ObservatoryStore(db)
            r1 = GC2CampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=ev,
                campaign_id="resume_test_cmp",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
            )
            r1.register_campaign()
            done_res = r1.execute_attempt(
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
                max_evals=2,
            )
            self.assertEqual(done_res["state"], "COMPLETED")
            # Simulate mid-flight crash leaving attempt 2 stranded in RUNNING
            store.upsert_run(
                {
                    "run_id": "resume_test_cmp_stage_a_screening_amde_v7_1_automl_oml_diabetes_s202_a2",
                    "campaign_id": "resume_test_cmp",
                    "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                    "stage": CampaignStage.SCREENING.value,
                    "entrant_id": "amde_v7_1_automl",
                    "dataset_id": "oml_diabetes",
                    "task_type": "binary",
                    "seed": 202,
                    "attempt_number": 2,
                    "state": "RUNNING",
                    "updated_utc": "2026-12-17T04:00:00Z",
                }
            )
            # Restart with fresh store and runner instance
            store2 = ObservatoryStore(db)
            r2 = GC2CampaignRunner(
                repo_root=ROOT,
                store=store2,
                evidence_root=ev,
                campaign_id="resume_test_cmp",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
            )
            snap = r2.resume_from_store()
            self.assertEqual(len(snap["reconciled_stranded_runs"]), 1)
            self.assertEqual(snap["restored_budget"]["total_attempts"], 2)
            self.assertEqual(snap["restored_budget"]["scheduled_attempts"], 2)
            self.assertIn((CampaignStage.SCREENING.value, "amde_v7_1_automl", "oml_diabetes", 101), snap["completed_keys"])
            self.assertTrue(store2.verify_event_chain()["valid"])

    def test_current_head_sha_falls_back_to_gitdir_without_git_subprocess(self) -> None:
        from amde.arena.gc2.runner import _current_head_sha

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            wt = tp / "worktree"
            gd = tp / "main_git" / "worktrees" / "wt1"
            main_refs = tp / "main_git" / "refs" / "heads"
            wt.mkdir(parents=True)
            gd.mkdir(parents=True)
            main_refs.mkdir(parents=True)
            expected_sha = "a1b2c3d4" * 5
            (main_refs / "gc2-test").write_text(expected_sha + "\n", encoding="utf-8")
            (gd / "HEAD").write_text("ref: refs/heads/gc2-test\n", encoding="utf-8")
            (gd / "commondir").write_text("../..\n", encoding="utf-8")
            (wt / ".git").write_text(f"gitdir: {gd}\n", encoding="utf-8")
            with mock.patch("amde.arena.gc2.runner.subprocess.check_output", side_effect=OSError("no git")):
                self.assertEqual(_current_head_sha(wt), expected_sha)


if __name__ == "__main__":
    unittest.main()
