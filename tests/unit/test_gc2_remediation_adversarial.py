"""Adversarial & regression tests for GC2 P0-P2 remediation invariants."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from amde.arena.artifacts.hashing import canonical_json_sha256
from amde.arena.gc2 import cli
from amde.arena.gc2.cluster import (
    ClusterTaskRegistry,
    DuplicateSubmissionError,
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
    WorkerAuthorizationError,
)
from amde.arena.gc2.datasets import (
    FROZEN_STAGE_B_DATASET_IDS,
    serialize_dataframe_preserving_dtypes,
)
from amde.arena.gc2.protocol import CampaignStage, DataOfficiality, FailureClass, GC2Verdict, RunLifecycleState
from amde.arena.gc2.providers import GitHubActionsWorkerAdapter
from amde.arena.gc2.runner import probe_live_gvisor_runtime, referee_score_prediction_artifact
from amde.arena.gc2.statistics import compute_gc2_leaderboards_and_verdict, evaluate_gc2_predictions


ROOT = Path(__file__).resolve().parents[2]
GC2_DOCS = ROOT / "docs" / "championship" / "global-v2"


class GC2RemediationAdversarialTests(unittest.TestCase):
    """Comprehensive adversarial checks enforcing P0-P2 GC2 safety, statistical, and execution invariants."""

    def _build_temp_staged_repo(self, tmp_path: Path, dataset_id: str = "oml_kr_vs_kp") -> tuple[Path, Path]:
        repo_root = tmp_path / "repo"
        gc2_docs = repo_root / "docs" / "championship" / "global-v2"
        gc2_docs.mkdir(parents=True, exist_ok=True)
        staging_dir = tmp_path / "staged"

        X, y = make_classification(
            n_samples=90,
            n_features=6,
            n_informative=4,
            n_redundant=1,
            random_state=77,
        )
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        df["class"] = [f"c{int(v)}" for v in y]
        ds_dir = staging_dir / dataset_id
        info = serialize_dataframe_preserving_dtypes(df, ds_dir, name="data")

        manifest = {
            "schema_version": "gc2_dataset_staging_manifest_v1",
            "protocol_version": "2.0.0",
            "datasets": [
                {
                    "dataset_id": dataset_id,
                    "stage": "stage_a_screening",
                    "category": "iid_classification",
                    "task_type": "binary",
                    "target_column": "class",
                    "primary_metric": "roc_auc",
                    "dataset_family_key": "kr-vs-kp",
                    "budget_tier": "small",
                    "content_sha256": info["content_sha256"],
                }
            ],
        }
        (gc2_docs / "dataset_staging_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return repo_root, staging_dir

    def test_cli_rejects_synthetic_demo_in_official_mode_and_fails_closed_without_gvisor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "gc2.sqlite"
            rc_syn = cli.main(
                [
                    "cluster-worker",
                    "--worker-id",
                    "w_evil",
                    "--provider",
                    "github_actions",
                    "--db",
                    str(db),
                    "--officiality",
                    "OFFICIAL_SANDBOXED",
                    "--runtime-qualification",
                    "QUALIFIED_GVISOR_SANDBOXED",
                    "--official-auth",
                    "OFFICIAL_AUTHORIZED",
                    "--synthetic-demo-only",
                ]
            )
            self.assertEqual(rc_syn, 2)

            with mock.patch(
                "amde.arena.gc2.runner.probe_live_gvisor_runtime",
                return_value=(False, "docker info did not advertise runsc runtime"),
            ):
                rc_no_gvisor = cli.main(
                    [
                        "cluster-worker",
                        "--worker-id",
                        "w_fake_gvisor",
                        "--provider",
                        "github_actions",
                        "--db",
                        str(db),
                        "--officiality",
                        "OFFICIAL_SANDBOXED",
                        "--runtime-qualification",
                        "QUALIFIED_GVISOR_SANDBOXED",
                        "--official-auth",
                        "OFFICIAL_AUTHORIZED",
                    ]
                )
            self.assertEqual(rc_no_gvisor, 2)
            # Worker must NOT have been registered when fail-closed triggered
            reg = ClusterTaskRegistry(db)
            status = reg.get_cluster_status(include_demo=True)
            self.assertEqual(status["workers"], [])

    def test_probe_live_gvisor_runtime_requires_runsc_in_docker_info(self) -> None:
        with mock.patch(
            "amde.arena.gc2.runner.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["docker", "info"],
                returncode=0,
                stdout='{"runc":{"path":"runc"}}\n',
                stderr="",
            ),
        ):
            ok, msg = probe_live_gvisor_runtime()
        self.assertFalse(ok)
        self.assertIn("runsc", msg)

        with mock.patch(
            "amde.arena.gc2.runner.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["docker", "info"],
                returncode=0,
                stdout='{"runc":{},"runsc":{"path":"/usr/bin/runsc"}}\n',
                stderr="",
            ),
        ):
            ok_live, _ = probe_live_gvisor_runtime()
        self.assertTrue(ok_live)

    def test_real_cli_worker_submits_artifact_without_y_test_and_referee_scores_truthfully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_root, staging_dir = self._build_temp_staged_repo(tmp_path, dataset_id="oml_kr_vs_kp")
            db = tmp_path / "cluster.sqlite"
            ev_root = tmp_path / "evidence"
            reg = ClusterTaskRegistry(db)
            reg.enqueue_stage_tasks(
                campaign_id="cmp_real_demo",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
                stage="stage_a_screening",
                datasets=[
                    {
                        "dataset_id": "oml_kr_vs_kp",
                        "task_type": "binary",
                        "primary_metric": "roc_auc",
                        "split_kind": "iid",
                        "tier": "small",
                    }
                ],
                seeds=[101],
                entrants=[{"entrant_id": "amde_v7_1_automl", "container_image_spec": "local_real"}],
            )

            # 1. Worker executes genuine AMDE v7.1.1 adapter and submits artifact ONLY (moves task to EVALUATING)
            rc_worker = cli.main(
                [
                    "cluster-worker",
                    "--worker-id",
                    "local_real_worker",
                    "--provider",
                    "local_docker",
                    "--db",
                    str(db),
                    "--campaign-id",
                    "cmp_real_demo",
                    "--officiality",
                    "DEMO_NON_OFFICIAL",
                    "--repo-root",
                    str(repo_root),
                    "--staging-dir",
                    str(staging_dir),
                    "--evidence-root",
                    str(ev_root),
                    "--submit-artifacts-only",
                ]
            )
            self.assertEqual(rc_worker, 0)
            with reg.store._connect() as conn:
                trow = conn.execute("SELECT task_id, state, bundle_sha256 FROM cluster_tasks WHERE campaign_id = 'cmp_real_demo'").fetchone()
                self.assertIsNotNone(trow)
                real_tid = str(trow["task_id"])
                arow = conn.execute("SELECT artifact_json, prediction_artifact_sha256 FROM cluster_prediction_artifacts WHERE task_id = ?", (real_tid,)).fetchone()
                pre_run = conn.execute("SELECT state, score FROM runs WHERE campaign_id = 'cmp_real_demo'").fetchone()
            self.assertEqual(trow["state"], RunLifecycleState.EVALUATING.value)
            self.assertIsNotNone(pre_run)
            self.assertEqual(pre_run["state"], RunLifecycleState.EVALUATING.value)
            self.assertIsNone(pre_run["score"])
            self.assertIsNotNone(arow)
            artifact = json.loads(arow["artifact_json"])
            self.assertNotIn("y_test", artifact)
            self.assertEqual(artifact["execution_kind"], "REAL_LOCAL_ADAPTER")
            self.assertEqual(artifact["y_test_absent_verified"], True)
            self.assertIsNotNone(artifact["y_test_pred"])

            # 2. Trusted referee evaluates prediction artifact against protected y_test
            rc_ref = cli.main(
                [
                    "referee-evaluate",
                    "--db",
                    str(db),
                    "--task-id",
                    real_tid,
                    "--repo-root",
                    str(repo_root),
                    "--staging-dir",
                    str(staging_dir),
                    "--evidence-root",
                    str(ev_root),
                ]
            )
            self.assertEqual(rc_ref, 0)
            with reg.store._connect() as conn:
                done_task = conn.execute("SELECT state, bundle_sha256 FROM cluster_tasks WHERE task_id = ?", (real_tid,)).fetchone()
                run_row = conn.execute("SELECT run_id, state, score FROM runs WHERE campaign_id = 'cmp_real_demo'").fetchone()
                ev_row = conn.execute("SELECT bundle_id FROM evidence_bundles WHERE campaign_id = 'cmp_real_demo'").fetchone()
            self.assertEqual(done_task["state"], RunLifecycleState.COMPLETED.value)
            self.assertIsNotNone(run_row)
            self.assertEqual(run_row["state"], RunLifecycleState.COMPLETED.value)
            self.assertIsNotNone(run_row["score"])
            self.assertIsNotNone(ev_row)
            ver = reg.store.verify_evidence_bundle(str(ev_row["bundle_id"]), include_demo=True)
            self.assertTrue(ver["passed"], msg=str(ver))

    def test_official_control_plane_rejects_synthetic_unrefereed_runc_and_stale_lease(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "official.sqlite"
            reg = ClusterTaskRegistry(db)
            reg.enqueue_stage_tasks(
                campaign_id="cmp_official_sec",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                stage="stage_b_confirmatory",
                datasets=[
                    {
                        "dataset_id": FROZEN_STAGE_B_DATASET_IDS[i],
                        "task_type": "binary",
                        "primary_metric": "roc_auc",
                        "split_kind": "iid",
                        "tier": "medium",
                    }
                    for i in range(6)
                ],
                seeds=[303],
                entrants=[{"entrant_id": "flaml_automl", "container_image_spec": "sha256:" + "a" * 64}],
            )
            reg.register_worker(
                worker_id="w_gvisor",
                provider="github_actions",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
            )

            # Case 1: Reject synthetic connectivity ping on OFFICIAL_SANDBOXED
            t0 = reg.lease_next_task(worker_id="w_gvisor", campaign_id="cmp_official_sec", officiality="OFFICIAL_SANDBOXED")
            syn_ev = {
                "task_id": t0["task_id"],
                "execution_kind": "SYNTHETIC_CONNECTIVITY_PING",
                "synthetic_demo_only": True,
                "score": 0.99,
            }
            with self.assertRaises(WorkerAuthorizationError):
                reg.submit_task_result(
                    task_id=t0["task_id"],
                    worker_id="w_gvisor",
                    lease_id=t0["lease_id"],
                    attempt_number=t0["attempt_number"],
                    idempotency_key="idem_syn",
                    state=RunLifecycleState.COMPLETED,
                    bundle_sha256=canonical_json_sha256(syn_ev),
                    score=0.99,
                    skill_score=0.98,
                    evidence_payload=syn_ev,
                )

            # Case 2: Reject worker self-scored result (referee_evaluated=False) on OFFICIAL_SANDBOXED
            self_ev = {
                "task_id": t0["task_id"],
                "execution_kind": "REAL_GVISOR_CONTAINER",
                "docker_runtime": "runsc",
                "y_test_absent_verified": True,
                "image_digest": "sha256:" + "a" * 64,
                "prediction_artifact_sha256": "b" * 64,
                "referee_evaluated": False,
            }
            with self.assertRaises(WorkerAuthorizationError):
                reg.submit_task_result(
                    task_id=t0["task_id"],
                    worker_id="w_gvisor",
                    lease_id=t0["lease_id"],
                    attempt_number=t0["attempt_number"],
                    idempotency_key="idem_self",
                    state=RunLifecycleState.COMPLETED,
                    bundle_sha256=canonical_json_sha256(self_ev),
                    score=0.91,
                    skill_score=0.82,
                    evidence_payload=self_ev,
                    referee_evaluated=False,
                )

            # Case 3: Reject runc downgrade on OFFICIAL_SANDBOXED even with referee_evaluated=True
            runc_ev = {**self_ev, "execution_kind": "REAL_DOCKER_CONTAINER", "docker_runtime": "runc", "referee_evaluated": True}
            with self.assertRaises(WorkerAuthorizationError):
                reg.submit_task_result(
                    task_id=t0["task_id"],
                    worker_id="w_gvisor",
                    lease_id=t0["lease_id"],
                    attempt_number=t0["attempt_number"],
                    idempotency_key="idem_runc",
                    state=RunLifecycleState.COMPLETED,
                    bundle_sha256=canonical_json_sha256(runc_ev),
                    score=0.91,
                    skill_score=0.82,
                    evidence_payload=runc_ev,
                    referee_evaluated=True,
                )

            # Case 4: Valid referee-evaluated gVisor submission succeeds and passes remote:// SHA verification
            ok_ev = {**self_ev, "referee_evaluated": True}
            ok_sha = canonical_json_sha256(ok_ev)
            done = reg.submit_task_result(
                task_id=t0["task_id"],
                worker_id="w_gvisor",
                lease_id=t0["lease_id"],
                attempt_number=t0["attempt_number"],
                idempotency_key="idem_ok",
                state=RunLifecycleState.COMPLETED,
                bundle_sha256=ok_sha,
                score=0.91,
                skill_score=0.82,
                evidence_payload={**ok_ev, "expected_sha256": ok_sha},
                referee_evaluated=True,
            )
            self.assertEqual(done["state"], RunLifecycleState.COMPLETED.value)
            ver = reg.store.verify_evidence_bundle(done["bundle_id"])
            self.assertTrue(ver["passed"], msg=str(ver))

            # Tampering stored remote:// payload breaks content hash verification
            with reg.store._connect(immediate=True) as conn:
                conn.execute(
                    "UPDATE evidence_bundles SET payload_json = ? WHERE bundle_id = ?",
                    (json.dumps({**ok_ev, "score": 0.999}), done["bundle_id"]),
                )
            tampered_ver = reg.store.verify_evidence_bundle(done["bundle_id"])
            self.assertFalse(tampered_ver["passed"])

            # Case 5: Expired lease cannot submit result
            t1 = reg.lease_next_task(worker_id="w_gvisor", campaign_id="cmp_official_sec", officiality="OFFICIAL_SANDBOXED")
            past = (datetime.now(timezone.utc) - timedelta(seconds=120)).isoformat()
            with reg.store._connect(immediate=True) as conn:
                conn.execute("UPDATE cluster_tasks SET lease_expires_utc = ? WHERE task_id = ?", (past, t1["task_id"]))
            with self.assertRaises(DuplicateSubmissionError):
                reg.submit_task_result(
                    task_id=t1["task_id"],
                    worker_id="w_gvisor",
                    lease_id=t1["lease_id"],
                    attempt_number=t1["attempt_number"],
                    idempotency_key="idem_expired",
                    state=RunLifecycleState.FAILED,
                    bundle_sha256=canonical_json_sha256({"error": "late"}),
                    error_class=FailureClass.TIMEOUT.value,
                    evidence_payload={"error": "late"},
                )

    def test_contingency_reserve_reap_caps_at_17_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "reap_cap.sqlite"
            reg = ClusterTaskRegistry(db)
            reg.enqueue_stage_tasks(
                campaign_id="cmp_cap_17",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
                stage="stage_a_screening",
                datasets=[
                    {
                        "dataset_id": f"ds_cap_{i}",
                        "task_type": "binary",
                        "primary_metric": "roc_auc",
                        "split_kind": "iid",
                        "tier": "small",
                    }
                    for i in range(20)
                ],
                seeds=[101],
                entrants=[{"entrant_id": "amde_v7_1_automl", "container_image_spec": "local_cap"}],
            )
            for wi in range(20):
                reg.register_worker(
                    worker_id=f"w{wi}",
                    provider="local_docker",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.RUNC_TIER1_ONLY,
                    official_auth=OfficialExecutionAuth.NON_OFFICIAL_ONLY,
                )
            for idx in range(20):
                t = reg.lease_next_task(worker_id=f"w{idx}", campaign_id="cmp_cap_17", officiality="DEMO_NON_OFFICIAL")
                self.assertIsNotNone(t)
            past = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
            with reg.store._connect(immediate=True) as conn:
                conn.execute("UPDATE cluster_tasks SET lease_expires_utc = ? WHERE campaign_id = 'cmp_cap_17'", (past,))

            reaped = reg.reap_expired_leases(now_utc=datetime.now(timezone.utc).isoformat())
            requeued = [r for r in reaped["reaped"] if r["action"] == "REQUEUED_CONTINGENCY"]
            cancelled = [r for r in reaped["reaped"] if r["action"] == "TERMINAL_FAILED"]
            self.assertEqual(len(requeued), 17)
            self.assertEqual(len(cancelled), 3)

    def test_invalid_prediction_shapes_nan_and_probabilities_fail_without_clipping(self) -> None:
        y_train = np.array([0, 1, 0, 1, 0, 1])
        y_true = np.array([0, 1, 0, 1])

        bad_shape = evaluate_gc2_predictions(task_type="binary", y_true=y_true, y_pred=np.array([0, 1]), y_train=y_train)
        self.assertEqual(bad_shape["status"], "invalid_artifact")
        self.assertEqual(bad_shape["failure_class"], "INVALID_ARTIFACT")

        bad_nan = evaluate_gc2_predictions(
            task_type="regression",
            y_true=np.array([1.0, 2.0, 3.0, 4.0]),
            y_pred=np.array([1.0, float("nan"), 3.0, 4.0]),
            y_train=np.array([1.0, 2.0, 3.0, 4.0]),
            primary_metric="rmse",
        )
        self.assertEqual(bad_nan["status"], "invalid_artifact")

        bad_proba_range = evaluate_gc2_predictions(
            task_type="binary",
            y_true=y_true,
            y_pred=np.array([0, 1, 0, 1]),
            y_proba=np.array([0.1, 1.2, 0.2, 0.8]),
            y_train=y_train,
        )
        self.assertEqual(bad_proba_range["status"], "invalid_artifact")

        # Referee score recomputation rejects artifact checksum tampering
        with tempfile.TemporaryDirectory() as tmp:
            art = {
                "task_id": "t_tamper",
                "campaign_id": "cmp",
                "officiality": "DEMO_NON_OFFICIAL",
                "stage": "stage_a_screening",
                "entrant_id": "amde_v7_1_automl",
                "dataset_id": "oml_kr_vs_kp",
                "task_type": "binary",
                "primary_metric": "roc_auc",
                "seed": 101,
                "attempt_number": 1,
                "worker_id": "w1",
                "execution_kind": "REAL_LOCAL_ADAPTER",
                "status": "ok",
                "y_test_pred": [0, 1, 0, 1],
                "y_test_proba": [[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]],
                "prediction_artifact_sha256": "0" * 64,
            }
            with self.assertRaises(ValueError):
                referee_score_prediction_artifact(art, y_test=y_true, y_train=y_train, repo_root=Path(tmp))

    def test_stage_b_missing_datasets_synthetic_invalidated_and_inconclusive_verdict(self) -> None:
        # Missing Stage B datasets (20/30) must return INCOMPLETE, never VERIFIED_WINNER
        partial_b = []
        for ds_id in FROZEN_STAGE_B_DATASET_IDS[:20]:
            for s in (303, 404):
                partial_b.append({"entrant_id": "a", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.95})
                partial_b.append({"entrant_id": "b", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": 0.65})
        res_partial = compute_gc2_leaderboards_and_verdict(partial_b, bootstrap_reps=200)
        self.assertEqual(res_partial["verdict"], GC2Verdict.INCOMPLETE.value)

        # Synthetic telemetry anywhere returns INVALIDATED
        syn_recs = partial_b + [
            {"entrant_id": "a", "dataset_id": FROZEN_STAGE_B_DATASET_IDS[0], "stage": "stage_b_confirmatory", "task_type": "binary", "seed": 505, "status": "ok", "score": 0.95, "execution_kind": "SYNTHETIC_CONNECTIVITY_PING"}
        ]
        res_syn = compute_gc2_leaderboards_and_verdict(syn_recs, bootstrap_reps=200)
        self.assertEqual(res_syn["verdict"], GC2Verdict.INVALIDATED.value)

        # Overlapping difference around 0/ROPE over 30/30 datasets returns INCONCLUSIVE
        inc_recs = []
        for idx, ds_id in enumerate(FROZEN_STAGE_B_DATASET_IDS):
            for s in (303, 404):
                a_sc = 0.86 if idx % 2 == 0 else 0.78
                b_sc = 0.80 if idx % 2 == 0 else 0.83
                inc_recs.append({"entrant_id": "a", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": a_sc})
                inc_recs.append({"entrant_id": "b", "dataset_id": ds_id, "stage": "stage_b_confirmatory", "task_type": "binary", "seed": s, "status": "ok", "score": b_sc})
        res_inc = compute_gc2_leaderboards_and_verdict(inc_recs, bootstrap_reps=300)
        self.assertEqual(res_inc["verdict"], GC2Verdict.INCONCLUSIVE.value)

    def test_tabicl_disqualification_truth_and_gha_dispatch_parity(self) -> None:
        reg = json.loads((GC2_DOCS / "competitor_registry_draft.json").read_text(encoding="utf-8"))
        qual = json.loads((GC2_DOCS / "adapter_qualification_report.json").read_text(encoding="utf-8"))
        img = json.loads((ROOT / "docker" / "gc2" / "image_manifest.json").read_text(encoding="utf-8"))

        tabicl_reg = next(e for e in reg["entrants"] if e["entrant_id"] == "tabicl_v2")
        self.assertEqual(tabicl_reg["eligibility_status"], "INELIGIBLE")
        self.assertFalse(tabicl_reg["offline_feasible"])

        tabicl_q = next(q for q in qual["entrants"] if q["entrant_id"] == "tabicl_v2")
        self.assertFalse(tabicl_q["qualified"])
        self.assertTrue(tabicl_q["excluded_from_predictive_comparisons"])

        tabicl_img = next(i for i in img["images"] if i["entrant_id"] == "tabicl_v2")
        self.assertFalse(tabicl_img["predictive_qualified"])
        self.assertFalse(tabicl_img["container_smoke_passed"])

        # GHA dispatch CLI inputs must include officiality, shard_id, and max_tasks
        adapter = GitHubActionsWorkerAdapter(repo="lntangu/AMDE-Autonomous-ML-Discovery-Engine")
        adapter.gh_bin = "/usr/bin/gh"
        captured: list[list[str]] = []

        def _fake_gh(cmd, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(list(cmd))
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="dispatched", stderr="")

        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GC2_PROTECTED_REF"):
                adapter.dispatch(
                    campaign_id="cmp_1",
                    officiality="DEMO_NON_OFFICIAL",
                    control_plane_url="https://example.workers.dev",
                    shard_id=2,
                    max_tasks=6,
                )

        with mock.patch.dict("os.environ", {"GC2_PROTECTED_REF": "refs/heads/release-amde-automl"}):
            with mock.patch("amde.arena.gc2.providers.subprocess.run", side_effect=_fake_gh):
                out = adapter.dispatch(
                    campaign_id="cmp_1",
                    officiality="DEMO_NON_OFFICIAL",
                    control_plane_url="https://example.workers.dev",
                    shard_id=2,
                    max_tasks=6,
                )
            self.assertTrue(out["dispatched"])
            self.assertEqual(out["ref"], "release-amde-automl")
            ref_index = captured[0].index("--ref")
            self.assertEqual(captured[0][ref_index + 1], "release-amde-automl")
            cmd_str = " ".join(captured[0])
            self.assertIn("officiality=DEMO_NON_OFFICIAL", cmd_str)
            self.assertIn("shard_id=2", cmd_str)
            self.assertIn("max_tasks=6", cmd_str)
            with self.assertRaisesRegex(ValueError, "does not match configured protected ref"):
                adapter.dispatch(
                    ref="research/amde-global-championship-ii",
                    campaign_id="cmp_1",
                    officiality="DEMO_NON_OFFICIAL",
                    control_plane_url="https://example.workers.dev",
                    shard_id=2,
                    max_tasks=6,
                )

    def test_worker_takeover_fenced_heartbeat_image_digest_and_officiality_conflict(self) -> None:
        from amde.arena.gc2.cluster import FederatedWorkerClient

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "contracts.sqlite"
            reg = ClusterTaskRegistry(db)
            reg.register_worker(
                worker_id="w_locked",
                provider="local_docker",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.RUNC_TIER1_ONLY,
                official_auth=OfficialExecutionAuth.NON_OFFICIAL_ONLY,
            )
            # RT-02: conflicting re-registration of existing worker_id must raise WorkerAuthorizationError
            with self.assertRaises(WorkerAuthorizationError):
                reg.register_worker(
                    worker_id="w_locked",
                    provider="github_actions",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                    official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                )

            # 003: OFFICIAL_SANDBOXED enqueue without canonical sha256 approved_image_digest must fail closed
            with self.assertRaises(ValueError):
                reg.enqueue_stage_tasks(
                    campaign_id="cmp_no_digest",
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    stage="stage_a_screening",
                    datasets=[{"dataset_id": "oml_kr_vs_kp", "task_type": "binary", "category": "iid_classification", "tier": "small"}],
                    seeds=[101],
                    entrants=[{"entrant_id": "flaml_automl"}],
                )

            # RT-13: mixing OFFICIAL_SANDBOXED into an existing DEMO_NON_OFFICIAL campaign must fail
            good_digest = "sha256:" + "d" * 64
            reg.enqueue_stage_tasks(
                campaign_id="cmp_demo_only",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
                stage="stage_a_screening",
                datasets=[{"dataset_id": "oml_kr_vs_kp", "task_type": "binary", "category": "iid_classification", "tier": "small"}],
                seeds=[101],
                entrants=[{"entrant_id": "amde_v7_1_automl", "approved_image_digest": good_digest}],
            )
            with self.assertRaises(ValueError):
                reg.enqueue_stage_tasks(
                    campaign_id="cmp_demo_only",
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
                    stage="stage_a_screening",
                    datasets=[{"dataset_id": "oml_diabetes", "task_type": "binary", "category": "iid_classification", "tier": "small"}],
                    seeds=[101],
                    entrants=[{"entrant_id": "amde_v7_1_automl", "approved_image_digest": good_digest}],
                )

            # 004: Fenced active_leases heartbeat refuses stale attempt/lease_id and never revives expired lease
            leased = reg.lease_next_task(worker_id="w_locked", campaign_id="cmp_demo_only", officiality="DEMO_NON_OFFICIAL")
            assert leased is not None
            self.assertEqual(leased["approved_image_digest"], good_digest)

            wrong_hb = reg.heartbeat_worker(
                worker_id="w_locked",
                active_leases=[
                    {
                        "task_id": leased["task_id"],
                        "lease_id": "wrong_lease_id",
                        "attempt_number": int(leased["attempt_number"]),
                    }
                ],
            )
            self.assertEqual(wrong_hb["extended_leases"], 0)

            right_hb = reg.heartbeat_worker(
                worker_id="w_locked",
                active_leases=[
                    {
                        "task_id": leased["task_id"],
                        "lease_id": leased["lease_id"],
                        "attempt_number": int(leased["attempt_number"]),
                    }
                ],
            )
            self.assertEqual(right_hb["extended_leases"], 1)

            past = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
            with reg.store._connect(immediate=True) as conn:
                conn.execute("UPDATE cluster_tasks SET lease_expires_utc = ? WHERE task_id = ?", (past, leased["task_id"]))
            expired_hb = reg.heartbeat_worker(
                worker_id="w_locked",
                active_leases=[
                    {
                        "task_id": leased["task_id"],
                        "lease_id": leased["lease_id"],
                        "attempt_number": int(leased["attempt_number"]),
                    }
                ],
            )
            self.assertEqual(expired_hb["extended_leases"], 0)

            # Remote HTTP FederatedWorkerClient sends active_leases ONLY (never active_task_ids)
            sent_payloads: list[tuple[str, dict[str, Any]]] = []
            client = FederatedWorkerClient(
                worker_id="w_http",
                provider="github_actions",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                control_plane_url="https://example.workers.dev",
                control_token="tok_init",
            )

            def _capture_http(path: str, body: dict[str, Any]) -> dict[str, Any]:
                sent_payloads.append((path, dict(body)))
                return {"extended_leases": 1}

            with mock.patch.object(client, "_http_post", side_effect=_capture_http):
                client._active_leases["t_remote"] = {
                    "task_id": "t_remote",
                    "lease_id": "lease_r1",
                    "attempt_number": 1,
                    "campaign_id": "cmp_remote",
                }
                client.heartbeat(active_task_ids=["t_remote"])
            self.assertEqual(sent_payloads[0][0], "/api/v2/control/workers/heartbeat")
            self.assertNotIn("active_task_ids", sent_payloads[0][1])
            self.assertEqual(sent_payloads[0][1]["campaign_id"], "cmp_remote")
            self.assertEqual(
                sent_payloads[0][1]["active_leases"],
                [{"task_id": "t_remote", "lease_id": "lease_r1", "attempt_number": 1}],
            )

    def test_runtime_leakage_audit_flags_split_overlap_and_rulebook_covers_contamination(self) -> None:
        from amde.arena.gc2.runner import GC2CampaignRunner
        from amde.arena.gc2.store import ObservatoryStore

        X, y = make_classification(n_samples=60, n_features=6, n_informative=4, random_state=99)
        X_tr, y_tr = X[:40], y[:40]
        X_va, y_va = X[40:50], y[40:50]
        X_te, y_te = X[50:].copy(), y[50:].copy()
        # Inject exact train row+label leak into test split (RT-08)
        X_te[0] = X_tr[0]
        y_te[0] = y_tr[0]

        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "leak.sqlite")
            runner = GC2CampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=Path(tmp) / "ev_leak",
                campaign_id="cmp_leak_check",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
            )
            runner.register_campaign()
            res = runner.execute_attempt(
                stage=CampaignStage.SCREENING,
                entrant_id="amde_v7_1_automl",
                dataset_id="oml_kr_vs_kp",
                task_type="binary",
                seed=101,
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_va,
                y_val=y_va,
                X_test=X_te,
                y_test=y_te,
                primary_metric="roc_auc",
                time_budget_s=5.0,
            )
            self.assertEqual(res["state"], RunLifecycleState.FAILED.value)
            self.assertEqual(res["failure_class"], FailureClass.LEAKAGE_VIOLATION.value)
            self.assertFalse(res["leakage_audit_passed"])

        # RT-11: Rulebook must document public OpenML contamination & pretraining policy
        rulebook = (GC2_DOCS / "04_MASTER_RULEBOOK.md").read_text(encoding="utf-8")
        self.assertIn("Public OpenML Contamination", rulebook)
        self.assertIn("DISQUALIFIED", rulebook)
