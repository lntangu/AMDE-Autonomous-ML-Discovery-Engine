"""Unit and contract tests for GC2 federated compute cluster, scheduler, and providers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from amde.arena.artifacts.hashing import canonical_json_sha256
from amde.arena.gc2.cluster import (
    BudgetExhaustedError,
    ClusterTaskRegistry,
    DuplicateSubmissionError,
    FederatedWorkerClient,
    OfficialExecutionAuth,
    ProviderAuthState,
    RuntimeQualificationState,
    WorkerAuthorizationError,
    compute_adaptive_concurrency,
    compute_deterministic_shard,
)
from amde.arena.gc2.protocol import (
    MAX_CAMPAIGN_EXECUTIONS,
    CampaignStage,
    DataOfficiality,
    RunLifecycleState,
)
from amde.arena.gc2.providers import KaggleBatchWorkerAdapter, probe_all_providers
from amde.arena.gc2.store import ObservatoryStore

try:
    from fastapi.testclient import TestClient

    from amde.arena.gc2.api import create_observatory_app
except ImportError:  # pragma: no cover - optional [observatory] extra
    TestClient = None  # type: ignore[assignment]
    create_observatory_app = None  # type: ignore[assignment]


def _make_datasets(n: int = 3) -> list[dict[str, Any]]:
    return [
        {"dataset_id": f"ds_{i}", "name": f"Dataset {i}", "task_type": "binary", "category": "iid_classification", "tier": "medium"}
        for i in range(n)
    ]


def _make_entrants(n: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "entrant_id": f"entrant_{i}",
            "name": f"Entrant {i}",
            "track": "main_complete_automl",
            "approved_image_digest": "sha256:" + f"{i + 1:064x}",
        }
        for i in range(n)
    ]


class GC2ClusterAndProvidersTests(unittest.TestCase):
    def test_deterministic_sharding_and_adaptive_concurrency(self) -> None:
        s1 = compute_deterministic_shard("cmp1", "STAGE_A", "ds_0", 101, 4)
        s2 = compute_deterministic_shard("cmp1", "STAGE_A", "ds_0", 101, 4)
        self.assertEqual(s1, s2)
        self.assertGreaterEqual(s1, 0)
        self.assertLess(s1, 4)
        self.assertEqual(compute_adaptive_concurrency(vcpu_count=4, available_ram_gb=8.0, tier="medium"), 1)
        base = compute_adaptive_concurrency(vcpu_count=16, available_ram_gb=32.0, tier="medium", recent_oom_rate=0.0)
        self.assertEqual(base, 4)
        self.assertEqual(
            compute_adaptive_concurrency(vcpu_count=16, available_ram_gb=32.0, tier="medium", recent_oom_rate=0.25),
            2,
        )

    def test_worker_authorization_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = ClusterTaskRegistry(Path(td) / "cluster.db")
            with self.assertRaises(WorkerAuthorizationError):
                reg.register_worker(
                    worker_id="bad_kaggle",
                    provider="kaggle_batch",
                    auth_state=ProviderAuthState.AUTHENTICATED,
                    runtime_qualification=RuntimeQualificationState.NON_DOCKER_BATCH,
                    official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
                )

            reg.register_worker(
                worker_id="kaggle_demo_only",
                provider="kaggle_batch",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.NON_DOCKER_BATCH,
                official_auth=OfficialExecutionAuth.NON_OFFICIAL_ONLY,
            )
            reg.enqueue_stage_tasks(
                campaign_id="cmp_official",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED,
                stage=CampaignStage.SCREENING,
                datasets=_make_datasets(1),
                seeds=[101],
                entrants=_make_entrants(1),
                num_shards=2,
            )
            with self.assertRaises(WorkerAuthorizationError):
                reg.lease_next_task(worker_id="kaggle_demo_only", campaign_id="cmp_official")

    def test_lease_heartbeat_timeout_reap_idempotency_and_duplicate_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = ClusterTaskRegistry(Path(td) / "cluster.db")
            reg.register_worker(
                worker_id="w_gvisor_1",
                provider="github_actions",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.QUALIFIED_GVISOR_SANDBOXED,
                official_auth=OfficialExecutionAuth.OFFICIAL_AUTHORIZED,
            )
            enq = reg.enqueue_stage_tasks(
                campaign_id="cmp_1",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                stage=CampaignStage.SCREENING,
                datasets=_make_datasets(2),
                seeds=[101],
                entrants=_make_entrants(1),
                num_shards=2,
            )
            self.assertEqual(enq["inserted"], 2)

            t1 = reg.lease_next_task(worker_id="w_gvisor_1", campaign_id="cmp_1", lease_ttl_s=10.0)
            self.assertIsNotNone(t1)
            assert t1 is not None
            hb = reg.heartbeat_worker(worker_id="w_gvisor_1", active_task_ids=[t1["task_id"]], lease_extend_s=60.0)
            self.assertEqual(hb["extended_leases"], 1)

            reaped = reg.reap_expired_leases(now_utc="2099-01-01T00:00:00Z", allow_contingency_retry=True)
            self.assertEqual(reaped["reaped_count"], 1)
            self.assertEqual(reaped["reaped"][0]["action"], "REQUEUED_CONTINGENCY")

            t1_retry = reg.lease_next_task(worker_id="w_gvisor_1", campaign_id="cmp_1", lease_ttl_s=60.0)
            self.assertIsNotNone(t1_retry)
            assert t1_retry is not None
            self.assertEqual(t1_retry["task_id"], t1["task_id"])
            self.assertEqual(int(t1_retry["attempt_number"]), 2)

            payload = {"ok": True, "task_id": t1_retry["task_id"], "attempt": 2}
            digest = canonical_json_sha256(payload)
            res = reg.submit_task_result(
                task_id=t1_retry["task_id"],
                worker_id="w_gvisor_1",
                lease_id=t1_retry["lease_id"],
                attempt_number=t1_retry["attempt_number"],
                idempotency_key="idem_unique_1",
                state=RunLifecycleState.COMPLETED,
                bundle_sha256=digest,
                score=0.91,
                evidence_payload={**payload, "expected_sha256": digest},
            )
            self.assertFalse(res["idempotent_replay"])
            self.assertEqual(res["state"], "COMPLETED")

            replay = reg.submit_task_result(
                task_id=t1_retry["task_id"],
                worker_id="w_gvisor_1",
                lease_id=t1_retry["lease_id"],
                attempt_number=t1_retry["attempt_number"],
                idempotency_key="idem_unique_1",
                state=RunLifecycleState.COMPLETED,
                bundle_sha256=digest,
                score=0.91,
                evidence_payload={**payload, "expected_sha256": digest},
            )
            self.assertTrue(replay["idempotent_replay"])

            with self.assertRaises(DuplicateSubmissionError):
                reg.submit_task_result(
                    task_id=t1_retry["task_id"],
                    worker_id="w_gvisor_1",
                    lease_id=t1_retry["lease_id"],
                    attempt_number=t1_retry["attempt_number"],
                    idempotency_key="idem_unique_1",
                    state=RunLifecycleState.COMPLETED,
                    bundle_sha256=digest,
                    score=0.55,
                )

            with self.assertRaises(DuplicateSubmissionError):
                reg.submit_task_result(
                    task_id=t1_retry["task_id"],
                    worker_id="w_gvisor_1",
                    lease_id=t1_retry["lease_id"],
                    attempt_number=t1_retry["attempt_number"],
                    idempotency_key="idem_unique_2",
                    state=RunLifecycleState.COMPLETED,
                    bundle_sha256=digest,
                    score=0.91,
                )

    def test_global_1367_budget_cap_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            reg = ClusterTaskRegistry(Path(td) / "budget.db")
            with self.assertRaises(BudgetExhaustedError):
                reg.enqueue_stage_tasks(
                    campaign_id="cmp_over_budget",
                    officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                    stage=CampaignStage.SCREENING,
                    datasets=_make_datasets(25),
                    seeds=[1, 2, 3],
                    entrants=_make_entrants(20),
                    max_total_executions=MAX_CAMPAIGN_EXECUTIONS,
                )

    def test_local_federated_client_and_kaggle_bundle_non_official(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            store = ObservatoryStore(tmp_path / "local_cluster.db")
            ClusterTaskRegistry(store).enqueue_stage_tasks(
                campaign_id="cmp_local",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                stage=CampaignStage.SCREENING,
                datasets=_make_datasets(1),
                seeds=[101],
                entrants=_make_entrants(1),
                num_shards=2,
            )

            k = KaggleBatchWorkerAdapter(username="lntangu")
            with self.assertRaises(PermissionError):
                k.build_kernel_bundle(
                    tmp_path / "k_off",
                    username="lntangu",
                    slug="off",
                    task={
                        "task_id": "t_off",
                        "officiality": "OFFICIAL_SANDBOXED",
                        "entrant_id": "amde",
                        "dataset_id": "ds_0",
                        "seed": 101,
                    },
                )
            bundle_dir = k.build_kernel_bundle(
                tmp_path / "k_demo",
                username="lntangu",
                slug="demo",
                task={
                    "task_id": "t_demo",
                    "officiality": "DEMO_NON_OFFICIAL",
                    "entrant_id": "amde",
                    "dataset_id": "ds_0",
                    "seed": 101,
                },
            )
            meta = json.loads((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["enable_internet"], "false")
            probed = probe_all_providers()
            by_name = {p["provider"]: p for p in probed["providers"]}
            self.assertIn("auth_state", by_name["kaggle"])
            self.assertEqual(by_name["kaggle"]["official_execution_auth"], OfficialExecutionAuth.NON_OFFICIAL_ONLY.value)
            self.assertEqual(by_name["google_colab"]["official_execution_auth"], OfficialExecutionAuth.DENIED.value)

            w_client = FederatedWorkerClient(
                worker_id="w_local_client",
                provider="local_wsl2",
                auth_state=ProviderAuthState.AUTHENTICATED,
                runtime_qualification=RuntimeQualificationState.RUNC_TIER1_ONLY,
                official_auth=OfficialExecutionAuth.NON_OFFICIAL_ONLY,
                registry=ClusterTaskRegistry(store),
            )

            def _exec(task: dict[str, Any]) -> dict[str, Any]:
                payload = {"task_id": task["task_id"], "worker": "w_local_client"}
                sha = canonical_json_sha256(payload)
                return {
                    "state": "COMPLETED",
                    "score": 0.9,
                    "bundle_sha256": sha,
                    "evidence_payload": {**payload, "expected_sha256": sha},
                }

            drained = w_client.run_until_empty(executor=_exec, campaign_id="cmp_local", max_tasks=4, heartbeat_interval_s=0.05)
            self.assertEqual(len(drained), 1)

    @unittest.skipIf(TestClient is None or create_observatory_app is None, "fastapi/observatory extra not installed")
    def test_http_control_plane_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            store = ObservatoryStore(tmp_path / "api_cluster.db")
            app = create_observatory_app(store, include_demo=True, control_token="secret-test-token")
            ClusterTaskRegistry(store).enqueue_stage_tasks(
                campaign_id="cmp_http",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                stage=CampaignStage.SCREENING,
                datasets=_make_datasets(2),
                seeds=[101],
                entrants=_make_entrants(1),
                num_shards=2,
            )
            client = TestClient(app)

            r401 = client.post("/api/v2/control/workers/register", json={"worker_id": "x"})
            self.assertEqual(r401.status_code, 401)

            headers = {"Authorization": "Bearer secret-test-token"}
            r_reg = client.post(
                "/api/v2/control/workers/register",
                headers=headers,
                json={
                    "worker_id": "w_http_1",
                    "provider": "github_actions",
                    "auth_state": "AUTHENTICATED",
                    "runtime_qualification": "RUNC_TIER1_ONLY",
                    "official_auth": "NON_OFFICIAL_ONLY",
                },
            )
            self.assertEqual(r_reg.status_code, 200)

            r_lease = client.post(
                "/api/v2/control/tasks/lease",
                headers=headers,
                json={"worker_id": "w_http_1", "campaign_id": "cmp_http"},
            )
            self.assertEqual(r_lease.status_code, 200)
            task = r_lease.json()["task"]
            self.assertIsNotNone(task)

            ev = {"task_id": task["task_id"], "demo": True}
            digest = canonical_json_sha256(ev)
            res_body = {
                "task_id": task["task_id"],
                "worker_id": "w_http_1",
                "lease_id": task["lease_id"],
                "attempt_number": task["attempt_number"],
                "idempotency_key": "http_idem_1",
                "state": "COMPLETED",
                "bundle_sha256": digest,
                "score": 0.88,
                "evidence_payload": {**ev, "expected_sha256": digest},
            }
            self.assertEqual(client.post("/api/v2/control/tasks/result", headers=headers, json=res_body).status_code, 200)
            self.assertEqual(
                client.post("/api/v2/control/tasks/result", headers=headers, json={**res_body, "idempotency_key": "http_idem_2"}).status_code,
                409,
            )

            st = client.get("/api/v2/cluster/status?campaign_id=cmp_http")
            self.assertEqual(st.status_code, 200)
            data = st.json()
            self.assertEqual(data["task_counts"]["COMPLETED"], 1)
            self.assertEqual(len(data["workers"]), 1)

    def test_staged_payload_includes_native_runtime(self) -> None:
        from amde.arena.gc2.runner import stage_minimal_runtime_payload

        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "payload"
            stage_minimal_runtime_payload(repo_root, pdir, include_qualify_harness=True)
            self.assertTrue((pdir / "src" / "amde" / "_native_runtime.py").is_file())
