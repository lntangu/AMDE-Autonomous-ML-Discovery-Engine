"""Unit tests for GC2 preflight fail-closed gating, campaign runner telemetry, and demo isolation (Step 6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sklearn.datasets import make_classification

from amde.arena.gc2.protocol import CampaignStage, DataOfficiality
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


if __name__ == "__main__":
    unittest.main()
