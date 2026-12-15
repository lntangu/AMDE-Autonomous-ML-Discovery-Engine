"""End-to-end integration test for One-Day dry-run rehearsal, store isolation, and fail-closed official gate."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.datasets import make_classification

from amde.arena.adapters.automl.base import AutoMLFitResult
from amde.arena.gc2.protocol import DataOfficiality
from amde.arena.gc2.store import ObservatoryStore


ROOT = Path(__file__).resolve().parents[2]


class GC2OneDayRehearsalE2ETests(unittest.TestCase):
    """Integration tests for SPEC.md §§3.1(6), 4(3), 5(3), and 7.2(6) (< 60s bounded)."""

    def test_one_day_rehearsal_e2e_demo_isolation_and_official_fail_closed(self) -> None:
        from amde.arena.gc2.one_day_runner import OneDayCampaignRunner

        t_start = time.monotonic()
        X, y = make_classification(n_samples=90, n_features=8, random_state=17)

        def _ds_meta(prefix: str, n: int, category_cycle: tuple[str, ...]) -> list[dict[str, object]]:
            out = []
            for i in range(n):
                out.append(
                    {
                        "dataset_id": f"{prefix}_{i}",
                        "external_id": f"ext:{prefix}:{i}",
                        "openml_data_id": 900000 + (0 if prefix == "p1" else 1000) + i,
                        "dataset_family_key": f"fam_{prefix}_{i}",
                        "task_type": "binary",
                        "category": category_cycle[i % len(category_cycle)],
                        "budget_tier": ("small", "medium", "large")[i % 3],
                        "primary_metric": "roc_auc",
                    }
                )
            return out

        cats = (
            "iid_classification",
            "temporal_generalization",
            "grouped_generalization",
            "distribution_shift",
        )
        phase1_ds = _ds_meta("p1", 6, cats)
        phase2_ds = _ds_meta("p2", 12, cats)

        def _dataset_loader(ds_meta, seed: int) -> dict[str, object]:
            return {
                "X_train": X[:50],
                "y_train": y[:50],
                "X_val": X[50:70],
                "y_val": y[50:70],
                "X_test": X[70:],
                "y_test": y[70:],
                "split_kind": ds_meta.get("category", "iid_classification"),
            }

        def _fake_adapter_factory(entrant_id: str):
            class _FastAdapter:
                def run_task(self, *, X_train, y_train, X_val, y_val, X_test, task_type, seed, time_budget_s, **kwargs):
                    n_test = len(X_test)
                    p_pos = {"alpha": 0.94, "beta": 0.68, "gamma": 0.42}.get(entrant_id, 0.55)
                    y_true_proxy = y[70:]
                    proba = np.zeros((n_test, 2), dtype=float)
                    for idx, lbl in enumerate(y_true_proxy):
                        score = p_pos if int(lbl) == 1 else (1.0 - p_pos)
                        proba[idx, 1] = score
                        proba[idx, 0] = 1.0 - score
                    pred = (proba[:, 1] >= 0.5).astype(int)
                    return AutoMLFitResult(
                        entrant_id=entrant_id,
                        status="ok",
                        y_test_pred=pred,
                        y_test_proba=proba,
                        train_time_s=0.05,
                        inference_time_s=0.01,
                        peak_rss_mb=32.0,
                        metadata={"synthetic": True},
                    )

            return _FastAdapter()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "one_day_rehearsal.db"
            ev_root = tmp_path / "evidence"
            store = ObservatoryStore(db_path)

            # 1. Fail-closed check for OFFICIAL_SANDBOXED when preflight is blocked
            official_runner = OneDayCampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=ev_root,
                campaign_id="one_day_official_blocked",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED.value,
            )
            with self.assertRaises(RuntimeError):
                official_runner.run_campaign(
                    entrants=("alpha", "beta"),
                    stage_a_datasets=phase1_ds,
                    stage_b_datasets=phase2_ds,
                    dataset_loader=_dataset_loader,
                    fidelities=("low", "high"),
                    low_calibration_datasets=2,
                    run_stage_c=False,
                    run_stage_d=False,
                )

            # 2. Full DEMO_NON_OFFICIAL rehearsal run
            demo_runner = OneDayCampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=ev_root,
                campaign_id="one_day_demo_rehearsal",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL.value,
                min_confirmation_datasets=12,
            )
            with mock.patch("amde.arena.gc2.one_day_runner.build_gc2_adapter", side_effect=_fake_adapter_factory):
                summary = demo_runner.run_campaign(
                    entrants=("alpha", "beta"),
                    stage_a_datasets=phase1_ds,
                    stage_b_datasets=phase2_ds,
                    dataset_loader=_dataset_loader,
                    fidelities=("low", "high"),
                    low_calibration_datasets=2,
                    time_budget_override_s={"low": 1.0, "high": 2.0},
                    run_stage_c=True,
                    run_stage_d=True,
                )

            self.assertEqual(summary["officiality"], DataOfficiality.DEMO_NON_OFFICIAL.value)
            self.assertTrue(summary["policy_frozen"])
            self.assertIn(summary["verdict"], {"CERTIFIED_WINNER", "VERIFIED_TIE", "INCONCLUSIVE"})
            self.assertTrue(summary["event_chain_valid"])
            self.assertTrue(store.verify_event_chain()["valid"])

            # Rehearsal runs must remain strictly isolated from official queries
            self.assertEqual(store.list_runs(include_demo=False)["total"], 0)
            self.assertEqual(store.list_evidence_bundles(include_demo=False), [])

            demo_runs = store.list_runs(include_demo=True)["runs"]
            self.assertGreater(len(demo_runs), 0)
            for run in demo_runs:
                self.assertIn(run.get("fidelity"), {"low", "medium", "high"})

            bundles = store.list_evidence_bundles(include_demo=True)
            self.assertGreater(len(bundles), 0)
            for b in bundles[:10]:
                ver = store.verify_evidence_bundle(b["bundle_id"], include_demo=True)
                self.assertIsNotNone(ver)
                self.assertTrue(ver["passed"], msg=f"Bundle verification failed: {ver}")

            completed_recs = [r for r in summary["records"] if r.get("state") == "COMPLETED"]
            self.assertGreater(len(completed_recs), 0)
            for rec in completed_recs[:5]:
                ver = store.verify_evidence_bundle(rec["bundle_id"], include_demo=True)
                self.assertIsNotNone(ver)
                self.assertTrue(ver["passed"], msg=f"Bundle verification failed: {ver}")

        self.assertLess(time.monotonic() - t_start, 60.0)

    def test_official_campaign_rejects_frozen_cohort_overrides_before_registration(self) -> None:
        from amde.arena.gc2.one_day_runner import ExecutionMode, OneDayCampaignRunner

        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "official.db")
            runner = OneDayCampaignRunner(
                repo_root=ROOT,
                store=store,
                evidence_root=Path(tmp) / "evidence",
                mode=ExecutionMode.OFFICIAL_SANDBOXED,
            )
            # Isolate the input binding assertion from the intentionally blocked host preflight.
            with mock.patch.object(runner, "_assert_mode_authorized"):
                with self.assertRaisesRegex(ValueError, "exact frozen set of 10 Main Track entrants"):
                    runner.run_campaign(
                        entrants=["a", "b"],
                        stage_a_datasets=[{"dataset_id": "stage-a"}],
                        stage_b_datasets=[{"dataset_id": "stage-b"}],
                    )
            self.assertEqual(store.list_campaigns(include_demo=True), [])

    def test_observatory_reports_one_day_campaign_version_and_remains_read_only(self) -> None:
        from fastapi.testclient import TestClient

        from amde.arena.gc2.api import create_observatory_app

        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "one_day_observatory.db")
            store.upsert_campaign(
                campaign_id="demo_one_day_version",
                protocol_version="2.1.0-one-day",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                status="NON_OFFICIAL_REHEARSAL",
                max_budget=1367,
                scheduled_budget=1350,
                contingency_reserve=17,
                spec={"protocol_version": "2.1.0-one-day", "execution_mode": "DEMO_NON_OFFICIAL"},
                created_utc="2026-12-15T00:00:00Z",
            )
            client = TestClient(create_observatory_app(store, include_demo=True, repo_root=ROOT))
            health = client.get("/api/v2/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["protocol_version"], "2.1.0-one-day")
            self.assertEqual(health.json()["read_only"], True)
            self.assertIn("default-src 'self'", health.headers["content-security-policy"])
            overview = client.get("/api/v2/overview")
            self.assertEqual(overview.json()["protocol_version"], "2.1.0-one-day")
            self.assertEqual(overview.json()["officiality"], DataOfficiality.DEMO_NON_OFFICIAL.value)
            self.assertEqual(client.get("/api/v2/governance").json()["protocol_version"], "2.1.0-one-day")
            self.assertEqual(client.post("/api/v2/overview").status_code, 405)


if __name__ == "__main__":
    unittest.main()
