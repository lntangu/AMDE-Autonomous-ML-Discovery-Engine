"""Security, reliability, hash-chain, state-machine, and isolation tests for GC2 store."""

from __future__ import annotations

import contextlib
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from amde.arena.gc2.protocol import DataOfficiality, RunLifecycleState
from amde.arena.gc2.store import ObservatoryStore, scrub_secrets


class GC2SecurityReliabilityStoreTests(unittest.TestCase):
    """Unit tests for secret/path scrubbing, WAL chain verification, and demo isolation."""

    def test_scrub_secrets_redacts_tokens_and_local_paths(self) -> None:
        payload = {
            "GITHUB_TOKEN": "ghp_1234567890abcdef",
            "msg": r"Crash at C:\Users\Admin\secret_dir\run.py and D:\builds\foo with sk-secret1234567890abcd and /home/alice/key /tmp/work",
            "nested": [{"CLOUDFLARE_API_TOKEN": "cf_xyz"}],
        }
        clean = scrub_secrets(payload)
        self.assertEqual(clean["GITHUB_TOKEN"], "[REDACTED]")
        self.assertEqual(clean["nested"][0]["CLOUDFLARE_API_TOKEN"], "[REDACTED]")
        self.assertNotIn("ghp_", clean["msg"])
        self.assertNotIn("sk-secret", clean["msg"])
        self.assertNotIn("C:\\Users\\Admin", clean["msg"])
        self.assertNotIn("D:\\builds", clean["msg"])
        self.assertNotIn("/home/alice", clean["msg"])
        self.assertNotIn("/tmp/work", clean["msg"])

    def test_state_transitions_idempotency_hash_chain_and_demo_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "obs.db"
            store = ObservatoryStore(db)
            store.upsert_campaign(
                campaign_id="c1",
                protocol_version="2.0.0",
                officiality=DataOfficiality.DEMO_NON_OFFICIAL,
                status="ACTIVE",
                max_budget=1367,
                scheduled_budget=1350,
                contingency_reserve=17,
                spec={"note": "demo"},
                created_utc="2026-12-14T10:00:00Z",
            )

            base_run = {
                "run_id": "r1",
                "campaign_id": "c1",
                "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "cc18_credit_g",
                "task_type": "binary",
                "split_kind": "iid",
                "seed": 101,
                "attempt_number": 1,
                "state": RunLifecycleState.QUEUED.value,
                "execution_stage_label": "QUEUED",
                "worker_id": "w1",
                "updated_utc": "2026-12-14T10:00:01Z",
            }
            store.upsert_run(base_run)
            store.upsert_run({**base_run, "state": RunLifecycleState.INITIALIZING.value, "updated_utc": "2026-12-14T10:00:02Z"})
            store.upsert_run({**base_run, "state": RunLifecycleState.RUNNING.value, "updated_utc": "2026-12-14T10:00:03Z"})
            store.upsert_run({**base_run, "state": RunLifecycleState.EVALUATING.value, "updated_utc": "2026-12-14T10:00:04Z"})
            store.upsert_run({**base_run, "state": RunLifecycleState.COMPLETED.value, "score": 0.88, "updated_utc": "2026-12-14T10:00:05Z"})

            # Terminal state cannot transition back to RUNNING
            with self.assertRaisesRegex(ValueError, "Illegal run lifecycle transition"):
                store.upsert_run({**base_run, "state": RunLifecycleState.RUNNING.value})

            # Demo isolation: official-only query must NOT expose demo run
            self.assertEqual(store.list_runs(include_demo=False)["total"], 0)
            self.assertEqual(store.list_runs(include_demo=True)["total"], 1)

            # Duplicate event idempotency + honest progress enforcement
            ev_base = {
                "event_id": "e1",
                "timestamp_utc": "2026-12-14T10:00:05Z",
                "campaign_id": "c1",
                "run_id": "r1",
                "attempt_number": 1,
                "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                "stage": "stage_a_screening",
                "entrant_id": "flaml_automl",
                "dataset_id": "cc18_credit_g",
                "task_type": "binary",
                "seed": 101,
                "worker_id": "w1",
                "event_type": "RUN_COMPLETED",
                "state": "COMPLETED",
                "execution_stage_label": "COMPLETED",
                "progress_measurable": False,
                "progress_pct": 99.0,
                "telemetry": {"cpu_pct": 10.0, "ram_mb": 200.0, "gpu_pct": 0.0, "vram_mb": 0.0, "elapsed_s": 5.0, "budget_s": 60.0},
            }
            e1 = store.append_event(ev_base)
            self.assertIsNone(e1["progress_pct"])
            e1_dup = store.append_event(ev_base)
            self.assertEqual(e1_dup["seq"], e1["seq"])
            self.assertEqual(e1_dup["event_hash"], e1["event_hash"])

            e2 = store.append_event({**ev_base, "event_id": "e2", "timestamp_utc": "2026-12-14T10:00:06Z"})
            self.assertEqual(e2["prev_event_hash"], e1["event_hash"])

            # Restart store from same SQLite WAL file and verify chain
            reloaded = ObservatoryStore(db)
            self.assertTrue(reloaded.verify_event_chain()["valid"])

            # Unsupported event_type must fail
            with self.assertRaisesRegex(ValueError, "Unsupported event_type"):
                reloaded.append_event({**ev_base, "event_id": "e_bad_type", "event_type": "EVIL\nINJECT"})

            # CANCELLED terminal run must be counted in failures/completion_rate
            reloaded.upsert_run({**base_run, "run_id": "r_cancel", "state": RunLifecycleState.CANCELLED.value, "updated_utc": "2026-12-14T10:00:07Z"})
            reloaded.upsert_run({**base_run, "run_id": "r_ag", "entrant_id": "autogluon_tabular", "state": RunLifecycleState.COMPLETED.value, "score": 0.90, "updated_utc": "2026-12-14T10:00:08Z"})
            lb_with_cancel = reloaded.compute_leaderboards_and_statistics(include_demo=True)
            rel_by_id = {r["entrant_id"]: r for r in lb_with_cancel["leaderboards"]["reliability"]}
            self.assertEqual(rel_by_id["flaml_automl"]["total_runs"], 2)
            self.assertEqual(rel_by_id["flaml_automl"]["failures"], 1)
            self.assertAlmostEqual(rel_by_id["flaml_automl"]["completion_rate"], 0.5, places=4)

            # SQLite metadata column tampering (promoting demo -> official) must be caught by verify_event_chain
            with contextlib.closing(sqlite3.connect(str(db))) as conn:
                conn.execute("UPDATE events SET officiality = 'OFFICIAL_SANDBOXED' WHERE seq = 1")
                conn.commit()
            col_tamper = reloaded.verify_event_chain()
            self.assertFalse(col_tamper["valid"])
            self.assertIn("SQL column tampering", col_tamper["error"])

            # Restore column and tamper with payload_json directly (including payload event_hash)
            with contextlib.closing(sqlite3.connect(str(db))) as conn:
                conn.execute("UPDATE events SET officiality = 'DEMO_NON_OFFICIAL' WHERE seq = 1")
                conn.execute("UPDATE events SET payload_json = replace(payload_json, '\"event_hash\": \"', '\"event_hash\": \"f') WHERE seq = 1")
                conn.commit()
            tamper_check = reloaded.verify_event_chain()
            self.assertFalse(tamper_check["valid"])
            self.assertTrue("SQL column tampering" in tamper_check["error"] or "Hash mismatch" in tamper_check["error"])

    def test_concurrent_append_event_serializes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "conc.db"
            store = ObservatoryStore(db)

            def _emit(i: int) -> dict:
                return store.append_event(
                    {
                        "event_id": f"conc_evt_{i}",
                        "timestamp_utc": f"2026-12-14T10:01:{i:02d}Z",
                        "campaign_id": "c_conc",
                        "run_id": f"r_{i}",
                        "attempt_number": 1,
                        "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                        "stage": "stage_a_screening",
                        "entrant_id": "flaml_automl",
                        "dataset_id": "cc18_credit_g",
                        "task_type": "binary",
                        "seed": 101,
                        "worker_id": f"w{i % 4}",
                        "event_type": "RUN_COMPLETED",
                        "state": "COMPLETED",
                        "execution_stage_label": "COMPLETED",
                        "progress_measurable": False,
                        "progress_pct": None,
                        "telemetry": {"cpu_pct": 10.0, "ram_mb": 200.0, "gpu_pct": 0.0, "vram_mb": 0.0, "elapsed_s": 5.0, "budget_s": 60.0},
                    }
                )

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_emit, range(24)))

            seqs = sorted(r["seq"] for r in results)
            self.assertEqual(seqs, list(range(1, 25)))
            chain = store.verify_event_chain()
            self.assertTrue(chain["valid"])
            self.assertEqual(chain["checked_events"], 24)


if __name__ == "__main__":
    unittest.main()
