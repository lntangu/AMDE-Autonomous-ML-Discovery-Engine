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

    def test_container_dockerfiles_and_image_manifest_security(self) -> None:
        import hashlib
        import json

        repo_root = Path(__file__).resolve().parents[2]
        docker_dir = repo_root / "docker" / "gc2"
        manifest_path = docker_dir / "image_manifest.json"
        self.assertTrue(manifest_path.exists(), msg="Missing docker/gc2/image_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(manifest.get("static_validation_passed"))
        images = manifest.get("images", [])
        self.assertEqual(len(images), 11)

        registry = json.loads(
            (repo_root / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json").read_text(encoding="utf-8")
        )
        pinned_by_id = {e["entrant_id"]: e["pinned_version"] for e in registry.get("entrants", [])}

        for item in images:
            eid = item["entrant_id"]
            df_path = repo_root / item["dockerfile"]
            self.assertTrue(df_path.exists(), msg=f"Missing {item['dockerfile']}")
            df_bytes = df_path.read_bytes()
            self.assertEqual(hashlib.sha256(df_bytes).hexdigest(), item["dockerfile_sha256"])
            text = df_bytes.decode("utf-8")
            self.assertIn("USER 10001:10001", text)
            self.assertRegex(text, r"FROM python:3\.(11|12)-slim-bookworm")
            for forbidden in ("GITHUB_TOKEN", "PYPI_TOKEN", "CLOUDFLARE_", "AWS_SECRET", "BEGIN PRIVATE KEY"):
                self.assertNotIn(forbidden, text)
            if eid in pinned_by_id:
                self.assertIn(pinned_by_id[eid], text, msg=f"{eid} version pin mismatch in {df_path.name}")
            if item.get("container_smoke_passed"):
                self.assertIsNotNone(item.get("image_digest"), msg=f"{eid} cannot claim smoke pass without digest")

    def test_store_upsert_run_rejects_missing_or_invalid_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "stage_check.db")
            for bad_stage in (None, "", "untagged", "stage_z_unknown"):
                rec = {
                    "run_id": f"r_{bad_stage}",
                    "campaign_id": "cmp_test",
                    "entrant_id": "amde_v7_1_automl",
                    "dataset_id": "oml_kr_vs_kp",
                    "seed": 101,
                    "state": RunLifecycleState.COMPLETED.value,
                    "officiality": DataOfficiality.DEMO_NON_OFFICIAL.value,
                }
                if bad_stage is not None:
                    rec["stage"] = bad_stage
                with self.assertRaises(ValueError, msg=f"Expected ValueError for stage={bad_stage!r}"):
                    store.upsert_run(rec)

    def test_official_campaign_spec_immutability_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ObservatoryStore(Path(tmp) / "official_immutable.db")
            store.upsert_campaign(
                campaign_id="gc2_official_2026",
                protocol_version="2.0.0",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED,
                status="OPEN",
                max_budget=1367,
                scheduled_budget=1350,
                contingency_reserve=17,
                spec={"suite_size": 62},
                created_utc="2026-12-17T04:00:00Z",
            )
            # Status advancement with identical spec succeeds
            store.upsert_campaign(
                campaign_id="gc2_official_2026",
                protocol_version="2.0.0",
                officiality=DataOfficiality.OFFICIAL_SANDBOXED,
                status="RUNNING",
                max_budget=1367,
                scheduled_budget=1350,
                contingency_reserve=17,
                spec={"suite_size": 62},
                created_utc="2026-12-17T04:00:00Z",
            )
            # Mutating spec or budget on existing official campaign raises ValueError
            with self.assertRaisesRegex(ValueError, "Cannot mutate frozen specification"):
                store.upsert_campaign(
                    campaign_id="gc2_official_2026",
                    protocol_version="2.0.0",
                    officiality=DataOfficiality.OFFICIAL_SANDBOXED,
                    status="RUNNING",
                    max_budget=2000,
                    scheduled_budget=1350,
                    contingency_reserve=17,
                    spec={"suite_size": 62},
                    created_utc="2026-12-17T04:00:00Z",
                )

    def test_merge_entrant_manifests_requires_all_reports_for_gvisor(self) -> None:
        import json

        from docker.gc2.build_and_qualify import ENTRANTS, merge_entrant_manifests

        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for idx, spec in enumerate(ENTRANTS):
                p = Path(tmp) / f"gc2_qual_{spec['entrant_id']}.json"
                p.write_text(
                    json.dumps(
                        {
                            "docker_daemon_available": True,
                            "gvisor_runsc_available": idx == 0,
                            "static_validation_passed": True,
                            "images": [
                                {
                                    "entrant_id": spec["entrant_id"],
                                    "track": spec["track"],
                                    "container_smoke_passed": True,
                                    "image_digest": f"sha256:{idx:064x}",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(p)
            merged = merge_entrant_manifests(paths)
            self.assertFalse(merged["gvisor_runsc_available"])
            self.assertEqual(merged["qualification_status"], "QUALIFIED_STANDARD_DOCKER_TIER1_ONLY")


if __name__ == "__main__":
    unittest.main()
