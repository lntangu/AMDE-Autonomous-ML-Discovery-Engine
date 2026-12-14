"""Security, reliability, hash-chain, state-machine, and isolation tests for GC2 store."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from amde.arena.gc2.protocol import DataOfficiality, RunLifecycleState
from amde.arena.gc2.store import ObservatoryStore, scrub_secrets


def test_scrub_secrets_redacts_tokens_and_local_paths() -> None:
    payload = {
        "GITHUB_TOKEN": "ghp_1234567890abcdef",
        "msg": r"Crash at C:\Users\Admin\secret_dir\run.py and D:\builds\foo with sk-secret1234567890abcd and /home/alice/key /tmp/work",
        "nested": [{"CLOUDFLARE_API_TOKEN": "cf_xyz"}],
    }
    clean = scrub_secrets(payload)
    assert clean["GITHUB_TOKEN"] == "[REDACTED]"
    assert clean["nested"][0]["CLOUDFLARE_API_TOKEN"] == "[REDACTED]"
    assert "ghp_" not in clean["msg"]
    assert "sk-secret" not in clean["msg"]
    assert "C:\\Users\\Admin" not in clean["msg"]
    assert "D:\\builds" not in clean["msg"]
    assert "/home/alice" not in clean["msg"]
    assert "/tmp/work" not in clean["msg"]


def test_state_transitions_idempotency_hash_chain_and_demo_isolation(tmp_path: Path) -> None:
    db = tmp_path / "obs.db"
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
    with pytest.raises(ValueError, match="Illegal run lifecycle transition"):
        store.upsert_run({**base_run, "state": RunLifecycleState.RUNNING.value})

    # Demo isolation: official-only query must NOT expose demo run
    assert store.list_runs(include_demo=False)["total"] == 0
    assert store.list_runs(include_demo=True)["total"] == 1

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
        "progress_pct": 99.0,  # Must be scrubbed to None because progress_measurable is False
        "telemetry": {"cpu_pct": 10.0, "ram_mb": 200.0, "gpu_pct": 0.0, "vram_mb": 0.0, "elapsed_s": 5.0, "budget_s": 60.0},
    }
    e1 = store.append_event(ev_base)
    assert e1["progress_pct"] is None
    e1_dup = store.append_event(ev_base)
    assert e1_dup["seq"] == e1["seq"]
    assert e1_dup["event_hash"] == e1["event_hash"]

    e2 = store.append_event({**ev_base, "event_id": "e2", "timestamp_utc": "2026-12-14T10:00:06Z"})
    assert e2["prev_event_hash"] == e1["event_hash"]

    # Restart store from same SQLite WAL file and verify chain
    reloaded = ObservatoryStore(db)
    assert reloaded.verify_event_chain()["valid"] is True

    # Unsupported event_type must fail
    with pytest.raises(ValueError, match="Unsupported event_type"):
        reloaded.append_event({**ev_base, "event_id": "e_bad_type", "event_type": "EVIL\nINJECT"})

    # CANCELLED terminal run must be counted in failures/completion_rate
    reloaded.upsert_run({**base_run, "run_id": "r_cancel", "state": RunLifecycleState.CANCELLED.value, "updated_utc": "2026-12-14T10:00:07Z"})
    reloaded.upsert_run({**base_run, "run_id": "r_ag", "entrant_id": "autogluon_tabular", "state": RunLifecycleState.COMPLETED.value, "score": 0.90, "updated_utc": "2026-12-14T10:00:08Z"})
    lb_with_cancel = reloaded.compute_leaderboards_and_statistics(include_demo=True)
    rel_by_id = {r["entrant_id"]: r for r in lb_with_cancel["leaderboards"]["reliability"]}
    assert rel_by_id["flaml_automl"]["total_runs"] == 2
    assert rel_by_id["flaml_automl"]["failures"] == 1
    assert rel_by_id["flaml_automl"]["completion_rate"] == pytest.approx(0.5)

    # SQLite metadata column tampering (promoting demo -> official) must be caught by verify_event_chain
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE events SET officiality = 'OFFICIAL_SANDBOXED' WHERE seq = 1")
    col_tamper = reloaded.verify_event_chain()
    assert col_tamper["valid"] is False
    assert "SQL column tampering" in col_tamper["error"]

    # Restore column and tamper with payload_json directly (including payload event_hash)
    with sqlite3.connect(str(db)) as conn:
        conn.execute("UPDATE events SET officiality = 'DEMO_NON_OFFICIAL' WHERE seq = 1")
        conn.execute("UPDATE events SET payload_json = replace(payload_json, '\"event_hash\": \"', '\"event_hash\": \"f') WHERE seq = 1")
    tamper_check = reloaded.verify_event_chain()
    assert tamper_check["valid"] is False
    assert "SQL column tampering" in tamper_check["error"] or "Hash mismatch" in tamper_check["error"]


def test_concurrent_append_event_serializes_cleanly(tmp_path: Path) -> None:
    db = tmp_path / "conc.db"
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
    assert seqs == list(range(1, 25))
    chain = store.verify_event_chain()
    assert chain["valid"] is True and chain["checked_events"] == 24
