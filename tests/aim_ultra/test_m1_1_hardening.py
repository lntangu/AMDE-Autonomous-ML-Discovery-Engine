"""M1.1 targeted integrity-hardening regression tests.

Covers every required verification case for:
  1. WAL recovery (missing ledger_meta), consistent read snapshot, explicit ts idempotency.
  2. CAS fail-closed execution context, ambient BLIND_HOLDOUT dominance, key conflict rejection.
  3. Resource v2 memory AND swap cgroup v2 enforcement semantics.
  4. Failure Atlas durable outbox/reconciliation and query-time digest tamper detection.
  5. Custody metadata strictly bound to verified DatasetFingerprint provenance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import threading

import numpy as np
import pytest

from amde.aim_ultra.cas_cache import (
    CacheConflictError,
    CacheKey,
    CacheStatus,
    ContentAddressedCache,
    ExecutionMode,
    bind_execution_mode,
)
from amde.aim_ultra.contracts import (
    AuthorityRole,
    BrokenChainError,
    ContractValidationError,
    HoldoutAccessError,
    ResourceLimitError,
    TamperDetectedError,
    sha256_bytes,
)
from amde.aim_ultra.data import SealedHoldoutVault, fingerprint_dataset, verify_custody_receipt
from amde.aim_ultra.evidence import GENESIS_HASH
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import IdempotencyConflictError, WalEventLedger
from amde.aim_ultra.resource_v2 import (
    ResourceControllerV2,
    collect_memory_report,
    profile_host_2gib_cgroup,
    profile_kaggle_dual_t4,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _key(seed: int = 1) -> CacheKey:
    return CacheKey(
        namespace="m1_1",
        dataset_materialized_sha256=sha256_bytes(b"ds"),
        schema_split_id="dev",
        candidate_canonical_sha256=sha256_bytes(b"cand"),
        model_checkpoint_sha256=sha256_bytes(b"ckpt"),
        dependencies_sha256=sha256_bytes(b"deps"),
        compiler_runtime_sha256=sha256_bytes(b"cc"),
        seed=seed,
        protocol_version="4.0.0",
        config_sha256=sha256_bytes(b"cfg"),
        hw_profile="CPU",
    )


# ---------------------------------------------------------------------------
# 1. WAL Recovery, Consistent Snapshot & Explicit Timestamp Idempotency
# ---------------------------------------------------------------------------


def test_wal_empty_db_initializes_genesis_meta(tmp_path: Path) -> None:
    with WalEventLedger(tmp_path / "empty.sqlite") as ld:
        fh = ld.fast_head()
        assert fh["head_seq"] == 0
        assert fh["head_sha256"] == GENESIS_HASH
        assert fh["full_history_verified"] is False


def test_wal_missing_meta_with_valid_events_recovers_after_full_verify(tmp_path: Path) -> None:
    db = tmp_path / "recover_ok.sqlite"
    with WalEventLedger(db) as ld:
        for i in range(10):
            ld.append("E", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"ev_{i}")
        expected_head = ld.fast_head()["head_sha256"]

    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM ledger_meta;")
    conn.commit()
    conn.close()

    with WalEventLedger(db) as ld2:
        fh = ld2.fast_head()
        assert fh["head_seq"] == 10
        assert fh["head_sha256"] == expected_head
        assert ld2.verify_chain_streaming()["valid"] is True


def test_wal_missing_meta_with_tampered_historical_event_fails_closed(tmp_path: Path) -> None:
    db = tmp_path / "recover_tampered.sqlite"
    with WalEventLedger(db) as ld:
        for i in range(5):
            ld.append("E", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"ev_{i}")

    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM ledger_meta;")
    conn.execute("UPDATE events SET payload_json = '{\"i\":999}' WHERE seq = 2;")
    conn.commit()
    conn.close()

    with pytest.raises(BrokenChainError, match="tampered event at seq 2"):
        WalEventLedger(db)


def test_wal_missing_meta_with_sequence_gap_fails_closed(tmp_path: Path) -> None:
    db = tmp_path / "recover_gap.sqlite"
    with WalEventLedger(db) as ld:
        for i in range(5):
            ld.append("E", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"ev_{i}")

    conn = sqlite3.connect(str(db))
    conn.execute("DELETE FROM ledger_meta;")
    conn.execute("DELETE FROM events WHERE seq = 3;")
    conn.commit()
    conn.close()

    with pytest.raises(BrokenChainError, match="non-monotonic seq"):
        WalEventLedger(db)


def test_wal_concurrent_append_during_streaming_verify_consistent_snapshot(tmp_path: Path) -> None:
    db = tmp_path / "snap.sqlite"
    with WalEventLedger(db) as init_ld:
        for i in range(40):
            init_ld.append("INIT", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"init_{i}")

    errors: list[Exception] = []
    stop_flag = threading.Event()

    def writer() -> None:
        try:
            with WalEventLedger(db) as wld:
                i = 0
                while not stop_flag.is_set() and i < 120:
                    wld.append("CONC", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"w_{i}")
                    i += 1
        except Exception as exc:
            errors.append(exc)

    def verifier() -> None:
        try:
            with WalEventLedger(db) as vld:
                for _ in range(15):
                    res = vld.verify_chain_streaming()
                    assert res["valid"] is True
                    assert res["full_history_verified"] is True
        except Exception as exc:
            errors.append(exc)

    t_w = threading.Thread(target=writer)
    t_v = threading.Thread(target=verifier)
    t_w.start()
    t_v.start()
    t_v.join(timeout=30)
    stop_flag.set()
    t_w.join(timeout=30)
    assert errors == [], f"Unexpected errors during concurrent verify: {errors}"


def test_wal_explicit_timestamp_idempotency_and_conflict(tmp_path: Path) -> None:
    with WalEventLedger(tmp_path / "ts.sqlite") as ld:
        ts1 = "2026-12-21T00:00:01Z"
        ts2 = "2026-12-21T00:00:02Z"
        r1 = ld.append("E", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="ts_id", ts=ts1)
        r2 = ld.append("E", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="ts_id", ts=ts1)
        assert r2["idempotent_replay"] is True
        assert r2["seq"] == r1["seq"]
        # Omitted ts allows idempotent content replay.
        r3 = ld.append("E", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="ts_id")
        assert r3["idempotent_replay"] is True
        # Explicit differing timestamp MUST raise conflict!
        with pytest.raises(IdempotencyConflictError, match="timestamp"):
            ld.append("E", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="ts_id", ts=ts2)
        # Altered payload MUST raise conflict!
        with pytest.raises(IdempotencyConflictError):
            ld.append("E", {"v": 2}, actor_role=AuthorityRole.VERIFIER, event_id="ts_id", ts=ts1)


# ---------------------------------------------------------------------------
# 2. CAS Fail-Closed Context & Conflict Rejection
# ---------------------------------------------------------------------------


def test_cas_omitted_and_unknown_context_fail_closed(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    k = _key()
    with pytest.raises(ContractValidationError):
        cache.put_json(k, {"x": 1})
    with pytest.raises(ContractValidationError):
        cache.get_json(k)
    with pytest.raises(ContractValidationError):
        cache.put_json(k, {"x": 1}, mode="DEV")  # String != ExecutionMode
    with pytest.raises(ContractValidationError):
        cache.get_json(k, mode=None)
    audit = cache.audit_counts()
    assert audit["invalid_context_blocked"] == 4
    assert audit["hits"] == 0


def test_cas_explicit_dev_and_research_modes_work(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    k_dev = _key(seed=1)
    k_res = _key(seed=2)
    assert cache.put_json(k_dev, {"a": 1}, mode=ExecutionMode.DEV)["status"] == "STORED"
    assert cache.get_json(k_dev, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_HIT
    assert cache.put_json(k_res, {"b": 2}, mode=ExecutionMode.RESEARCH)["status"] == "STORED"
    hit = cache.get_json(k_res, mode=ExecutionMode.RESEARCH)
    assert hit.status == CacheStatus.CACHE_HIT
    assert hit.requires_independent_verification is True


def test_cas_ambient_holdout_blocks_omitted_and_spoofed_dev(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    k = _key()
    cache.put_json(k, {"secret_val": 42}, mode=ExecutionMode.DEV)

    with bind_execution_mode(ExecutionMode.BLIND_HOLDOUT):
        # Omitted mode inside holdout context MUST be blocked (NOT default to DEV!).
        r1 = cache.get_json(k)
        assert r1.status == CacheStatus.CACHE_BYPASSED_BLIND_HOLDOUT
        assert r1.value is None
        # Even passing mode=DEV explicitly inside BLIND_HOLDOUT MUST be blocked!
        r2 = cache.get_json(k, mode=ExecutionMode.DEV)
        assert r2.status == CacheStatus.CACHE_BYPASSED_BLIND_HOLDOUT
        w1 = cache.put_json(k, {"tamper": 99})
        assert w1["status"] == CacheStatus.CACHE_WRITE_REFUSED_BLIND_HOLDOUT.value
        # Nested bind trying to downgrade BLIND_HOLDOUT -> DEV MUST stay BLIND_HOLDOUT!
        with bind_execution_mode(ExecutionMode.DEV) as eff:
            assert eff == ExecutionMode.BLIND_HOLDOUT
            assert cache.get_json(k).status == CacheStatus.CACHE_BYPASSED_BLIND_HOLDOUT

    audit = cache.audit_counts()
    assert audit["hits"] == 0
    assert audit["blind_holdout_reads_blocked"] == 3
    assert audit["blind_holdout_writes_blocked"] == 1


def test_cas_idempotent_same_key_and_conflict_rejection(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    k = _key()
    r1 = cache.put_json(k, {"score": 0.5}, mode=ExecutionMode.DEV)
    assert r1["status"] == "STORED"
    r2 = cache.put_json(k, {"score": 0.5}, mode=ExecutionMode.DEV)
    assert r2["status"] == "IDEMPOTENT_EXISTS"
    assert r2["blob_sha256"] == r1["blob_sha256"]

    with pytest.raises(CacheConflictError):
        cache.put_json(k, {"score": 0.99}, mode=ExecutionMode.DEV)
    # Original value remains untouched!
    assert cache.get_json(k, mode=ExecutionMode.DEV).value == {"score": 0.5}
    assert cache.audit_counts()["conflict_rejected"] == 1


# ---------------------------------------------------------------------------
# 3. Resource v2 Memory AND Swap Enforcement
# ---------------------------------------------------------------------------


def _make_fake_cgroup(tmp_path: Path, mem_max: str | None, swap_max: str | None) -> Path:
    d = tmp_path / "cg"
    d.mkdir(parents=True, exist_ok=True)
    if mem_max is not None:
        (d / "memory.max").write_text(mem_max + "\n", encoding="utf-8")
    if swap_max is not None:
        (d / "memory.swap.max").write_text(swap_max + "\n", encoding="utf-8")
    (d / "memory.current").write_text("1048576\n", encoding="utf-8")
    (d / "memory.peak").write_text("2097152\n", encoding="utf-8")
    (d / "memory.swap.current").write_text("0\n", encoding="utf-8")
    (d / "memory.stat").write_text("file 4096\nanon 1044480\n", encoding="utf-8")
    (d / "memory.events").write_text("oom_kill 0\n", encoding="utf-8")
    return d


def test_resource_v2_memory_and_swap_cgroup_matrix(tmp_path: Path) -> None:
    ctrl = ResourceControllerV2(profile_host_2gib_cgroup())

    # 0. Public verify_enforcement() refuses cgroup_dir_override unless allow_test_override=True.
    cg_ok = _make_fake_cgroup(tmp_path / "ok", "2147483648", "0")
    with pytest.raises(ResourceLimitError, match="allow_test_override"):
        ctrl.verify_enforcement(cgroup_dir_override=cg_ok)

    # 1. Both memory and swap within limits (explicit test override, never indistinguishable from kernel!).
    rep_ok = ctrl.verify_enforcement(cgroup_dir_override=cg_ok, allow_test_override=True)
    assert rep_ok.enforcement_level == "CGROUP_V2_TEST_OVERRIDE"
    assert rep_ok.cgroup_source == "TEST_OVERRIDE_NOT_KERNEL"
    assert rep_ok.cgroup_max_bytes == 2147483648
    assert rep_ok.cgroup_swap_max_bytes == 0
    assert rep_ok.cgroup_file_cache_bytes == 4096
    assert rep_ok.cgroup_oom_kill_count == 0

    # 2. Memory cap exceeded
    cg_mem_hi = _make_fake_cgroup(tmp_path / "memhi", "4294967296", "0")
    with pytest.raises(ResourceLimitError, match="MEM_EXCEEDS"):
        ctrl.verify_enforcement(cgroup_dir_override=cg_mem_hi, allow_test_override=True)

    # 3. Swap cap exceeded
    cg_sw_hi = _make_fake_cgroup(tmp_path / "swhi", "2147483648", "1048576")
    with pytest.raises(ResourceLimitError, match="SWAP_EXCEEDS"):
        ctrl.verify_enforcement(cgroup_dir_override=cg_sw_hi, allow_test_override=True)

    # 4. Swap unlimited ("max")
    cg_sw_un = _make_fake_cgroup(tmp_path / "swun", "2147483648", "max")
    with pytest.raises(ResourceLimitError, match="SWAP_UNLIMITED"):
        ctrl.verify_enforcement(cgroup_dir_override=cg_sw_un, allow_test_override=True)

    # 5. Swap control unreadable / missing
    cg_sw_miss = _make_fake_cgroup(tmp_path / "swmiss", "2147483648", None)
    with pytest.raises(ResourceLimitError, match="SWAP_UNREADABLE"):
        ctrl.verify_enforcement(cgroup_dir_override=cg_sw_miss, allow_test_override=True)

    # 6. cgroup v2 directory unavailable
    with pytest.raises(ResourceLimitError, match="UNVERIFIED_CGROUP_READ_FAILED"):
        ctrl.verify_enforcement(cgroup_dir_override=tmp_path / "does_not_exist", allow_test_override=True)

    # 7. Software thread reservation label honest
    snap = ctrl.snapshot()
    assert snap["thread_enforcement_level"] == "SOFTWARE_RESERVATION_ONLY"

    # 8. Windows host honest reporting
    if not sys.platform.startswith("linux"):
        rep_win = collect_memory_report(expected_cgroup_max_bytes=2147483648, expected_swap_max_bytes=0)
        assert rep_win.enforcement_level == "SOFTWARE_SELF_CAP_ONLY"

    # Dual-T4 profile sanity retained
    assert len(profile_kaggle_dual_t4().gpu_devices) == 2


# ---------------------------------------------------------------------------
# 4. Failure Atlas Durable Outbox, Reconciliation & Tamper Detection
# ---------------------------------------------------------------------------


def test_failure_atlas_split_commit_outbox_reconciliation_and_tamper(tmp_path: Path) -> None:
    wal_db = tmp_path / "wal.sqlite"
    atlas_db = tmp_path / "atlas.sqlite"
    with WalEventLedger(wal_db) as ld:
        atlas = FailureAtlas(atlas_db, ledger=ld)
        rec = FailureRecord("f_split", FailureCategory.TIMEOUT, "worker", "TimeoutError", "boom", task_family="fam1")

        # Inject WAL failure AFTER Atlas persistence.
        orig_append = ld.append

        def fail_append(*args, **kwargs):
            raise RuntimeError("injected WAL outage")

        ld.append = fail_append  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="injected WAL outage"):
            atlas.record(rec)
        ld.append = orig_append  # type: ignore[method-assign]

        # Record MUST remain durably persisted with explicit PENDING_LEDGER status!
        pending = atlas.query(ledger_status="PENDING_LEDGER")
        assert len(pending) == 1
        assert pending[0]["_custody"]["ledger_status"] == "PENDING_LEDGER"
        assert pending[0]["_custody"]["ledger_seq"] is None

        # Retry identical failure_id MUST reconcile (NOT return IDEMPOTENT_EXISTS leaving unlinked!).
        ret = atlas.record(rec)
        assert ret["status"] == "RECONCILED_LEDGER"
        assert ret["ledger_status"] == "LINKED"
        assert ret["ledger_seq"] == 1

        # Subsequent retry returns IDEMPOTENT_EXISTS with LINKED status.
        ret2 = atlas.record(rec)
        assert ret2["status"] == "IDEMPOTENT_EXISTS"
        assert ret2["ledger_status"] == "LINKED"
        assert ret2["ledger_seq"] == 1
        assert ld.verify_chain_streaming()["count"] == 1

        # Optional ledger omitted stays explicitly NO_LEDGER.
        atlas_nol = FailureAtlas(tmp_path / "atlas_no_ledger.sqlite", ledger=None)
        rnol = atlas_nol.record(
            FailureRecord("f_nol", FailureCategory.SKIPPED, "wm", "SkippedError", "advisory skip")
        )
        assert rnol["ledger_status"] == "NO_LEDGER"
        assert atlas_nol.query()[0]["_custody"]["ledger_status"] == "NO_LEDGER"

        # Tampering stored record_json MUST raise TamperDetectedError on query().
        conn = sqlite3.connect(str(atlas_db))
        conn.execute(
            "UPDATE failures SET record_json = replace(record_json, 'boom', 'tampered') WHERE failure_id = 'f_split';"
        )
        conn.commit()
        conn.close()
        with pytest.raises(TamperDetectedError, match="tampered"):
            atlas.query()


# ---------------------------------------------------------------------------
# 5. Custody Metadata Verified Provenance
# ---------------------------------------------------------------------------


def test_custody_verified_fingerprint_provenance_and_frozen_v2_untouched(tmp_path: Path) -> None:
    fp = fingerprint_dataset(
        np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
        dataset_id="ds_prov",
        generator_family="v3_mech_heavy_tail",
    )
    vault = SealedHoldoutVault(tmp_path / "vault", max_access_per_key=1)

    # 1. Missing fingerprint rejected in strict mode.
    with pytest.raises(HoldoutAccessError):
        vault.seal("no_fp", {"k": 1}, role=AuthorityRole.HOLDOUT_CUSTODIAN, require_custody_metadata=True)

    # 2. Raw caller strings rejected in strict mode.
    with pytest.raises(HoldoutAccessError):
        vault.seal(
            "raw_only",
            {"k": 1},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
            materialized_sha256=fp.materialized_sha256,
            generator_family="v3_mech_heavy_tail",
            require_custody_metadata=True,
        )

    # 3. Conflicting materialized hash rejected.
    with pytest.raises(HoldoutAccessError, match="materialized_sha256"):
        vault.seal(
            "bad_mat",
            {"k": 1},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
            fingerprint=fp,
            materialized_sha256=sha256_bytes(b"different"),
            require_custody_metadata=True,
        )

    # 4. Conflicting generator family rejected.
    with pytest.raises(HoldoutAccessError, match="generator_family"):
        vault.seal(
            "bad_fam",
            {"k": 1},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
            fingerprint=fp,
            generator_family="wrong_family",
            require_custody_metadata=True,
        )

    # 5. Valid fingerprint binding passes strict verification.
    vault.seal(
        "ok_ds",
        {"cases": []},
        role=AuthorityRole.HOLDOUT_CUSTODIAN,
        fingerprint=fp,
        require_custody_metadata=True,
    )
    rec = json.loads((tmp_path / "vault" / ".sealed_access.json").read_text(encoding="utf-8"))
    assert rec["items"]["ok_ds"]["provenance_source"] == "verified_dataset_fingerprint"
    ver = verify_custody_receipt(
        rec,
        require_binding=True,
        expected_materialized_sha256=fp.materialized_sha256,
        expected_generator_family="v3_mech_heavy_tail",
    )
    assert ver["valid"] is True
    assert ver["item_classifications"]["ok_ds"] == "COMPLETE_BINDING"

    # 6. Frozen VCFE v2 receipt untouched and classified HISTORICAL_NULL_METADATA.
    v2_path = REPO_ROOT / "docs" / "research" / "vcfe_v2_evidence" / "vault_custody_receipt.json"
    v2_bytes = v2_path.read_bytes()
    v2_rec = json.loads(v2_bytes.decode("utf-8"))
    assert verify_custody_receipt(v2_rec, require_binding=False)["item_classifications"]["vcfe_holdout_v2"] == "HISTORICAL_NULL_METADATA"
    assert verify_custody_receipt(v2_rec, require_binding=True)["valid"] is False
    # Confirm digest matches VCFE v2 SHA256SUMS.txt entry.
    v2_sums = (REPO_ROOT / "docs" / "research" / "vcfe_v2_evidence" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    expected_line = [ln for ln in v2_sums.splitlines() if ln.endswith("  vault_custody_receipt.json")][0]
    assert hashlib.sha256(v2_bytes).hexdigest() == expected_line.split("  ", 1)[0]


# ---------------------------------------------------------------------------
# 6. Phase A Forensic-Closure Regressions
# ---------------------------------------------------------------------------


def test_phase_a_failure_atlas_sql_index_column_tamper_rejected(tmp_path: Path) -> None:
    atlas_db = tmp_path / "atlas_idx.sqlite"
    atlas = FailureAtlas(atlas_db, ledger=None)
    atlas.record(FailureRecord("f_col", FailureCategory.FAILED, "solver", "ValueError", "real failure"))
    conn = sqlite3.connect(str(atlas_db))
    conn.execute("UPDATE failures SET category = 'SKIPPED' WHERE failure_id = 'f_col';")
    conn.commit()
    conn.close()
    with pytest.raises(TamperDetectedError, match="index column 'category' mismatch"):
        atlas.query(category=FailureCategory.SKIPPED)


def test_phase_a_cas_conflict_leaves_no_orphan_and_enforces_max_entries(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas_bounded", max_entries=2)
    k1, k2, k3 = _key(seed=1), _key(seed=2), _key(seed=3)
    cache.put_json(k1, {"v": 1}, mode=ExecutionMode.DEV)
    blobs_before = list((tmp_path / "cas_bounded" / "blobs").rglob("*"))
    blobs_before_files = [p for p in blobs_before if p.is_file()]
    with pytest.raises(CacheConflictError):
        cache.put_json(k1, {"v": 999}, mode=ExecutionMode.DEV)
    blobs_after_files = [p for p in (tmp_path / "cas_bounded" / "blobs").rglob("*") if p.is_file()]
    assert len(blobs_after_files) == len(blobs_before_files)

    cache.put_json(k2, {"v": 2}, mode=ExecutionMode.DEV)
    cache.put_json(k3, {"v": 3}, mode=ExecutionMode.DEV)
    # Bounded LRU evicted k1 -> k1 misses, k2 and k3 remain.
    assert cache.get_json(k1, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_MISS
    assert cache.get_json(k2, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_HIT
    assert cache.get_json(k3, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_HIT


def test_phase_a_forged_dataset_fingerprint_and_non_string_receipt_rejected(tmp_path: Path) -> None:
    fp = fingerprint_dataset(
        np.array([[1.0, 2.0]], dtype=np.float64),
        np.array([0], dtype=np.int64),
        dataset_id="legit",
        generator_family="fam_a",
    )
    forged_fp = type(fp)(**{**fp.__dict__, "materialized_sha256": sha256_bytes(b"forged")})
    vault = SealedHoldoutVault(tmp_path / "vault_forged", max_access_per_key=1)
    with pytest.raises(HoldoutAccessError, match="self-consistency"):
        vault.seal("x", {"k": 1}, role=AuthorityRole.HOLDOUT_CUSTODIAN, fingerprint=forged_fp, require_custody_metadata=True)

    # Non-string JSON scalars in custody receipt must fail closed.
    bad_body = {
        "persisted_max_access": 1,
        "counts": {},
        "log": [],
        "denied_dropped": 0,
        "items": {
            "bad": {
                "blob_sha256": sha256_bytes(b"b"),
                "materialized_sha256": 12345,
                "generator_family": True,
                "provenance_source": "verified_dataset_fingerprint",
            }
        },
    }
    bad_receipt = {**bad_body, "state_sha256": SealedHoldoutVault._state_digest(bad_body)}
    ver = verify_custody_receipt(bad_receipt, require_binding=True)
    assert ver["valid"] is False
    assert ver["item_classifications"]["bad"] == "INVALID_METADATA"


def test_phase_a_wal_ts_validation_and_snapshot_export(tmp_path: Path) -> None:
    db = tmp_path / "wal_pa.sqlite"
    with WalEventLedger(db) as ld:
        with pytest.raises(ContractValidationError):
            ld.append("E", {"i": 1}, actor_role=AuthorityRole.VERIFIER, ts="   ")
        ld.append("E", {"i": 1}, actor_role=AuthorityRole.VERIFIER, event_id="e1")
        out = ld.export_jsonl(tmp_path / "exp.jsonl")
        assert out["count"] == 1
        assert (tmp_path / "exp.jsonl").exists()
        assert (tmp_path / "exp.anchor.json").exists()
    with pytest.raises(RuntimeError, match="closed"):
        ld.fast_head()
