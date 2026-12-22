"""Comprehensive M1 qualification tests: WAL Ledger, CAS Cache, Resources v2, Failure Atlas, Custody."""
from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pytest

from amde.aim_ultra.cas_cache import CacheKey, CacheStatus, ContentAddressedCache, ExecutionMode
from amde.aim_ultra.contracts import (
    AuthorityRole,
    BrokenChainError,
    ContractValidationError,
    HoldoutAccessError,
    ResourceLimitError,
    TamperDetectedError,
    sha256_bytes,
)
from amde.aim_ultra.data import SealedHoldoutVault, verify_custody_receipt
from amde.aim_ultra.evidence import AppendOnlyEventLedger
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import IdempotencyConflictError, WalEventLedger
from amde.aim_ultra.resource_v2 import (
    ResourceControllerV2,
    collect_memory_report,
    profile_host_2gib_cgroup,
    profile_kaggle_dual_t4,
    verify_thread_caps,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_H_A = sha256_bytes(b"a")
_H_B = sha256_bytes(b"b")
_H_C = sha256_bytes(b"c")
_H_D = sha256_bytes(b"d")
_H_E = sha256_bytes(b"e")
_H_F = sha256_bytes(b"f")


def _sample_key(**overrides) -> CacheKey:
    base = dict(
        namespace="eval_results",
        dataset_materialized_sha256=_H_A,
        schema_split_id="dev_v1",
        candidate_canonical_sha256=_H_B,
        model_checkpoint_sha256=_H_C,
        dependencies_sha256=_H_D,
        compiler_runtime_sha256=_H_E,
        seed=42,
        protocol_version="4.0.0",
        config_sha256=_H_F,
        hw_profile="CPU_ONLY",
    )
    base.update(overrides)
    return CacheKey(**base)


def _wal_worker(db_path: str, worker_id: int, n_events: int) -> None:
    with WalEventLedger(db_path) as ledger:
        for i in range(n_events):
            ledger.append(
                "MP_TEST",
                {"worker": worker_id, "i": i},
                actor_role=AuthorityRole.VERIFIER,
                event_id=f"w{worker_id}_e{i}",
            )


def _cas_worker(cache_dir: str, worker_id: int, n_items: int) -> None:
    cache = ContentAddressedCache(cache_dir)
    for i in range(n_items):
        k = _sample_key(seed=worker_id * 1000 + i)
        cache.put_json(k, {"worker": worker_id, "i": i}, mode=ExecutionMode.DEV)
        res = cache.get_json(k, mode=ExecutionMode.DEV)
        assert res.status == CacheStatus.CACHE_HIT
        assert res.requires_independent_verification is True


# ---------------------------------------------------------------------------
# 1. WAL Event Ledger
# ---------------------------------------------------------------------------


def test_wal_pragmas_fast_head_and_streaming_verify(tmp_path: Path) -> None:
    db = tmp_path / "events.sqlite"
    with WalEventLedger(db) as ledger:
        p = ledger.pragma_status()
        assert p["journal_mode"] == "wal"
        # SQLite synchronous=FULL is numeric 2.
        assert p["synchronous"] == 2

        h0 = ledger.fast_head()
        assert h0["head_seq"] == 0
        assert h0["full_history_verified"] is False

        for i in range(25):
            rec = ledger.append("EVT", {"i": i}, actor_role=AuthorityRole.VERIFIER, event_id=f"e_{i}")
            assert rec["seq"] == i + 1
            assert rec["idempotent_replay"] is False

        h1 = ledger.fast_head()
        assert h1["head_seq"] == 25
        assert h1["full_history_verified"] is False

        ledger.export_anchor()
        check = ledger.verify_chain_streaming(require_anchor=True)
        assert check["valid"] is True
        assert check["count"] == 25
        assert check["full_history_verified"] is True
        assert check["anchor_verified"] is True


def test_wal_idempotency_and_conflict_rejection(tmp_path: Path) -> None:
    with WalEventLedger(tmp_path / "events.sqlite") as ledger:
        r1 = ledger.append("OP", {"val": 10}, actor_role=AuthorityRole.VERIFIER, event_id="idemp-1")
        r2 = ledger.append("OP", {"val": 10}, actor_role=AuthorityRole.VERIFIER, event_id="idemp-1")
        assert r2["idempotent_replay"] is True
        assert r2["seq"] == r1["seq"]
        assert r2["event_sha256"] == r1["event_sha256"]
        assert ledger.fast_head()["head_seq"] == 1

        with pytest.raises(IdempotencyConflictError):
            ledger.append("OP", {"val": 99}, actor_role=AuthorityRole.VERIFIER, event_id="idemp-1")
        assert ledger.fast_head()["head_seq"] == 1


def test_wal_tamper_detection_and_meta_mismatch(tmp_path: Path) -> None:
    db = tmp_path / "events.sqlite"
    with WalEventLedger(db) as ledger:
        ledger.append("A", {"x": 1}, actor_role=AuthorityRole.VERIFIER, event_id="e1")
        ledger.append("B", {"x": 2}, actor_role=AuthorityRole.VERIFIER, event_id="e2")

    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE events SET payload_json = '{\"x\":999}' WHERE seq = 1;")
    conn.commit()
    conn.close()

    with WalEventLedger(db) as ledger:
        # Fast head alone does NOT claim historical verification!
        assert ledger.fast_head()["full_history_verified"] is False
        with pytest.raises(BrokenChainError):
            ledger.verify_chain_streaming()


def test_wal_multiprocess_concurrent_writers(tmp_path: Path) -> None:
    db = tmp_path / "mp.sqlite"
    with WalEventLedger(db):  # Init schema cleanly first.
        pass
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_wal_worker, args=(str(db), wid, 30)) for wid in range(4)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(timeout=60)
        assert pr.exitcode == 0

    with WalEventLedger(db) as ledger:
        check = ledger.verify_chain_streaming()
        assert check["valid"] is True
        assert check["count"] == 120


def test_wal_crash_kill_recovery(tmp_path: Path) -> None:
    db = tmp_path / "crash.sqlite"
    ready = tmp_path / "ready.txt"
    code = "\n".join([
        "import pathlib, sys",
        "sys.path.insert(0, sys.argv[1])",
        "from amde.aim_ultra.ledger_wal import WalEventLedger",
        "from amde.aim_ultra.contracts import AuthorityRole",
        "ld = WalEventLedger(sys.argv[2])",
        "rp = pathlib.Path(sys.argv[3])",
        "for i in range(1, 20000):",
        "    ld.append('CRASH_TEST', {'i': i}, actor_role=AuthorityRole.VERIFIER, event_id='c_' + str(i))",
        "    rp.write_text(str(i), encoding='utf-8')",
    ])
    src_dir = str(REPO_ROOT / "src")
    proc = subprocess.Popen([sys.executable, "-c", code, src_dir, str(db), str(ready)])
    t0 = time.perf_counter()
    acked = 0
    while time.perf_counter() - t0 < 20.0:
        if ready.exists():
            txt = ready.read_text(encoding="utf-8").strip()
            if txt.isdigit() and int(txt) >= 15:
                acked = int(txt)
                break
        time.sleep(0.05)
    proc.kill()
    proc.wait(timeout=10)
    assert acked >= 15

    # Recover cleanly and verify NO acknowledged event was lost and chain is intact!
    with WalEventLedger(db) as ledger:
        check = ledger.verify_chain_streaming()
        assert check["valid"] is True
        assert check["count"] >= acked


def test_wal_jsonl_export_replay_parity(tmp_path: Path) -> None:
    db = tmp_path / "parity.sqlite"
    jsonl = tmp_path / "exported.jsonl"
    with WalEventLedger(db) as wal:
        for i in range(40):
            wal.append("PARITY", {"k": i, "v": i * 2}, actor_role=AuthorityRole.VERIFIER, event_id=f"p_{i}")

        exp = wal.export_jsonl(jsonl)
        wal_check = wal.verify_chain_streaming()
        assert exp["count"] == wal_check["count"] == 40
        assert exp["head_sha256"] == wal_check["head_sha256"]

    # Verify compatibility directly with legacy AppendOnlyEventLedger!
    legacy = AppendOnlyEventLedger(jsonl)
    leg_check = legacy.verify_chain(require_anchor=True)
    assert leg_check["valid"] is True
    assert leg_check["count"] == 40
    assert leg_check["head_sha256"] == wal_check["head_sha256"]


# ---------------------------------------------------------------------------
# 2. Content-Addressed Cache (CAS)
# ---------------------------------------------------------------------------


def test_cas_provenance_isolation_and_verification_flag(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    k1 = _sample_key(protocol_version="4.0.0")
    k2 = _sample_key(protocol_version="4.1.0")  # Different protocol -> MUST miss!
    assert k1.digest() != k2.digest()

    assert cache.get_json(k1, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_MISS
    cache.put_json(k1, {"score": 0.91}, mode=ExecutionMode.DEV)

    hit = cache.get_json(k1, mode=ExecutionMode.DEV)
    assert hit.status == CacheStatus.CACHE_HIT
    assert hit.value == {"score": 0.91}
    assert hit.requires_independent_verification is True

    miss_proto = cache.get_json(k2, mode=ExecutionMode.DEV)
    assert miss_proto.status == CacheStatus.CACHE_MISS


def test_cas_blind_holdout_zero_reads_and_refused_writes(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    key = _sample_key(schema_split_id="holdout_v1")
    cache.put_json(key, {"leaked": 123}, mode=ExecutionMode.DEV)

    blocked_read = cache.get_json(key, mode=ExecutionMode.BLIND_HOLDOUT)
    assert blocked_read.status == CacheStatus.CACHE_BYPASSED_BLIND_HOLDOUT
    assert blocked_read.value is None
    assert blocked_read.requires_independent_verification is True

    blocked_write = cache.put_json(key, {"holdout": 456}, mode=ExecutionMode.BLIND_HOLDOUT)
    assert blocked_write["status"] == CacheStatus.CACHE_WRITE_REFUSED_BLIND_HOLDOUT.value

    audit = cache.audit_counts()
    assert audit["hits"] == 0
    assert audit["blind_holdout_reads_blocked"] == 1
    assert audit["blind_holdout_writes_blocked"] == 1


def test_cas_corruption_detection_and_deterministic_recovery(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    key = _sample_key()
    stored = cache.put_json(key, {"ok": True}, mode=ExecutionMode.DEV)
    blob_sha = stored["blob_sha256"]
    blob_path = cache.blobs_dir / blob_sha[:2] / blob_sha
    blob_path.write_bytes(b'{"corrupted": true}\n')

    res = cache.get_json(key, mode=ExecutionMode.DEV)
    assert res.status == CacheStatus.CACHE_CORRUPT_RECOVERED
    assert res.value is None
    assert not blob_path.exists()
    assert len(list(cache.quarantine_dir.iterdir())) == 1
    assert cache.audit_counts()["corrupt_recovered"] == 1

    # Re-populating restores healthy state.
    cache.put_json(key, {"ok": True}, mode=ExecutionMode.DEV)
    assert cache.get_json(key, mode=ExecutionMode.DEV).status == CacheStatus.CACHE_HIT


def test_cas_path_traversal_ads_and_reserved_rejected() -> None:
    with pytest.raises(TamperDetectedError):
        _sample_key(namespace="../escape")
    with pytest.raises(TamperDetectedError):
        _sample_key(namespace="CON")
    with pytest.raises(TamperDetectedError):
        _sample_key(namespace="a:ads")


def test_cas_symlink_rejection(tmp_path: Path) -> None:
    cache = ContentAddressedCache(tmp_path / "cas")
    key = _sample_key()
    stored = cache.put_json(key, {"x": 1}, mode=ExecutionMode.DEV)
    bsha = stored["blob_sha256"]
    bpath = cache.blobs_dir / bsha[:2] / bsha
    target = tmp_path / "outside.json"
    target.write_text('{"x":1}\n', encoding="utf-8")
    bpath.unlink()
    try:
        bpath.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("BLOCKED_PLATFORM: OS symlink privilege unavailable")
    with pytest.raises(TamperDetectedError):
        cache.get_json(key, mode=ExecutionMode.DEV)


def test_cas_multiprocess_concurrent_access(tmp_path: Path) -> None:
    cdir = tmp_path / "cas_mp"
    ContentAddressedCache(cdir)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_cas_worker, args=(str(cdir), wid, 10)) for wid in range(3)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(timeout=60)
        assert pr.exitcode == 0
    assert ContentAddressedCache(cdir).audit_counts()["hits"] == 30


# ---------------------------------------------------------------------------
# 3. Resource Management v2
# ---------------------------------------------------------------------------


def test_resource_v2_honest_enforcement_and_budgets() -> None:
    rep = collect_memory_report(expected_cgroup_max_bytes=2147483648, probe_gpu=False)
    assert rep.rss_mib is not None and rep.rss_mib > 0.0
    if not sys.platform.startswith("linux"):
        # Bare Windows must NEVER claim hard cgroup v2 enforcement!
        assert rep.enforcement_level == "SOFTWARE_SELF_CAP_ONLY"
        assert rep.cgroup_max_bytes is None
        ctrl_2g = ResourceControllerV2(profile_host_2gib_cgroup())
        with pytest.raises(ResourceLimitError):
            ctrl_2g.verify_enforcement()

    # Non-pooled dual-T4 budgets (each T4 has 14,336 MiB usable after 2 GiB headroom).
    ctrl_gpu = ResourceControllerV2(profile_kaggle_dual_t4())
    with ctrl_gpu.reserve_gpu_vram("llm", device_index=0, vram_mib=9000.0):
        with ctrl_gpu.reserve_gpu_vram("eval", device_index=1, vram_mib=9000.0):
            snap = ctrl_gpu.snapshot()
            assert snap["active_vram_by_device_mib"]["gpu_0"] == 9000.0
            assert snap["active_vram_by_device_mib"]["gpu_1"] == 9000.0
        with pytest.raises(ResourceLimitError):
            with ctrl_gpu.reserve_gpu_vram("overflow", device_index=0, vram_mib=6000.0):
                pass
    # BF16 explicitly disabled on Turing sm_75 T4!
    assert all(not d.allow_bf16 for d in profile_kaggle_dual_t4().gpu_devices)

    # Zero eager torch import check in an isolated fresh subprocess
    # (torch may already be in sys.modules when later/earlier suites run in the same pytest process).
    probe_code = (
        "import sys; "
        "import amde.aim_ultra.contracts; "
        "import amde.aim_ultra.resource_v2; "
        "import amde.aim_ultra.ledger_wal; "
        "import amde.aim_ultra.discovery_loop; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported on core aim_ultra import'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_resource_v2_thread_oversubscription_guard() -> None:
    good = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "GOTO_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "TF_NUM_INTRAOP_THREADS": "1",
        "TF_NUM_INTEROP_THREADS": "1",
    }
    obs = verify_thread_caps(good, max_threads=4)
    assert obs["RAYON_NUM_THREADS"] == 2

    bad = dict(good)
    bad["RAYON_NUM_THREADS"] = "8"
    with pytest.raises(ResourceLimitError):
        verify_thread_caps(bad, max_threads=4)

    missing = dict(good)
    del missing["OMP_NUM_THREADS"]
    with pytest.raises(ResourceLimitError):
        verify_thread_caps(missing, max_threads=4, require_explicit=True)


# ---------------------------------------------------------------------------
# 4. Failure Atlas
# ---------------------------------------------------------------------------


def test_failure_atlas_rejects_success_and_persists_negative_evidence(tmp_path: Path) -> None:
    with pytest.raises(ContractValidationError):
        FailureRecord("f_bad", "PASSED", "comp", "RuntimeError", "bad")  # type: ignore[arg-type]
    with pytest.raises(ContractValidationError):
        FailureRecord("f_bad2", FailureCategory.FAILED, "comp", "SUCCESS", "bad")

    with WalEventLedger(tmp_path / "wal.sqlite") as ledger:
        atlas = FailureAtlas(tmp_path / "atlas.sqlite", ledger=ledger)
        r1 = FailureRecord("f1", FailureCategory.TIMEOUT, "worker", "TimeoutError", "exceeded 30s", task_family="fam_a")
        r2 = FailureRecord("f2", FailureCategory.BLOCKED_PLATFORM, "sandbox", "PlatformError", "no seccomp")
        out1 = atlas.record(r1)
        out2 = atlas.record(r2)
        assert out1["status"] == "RECORDED" and out1["ledger_seq"] == 1
        assert out2["status"] == "RECORDED" and out2["ledger_seq"] == 2
        assert atlas.record(r1)["status"] == "IDEMPOTENT_EXISTS"

        # Conflicting reuse of failure_id rejected.
        r1_conflict = FailureRecord("f1", FailureCategory.FAILED, "worker", "RuntimeError", "different")
        with pytest.raises(ContractValidationError):
            atlas.record(r1_conflict)

        summ = atlas.summary()
        assert summ["total"] == 2
        assert summ["by_category"] == {"BLOCKED_PLATFORM": 1, "TIMEOUT": 1}
        assert ledger.verify_chain_streaming()["count"] == 2


# ---------------------------------------------------------------------------
# 5. Evidence Custody Metadata Binding
# ---------------------------------------------------------------------------


def test_custody_metadata_strict_validation_and_historical_null_honesty(tmp_path: Path) -> None:
    import numpy as np
    from amde.aim_ultra.data import fingerprint_dataset

    vault = SealedHoldoutVault(tmp_path / "vault", max_access_per_key=1)
    with pytest.raises(HoldoutAccessError):
        vault.seal("missing_meta", {"x": 1}, role=AuthorityRole.HOLDOUT_CUSTODIAN, require_custody_metadata=True)
    with pytest.raises(HoldoutAccessError):
        # Raw caller-asserted strings WITHOUT verified DatasetFingerprint are rejected in strict mode!
        vault.seal(
            "raw_strings_only",
            {"x": 1},
            role=AuthorityRole.HOLDOUT_CUSTODIAN,
            materialized_sha256=_H_A,
            generator_family="fam_x",
            require_custody_metadata=True,
        )

    fp = fingerprint_dataset(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
        dataset_id="ds_m1_test",
        generator_family="v3_mech_stochastic",
    )
    vault.seal(
        "valid_ds",
        {"cases": [1, 2]},
        role=AuthorityRole.HOLDOUT_CUSTODIAN,
        fingerprint=fp,
        require_custody_metadata=True,
    )
    receipt = json.loads((tmp_path / "vault" / ".sealed_access.json").read_text(encoding="utf-8"))
    ver = verify_custody_receipt(
        receipt,
        require_binding=True,
        expected_materialized_sha256=fp.materialized_sha256,
        expected_generator_family="v3_mech_stochastic",
    )
    assert ver["valid"] is True
    assert ver["item_classifications"]["valid_ds"] == "COMPLETE_BINDING"

    # Historical frozen VCFE v2 receipt must classify honestly as HISTORICAL_NULL_METADATA (never invented!).
    v2_receipt_path = REPO_ROOT / "docs" / "research" / "vcfe_v2_evidence" / "vault_custody_receipt.json"
    if v2_receipt_path.is_file():
        v2_rec = json.loads(v2_receipt_path.read_text(encoding="utf-8"))
        strict_chk = verify_custody_receipt(v2_rec, require_binding=True)
        assert strict_chk["valid"] is False
        assert strict_chk["item_classifications"]["vcfe_holdout_v2"] == "INVALID_METADATA"

        hist_chk = verify_custody_receipt(v2_rec, require_binding=False)
        assert hist_chk["valid"] is True
        assert hist_chk["item_classifications"]["vcfe_holdout_v2"] == "HISTORICAL_NULL_METADATA"
