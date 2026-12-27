"""Round 5 Release Hardening, WAL O(N) Watermark, Survival EPV/Bonferroni & Categorical API tests.

Zero top-level heavy-ML or psutil imports (`PR-010`).
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.distributed import (
    LocalCasObjectStore,
    LocalPartitionedWalLog,
    WorkerResultArtifact,
)
from amde_v8.survival import SurvivalDiscoveryWorkflow


def test_round5_lazy_imports_clean() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.distributed, amde_v8.survival, amde_v8.discovery_engine; "
            "bad=[m for m in ('numpy','scipy','sklearn','torch','lightgbm','pandas','psutil') if m in sys.modules]; "
            "assert not bad, bad; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "OK"


def test_distributed_incremental_watermark_rebuild_and_corruption_guards(tmp_path: Path) -> None:
    store = LocalCasObjectStore(tmp_path / "cas")
    dig, _ = store.put_if_absent(b'{"r5":1}')
    log = LocalPartitionedWalLog(tmp_path / "wal")
    seq, head = log.get_head("coordinator")

    for k in range(15):
        art = WorkerResultArtifact(
            task_id=f"tk_{k}",
            worker_id="w0",
            partition_id=f"p{k % 3}",
            attempt=1,
            parent_head_seq=seq,
            parent_head_sha256=head,
            input_payload_sha256=dig,
            result_artifact_sha256=dig,
            status="OK",
            metrics={},
            elapsed_ms=0.1,
            created_at="2026-12-27T00:00:00Z",
        )
        out = log.commit_worker_result(art, object_store=store)
        assert out["status"] == "COMMITTED"
        seq, head = out["coordinator_head_seq"], out["coordinator_head_sha256"]

    # Steady-state watermark matches authoritative head.
    with closing(sqlite3.connect(str(log.dedup_db))) as conn:
        wm = conn.execute("SELECT last_reconciled_seq, last_reconciled_sha256 FROM dedup_meta WHERE id = 1").fetchone()
    assert wm == (15, head)

    # Wiping dedup DB cleanly rebuilds ALL 15 tasks incrementally from coordinator ledger.
    log.dedup_db.unlink()
    log2 = LocalPartitionedWalLog(tmp_path / "wal")
    dup = WorkerResultArtifact(
        task_id="tk_7",
        worker_id="w_retry",
        partition_id="p1",
        attempt=1,
        parent_head_seq=seq,
        parent_head_sha256=head,
        input_payload_sha256=dig,
        result_artifact_sha256=dig,
        status="OK",
        metrics={},
        elapsed_ms=0.2,
        created_at="2026-12-27T00:01:00Z",
    )
    assert log2.commit_worker_result(dup, object_store=store)["status"] == "DUPLICATE_IGNORED"

    # Simulated coordinator rollback behind watermark fails closed!
    with closing(sqlite3.connect(str(log2.dedup_db))) as conn, conn:
        conn.execute("UPDATE dedup_meta SET last_reconciled_seq = 99 WHERE id = 1")
    with pytest.raises(SecurityBoundaryError, match="rolled back"):
        log2.commit_worker_result(dup, object_store=store)

    # Simulated chain divergence at watermark fails closed!
    with closing(sqlite3.connect(str(log2.dedup_db))) as conn, conn:
        conn.execute(
            "UPDATE dedup_meta SET last_reconciled_seq = 15, last_reconciled_sha256 = ? WHERE id = 1",
            ("a" * 64,),
        )
    with pytest.raises(SecurityBoundaryError, match="divergence"):
        log2.commit_worker_result(dup, object_store=store)


def test_survival_bonferroni_multiplicity_and_epv_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    # Strong well-powered signal: n=180, ~120 events, p=4 (EPV ~ 30 >= 5).
    X = rng.normal(size=(180, 4))
    t = rng.exponential(np.exp(-1.1 * X[:, 0] + 0.8 * X[:, 1])) + 0.05
    e = (rng.uniform(size=180) < 0.78).astype(np.int64)
    rep = SurvivalDiscoveryWorkflow(tmp_path / "sig").run(X, t, e, run_id="sig", n_splits=4, seed=42)
    assert rep.verification_status == "VERIFIED"
    assert rep.discrimination_status == "PREDICTIVE_SIGNAL_ESTABLISHED"
    assert rep.medical_validity_status == "NOT_ESTABLISHED"
    ev = rep.discrimination_evidence
    assert ev is not None
    assert ev["multiplicity_method"] == "bonferroni_percentile_bootstrap"
    assert ev["n_models_compared"] == 3
    assert ev["boot_ci_lower"] > 0.50
    assert ev["events_per_variable"] >= 5.0

    # Under-powered high-dimensional noisy sample (n=24, p=8 => EPV < 5) must NOT claim ESTABLISHED.
    X_low = rng.normal(size=(24, 8))
    t_low = rng.exponential(2.0, size=24) + 0.1
    e_low = (rng.uniform(size=24) < 0.75).astype(np.int64)
    rep_low = SurvivalDiscoveryWorkflow(tmp_path / "low_epv").run(X_low, t_low, e_low, run_id="low", n_splits=3, seed=5)
    assert rep_low.discrimination_status in (
        "NO_DEMONSTRABLE_DISCRIMINATION",
        "UNCERTAIN_SIGNAL_CI_SPANS_CHANCE",
        "UNCERTAIN_LOW_EPV",
        "INSUFFICIENT_PAIRS",
    )
    assert rep_low.medical_validity_status == "NOT_ESTABLISHED"


def test_adaptive_engine_explicit_categorical_metadata_and_nominal_onehot(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 240
    # Non-monotonic nominal column (0,2 -> class 1; 1,3 -> class 0).
    cat = rng.integers(0, 4, size=n).astype(np.float64)
    xnum = rng.normal(size=(n, 3))
    eff = np.where((cat == 0) | (cat == 2), 2.5, -2.5)
    X = np.column_stack([cat, xnum])
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(eff + 0.4 * xnum[:, 0])))).astype(np.int64)

    eng = AdaptiveDiscoveryEngine(tmp_path / "cat_ws")
    # Invalid metadata rejected cleanly.
    with pytest.raises(ValidationError):
        eng.discover_tabular(X[:160], y[:160], categorical_indices=[99], run_id="bad1", time_budget_s=10.0)
    with pytest.raises(ValidationError):
        eng.discover_tabular(X[:160], y[:160], categorical_indices=[True], run_id="bad2", time_budget_s=10.0)  # type: ignore[list-item]
    with pytest.raises(ValidationError):
        eng.discover_tabular(X[:160], y[:160], categorical_kinds={0: "invalid"}, run_id="bad3", time_budget_s=10.0)

    # Valid nominal declaration with feature evolution enabled: nominal col excluded from continuous ops + one-hot encoded + VERIFIED!
    rep = AdaptiveDiscoveryEngine(tmp_path / "cat_ok").discover_tabular(
        X[:180],
        y[:180],
        X_test=X[180:],
        y_test=y[180:],
        task="classification",
        run_id="cat-ok",
        time_budget_s=20.0,
        seed=19,
        execution_profile="extreme_performance",
        include_optional_gbdt=False,
        categorical_kinds={0: "nominal"},
    )
    assert rep.verification_status == "VERIFIED"
    assert rep.test_metrics["accuracy"] >= 0.80
    assert rep.verification_receipt is not None and rep.verification_receipt["verdict"] == "VERIFIED"
    # Verify feature evolution recipes NEVER mutated column 0 (declared nominal).
    assert rep.feature_evolution_summary is not None
    for rec in rep.feature_evolution_summary["recipes"]:
        for formula in rec["formulas"]:
            assert "x0" not in formula

    # Sentinel-collision check: literal -999999.0 nominal code must stay distinct from NaN.
    from amde_v8.discovery_engine import _apply_nominal_onehot_fold

    X_col = np.array([[-999999.0], [np.nan], [0.0]], dtype=np.float64)
    oh_tr, _ = _apply_nominal_onehot_fold(X_col, X_col, [0])
    assert oh_tr.shape == (3, 3)  # 3 distinct categories, NOT collapsed to 2!
