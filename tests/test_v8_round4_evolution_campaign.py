"""Round 4 & Full-Spectrum Evolution Campaign regression, contract, and adversarial tests.

Zero top-level heavy-ML or psutil imports (`PR-010`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.distributed import (
    GENESIS_HASH,
    BackendUnavailableError,
    ConflictError,
    LocalCasObjectStore,
    LocalMultiProcessCoordinator,
    LocalPartitionedWalLog,
    RayExecutorAdapter,
    RedisQueueAdapter,
    S3ObjectStoreAdapter,
    SlurmExecutorAdapter,
    WorkerResultArtifact,
    list_distributed_backends,
)
from amde_v8.execution_profiles import (
    DeterminismClass,
    ExecutionProfileSpec,
    allocate_sequential_budgets,
    detect_process_resources,
    extreme_performance_profile,
    governed_deterministic_profile,
    resolve_effective_threads,
    resolve_execution_profile,
)
from amde_v8.feature_evolution import (
    apply_feature_evolution,
    compute_train_medians,
    fit_feature_evolution,
)
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.stacking import StackedEnsembleConfig, evaluate_crossfitted_stacking
from amde_v8.survival import (
    KaplanMeierEstimator,
    RegularizedCoxPH,
    SurvivalDiscoveryWorkflow,
    WeibullAFT,
    build_landmark_cohort,
    build_landmark_cohort_from_wide,
    harrell_c_index,
    harrell_c_index_detailed,
    integrated_brier_score_ipcw,
    uno_ipcw_c_index,
)


def test_round4_modules_lazy_import_clean() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.execution_profiles, amde_v8.feature_evolution, "
            "amde_v8.stacking, amde_v8.distributed, amde_v8.survival, amde_v8.discovery_engine; "
            "bad=[m for m in ('numpy','scipy','sklearn','torch','lightgbm','xgboost','catboost','pandas','psutil','ray','boto3','redis') if m in sys.modules]; "
            "assert not bad, bad; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "OK"


# ---- 1. Survival & Longitudinal Hardening ----


def test_landmark_schema_rejects_missing_or_none_values_and_negative_times() -> None:
    # Missing "values" key must fail closed by default.
    with pytest.raises(ValidationError, match="values"):
        build_landmark_cohort(
            ["p1"],
            [120.0],
            [1],
            [{"patient_id": "p1", "time": 10.0}],
            landmark_time=99.0,
            feature_keys=["m"],
        )
    # Explicit None "values" must fail closed.
    with pytest.raises(ValidationError, match="None"):
        build_landmark_cohort(
            ["p1"],
            [120.0],
            [1],
            [{"patient_id": "p1", "time": 10.0, "values": None}],
            landmark_time=99.0,
            feature_keys=["m"],
        )
    # Negative longitudinal timestamp rejected.
    with pytest.raises(ValidationError, match="Negative"):
        build_landmark_cohort(
            ["p1"],
            [120.0],
            [1],
            [{"patient_id": "p1", "time": -5.0, "values": {"m": 1.0}}],
            landmark_time=99.0,
            feature_keys=["m"],
        )
    # Cross-type patient ID collision (1 vs 1.0) rejected.
    with pytest.raises(ValidationError, match="collision"):
        build_landmark_cohort([1, 1.0], [120.0, 130.0], [1, 0], [], landmark_time=99.0, feature_keys=["m"])
    # Numerical slope rejected on categorical/binary features.
    with pytest.raises(ValidationError, match="categorical"):
        build_landmark_cohort(
            ["p1"],
            [120.0],
            [1],
            [{"patient_id": "p1", "time": 10.0, "values": {"sex": 1.0}}],
            landmark_time=99.0,
            feature_keys=["sex"],
            dynamics=("last", "slope"),
            feature_types={"sex": "categorical"},
        )


def test_landmark_wide_long_parity_dup_policies_boundary_and_rich_dynamics() -> None:
    long_recs = [
        {"patient_id": "p1", "time": 0.0, "values": {"m": 10.0}},
        {"patient_id": "p1", "time": 50.0, "values": {"m": 20.0}},
        {"patient_id": "p1", "time": 50.0, "values": {"m": 30.0}},  # duplicate timestamp
        {"patient_id": "p1", "time": 99.0, "values": {"m": 40.0}},  # exact boundary
        {"patient_id": "p1", "time": 110.0, "values": {"m": 9999.0}},  # post-landmark
        {"patient_id": "ghost", "time": 10.0, "values": {"m": 5.0}},  # unknown PID
    ]
    wide_rows = [
        {"pid": "p1", "t": 0.0, "m": 10.0},
        {"pid": "p1", "t": 50.0, "m": 20.0},
        {"pid": "p1", "t": 50.0, "m": 30.0},
        {"pid": "p1", "t": 99.0, "m": 40.0},
        {"pid": "p1", "t": 110.0, "m": 9999.0},
        {"pid": "ghost", "t": 10.0, "m": 5.0},
    ]
    dyns = ("first", "last", "count", "delta", "slope", "min", "max", "mean", "median", "std", "interval_mean", "time_since_last", "missing_flag")
    c_long = build_landmark_cohort(
        ["p1"], [200.0], [1], long_recs,
        landmark_time=99.0, feature_keys=["m"], duplicate_timestamp_policy="mean", dynamics=dyns,
    )
    c_wide = build_landmark_cohort_from_wide(
        ["p1"], [200.0], [1], wide_rows,
        patient_id_col="pid", time_col="t", landmark_time=99.0, feature_keys=["m"],
        duplicate_timestamp_policy="mean", dynamics=dyns,
    )
    assert c_long["features"] == c_wide["features"]
    assert c_long["feature_columns"] == c_wide["feature_columns"]
    assert c_long["duplicate_timestamp_count"] == 1
    assert c_long["unknown_patient_records_dropped"] == 1
    assert c_long["post_landmark_records_dropped"] == 1
    assert c_long["medical_validity_status"] == "NOT_ESTABLISHED"

    row = dict(zip(c_long["feature_columns"], c_long["features"][0], strict=True))
    assert math.isclose(row["m_first_le_99"], 10.0)
    assert math.isclose(row["m_last_le_99"], 40.0)
    assert math.isclose(row["m_count_le_99"], 3.0)  # t=0, mean(50), 99
    assert math.isclose(row["m_delta_le_99"], 30.0)
    assert math.isclose(row["m_time_since_last_le_99"], 0.0)
    assert math.isclose(row["m_missing_flag_le_99"], 0.0)
    # Exact OLS slope over (0,10), (50,25), (99,40): ~0.30303
    assert math.isclose(row["m_slope_le_99"], 30.0 / 99.0, abs_tol=1e-4)

    # duplicate_timestamp_policy="error" must fail.
    with pytest.raises(ValidationError, match="Duplicate timestamp"):
        build_landmark_cohort(
            ["p1"], [200.0], [1], long_recs,
            landmark_time=99.0, feature_keys=["m"], duplicate_timestamp_policy="error",
        )

    # include_boundary=False excludes t=99.0 measurement.
    c_excl = build_landmark_cohort(
        ["p1"], [200.0], [1], long_recs,
        landmark_time=99.0, feature_keys=["m"], duplicate_timestamp_policy="last", include_boundary=False,
    )
    assert math.isclose(c_excl["features"][0][0], 30.0)
    assert c_excl["post_landmark_records_dropped"] == 2


def test_survival_degeneracy_diagnostics_grouping_and_metric_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # All-NaN, all-zero, zero-column feature matrices must be flagged DEGENERATE_INPUT (and rejected in strict mode).
    ts = rng.exponential(2.0, size=40) + 0.1
    ev = (rng.uniform(size=40) < 0.75).astype(np.int64)
    for tag, X_bad in (
        ("all_nan", np.full((40, 3), np.nan)),
        ("constant", np.ones((40, 3))),
        ("zero_cols", np.zeros((40, 0))),
    ):
        rep = SurvivalDiscoveryWorkflow(tmp_path / f"deg_{tag}").run(X_bad, ts, ev, run_id=f"deg-{tag}", n_splits=3)
        assert rep.verification_status == "VERIFIED"  # computation replayed identically
        assert rep.discrimination_status == "DEGENERATE_INPUT"  # NOT disguised as predictive signal!
        assert rep.medical_validity_status == "NOT_ESTABLISHED"
        with pytest.raises(ValidationError):
            SurvivalDiscoveryWorkflow(tmp_path / f"deg_s_{tag}").run(
                X_bad, ts, ev, run_id=f"deg-s-{tag}", reject_degenerate_features=True
            )

    # Negative l2 & bool inputs rejected.
    with pytest.raises(ValidationError):
        RegularizedCoxPH(l2=-1.0)
    with pytest.raises(ValidationError):
        WeibullAFT(l2=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        KaplanMeierEstimator().fit([True, 2.0], [1, 0])
    with pytest.raises(ValidationError):
        integrated_brier_score_ipcw([1.0, 2.0], [1, 0], [1.0, 2.0], [1, 0], [[0.5, 0.4], [0.5, 0.4]], [-1.0, 1.0])
    with pytest.raises(ValidationError):
        integrated_brier_score_ipcw([1.0, 2.0], [1, 0], [], [], np.zeros((0, 2)), [0.5, 1.0])

    # Detailed C-index exposes zero pairs, constant score, and orientation reversal (1 - C).
    zero_det = harrell_c_index_detailed([1.0, 2.0, 3.0], [0, 0, 0], [0.1, 0.2, 0.3])
    assert zero_det["status"] == "NO_COMPARABLE_PAIRS" and zero_det["comparable_pairs"] == 0
    assert harrell_c_index([1.0, 2.0, 3.0], [0, 0, 0], [0.1, 0.2, 0.3]) == 0.5
    const_det = harrell_c_index_detailed([1.0, 2.0, 3.0], [1, 1, 0], [1.0, 1.0, 1.0])
    assert const_det["status"] == "CONSTANT_RISK_SCORE" and const_det["constant_risk_score"] is True
    c_fwd = harrell_c_index([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 0], [4.0, 3.0, 2.0, 1.0])
    c_rev = harrell_c_index([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 0], [-4.0, -3.0, -2.0, -1.0])
    assert math.isclose(c_fwd + c_rev, 1.0, abs_tol=1e-12)

    uno_det = uno_ipcw_c_index([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 0], [1.0, 2.0, 3.0], [1, 0, 1], [0.5, 0.5, 0.5], tau=10.0)
    assert uno_det["tau_exceeds_train_max"] is True and uno_det["constant_risk_score"] is True

    # Pure noise control: NO_DEMONSTRABLE_DISCRIMINATION.
    X_noise = rng.normal(0.0, 1.0, size=(200, 4))
    t_noise = rng.exponential(2.0, size=200) + 0.1
    e_noise = (rng.uniform(size=200) < 0.7).astype(np.int64)
    rep_ns = SurvivalDiscoveryWorkflow(tmp_path / "ns").run(X_noise, t_noise, e_noise, run_id="ns", n_splits=4, seed=9)
    assert rep_ns.verification_status == "VERIFIED"
    assert rep_ns.discrimination_status == "NO_DEMONSTRABLE_DISCRIMINATION"

    # Patient-grouped CV (repeated group IDs).
    groups = [f"pat_{i // 2}" for i in range(60)]
    X_g = rng.normal(0.0, 1.0, size=(60, 3))
    t_g = rng.exponential(np.exp(-0.8 * X_g[:, 0])) + 0.1
    e_g = (rng.uniform(size=60) < 0.8).astype(np.int64)
    rep_g = SurvivalDiscoveryWorkflow(tmp_path / "grp").run(X_g, t_g, e_g, groups=groups, run_id="grp", n_splits=3, seed=7)
    assert rep_g.verification_status == "VERIFIED"
    assert rep_g.replay_spec is not None and rep_g.replay_spec["split_spec"]["method"] == "GroupEventStratifiedKFold"


# ---- 2. Execution Profiles & Resource Intelligence ----


def test_execution_profiles_preserve_strict_verification_and_sequential_budgets() -> None:
    d_prof = governed_deterministic_profile()
    e_prof = extreme_performance_profile()
    assert d_prof.name == "governed_deterministic"
    assert e_prof.name == "extreme_performance"
    assert d_prof.enable_feature_evolution is False and e_prof.enable_feature_evolution is True
    assert d_prof.verification_policy == "strict" and e_prof.verification_policy == "strict"
    assert e_prof.determinism_class in (DeterminismClass.NUMERICALLY_EQUIVALENT, DeterminismClass.NONDETERMINISTIC)

    with pytest.raises(ValidationError, match="strict"):
        ExecutionProfileSpec(verification_policy="relaxed")
    with pytest.raises(ValidationError, match="require_independent_replay"):
        ExecutionProfileSpec(require_independent_replay=False)

    budgets = allocate_sequential_budgets(10.0, e_prof)
    assert sum(budgets.values()) <= 10.0 + 1e-3
    assert budgets["feature_evo"] > 0.0 and budgets["stack"] > 0.0

    snap = detect_process_resources(allow_gpu=False)
    assert snap.usable_affinity_cpus >= 1 and snap.allocated_max_threads >= 1
    assert resolve_effective_threads(d_prof, requested_n_jobs=None, n_rows=200, n_feats=10, resources=snap) == 1
    assert resolve_effective_threads(e_prof, requested_n_jobs=2, n_rows=5000, n_feats=20, resources=snap) <= 2

    e_dis = resolve_execution_profile("extreme_performance", pruning_policy="disabled")
    assert e_dis.pruning_policy == "disabled" and e_dis.screen_budget_frac == 0.0


# ---- 3. Feature Evolution & Multi-Layer Stacking ----


def test_feature_evolution_discovers_interaction_without_leakage_or_binary_mutation() -> None:
    rng = np.random.default_rng(7)
    n = 240
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    b = rng.integers(0, 2, size=n).astype(np.float64)
    X = np.column_stack([x0, x1, b])
    y = x0 * x1 + 0.05 * rng.normal(size=n)
    evo = fit_feature_evolution(X, y, max_generated_features=4, max_depth=3, seed=42)
    assert len(evo.selected) >= 1
    assert 2 not in evo.numeric_indices  # binary column excluded from continuous mutation
    assert all(s.train_score > 0.3 for s in evo.selected)
    # Deterministic replay with identical seed.
    evo2 = fit_feature_evolution(X, y, max_generated_features=4, max_depth=3, seed=42)
    assert evo.recipe_sha256 == evo2.recipe_sha256
    meds = compute_train_medians(X)
    X_aug = apply_feature_evolution(X, evo, medians=meds)
    assert X_aug.shape == (n, 3 + len(evo.selected))


def test_crossfitted_stacking_acceptance_gate_and_crash_free_clf() -> None:
    rng = np.random.default_rng(31)
    n = 180
    y = rng.integers(0, 2, size=n)
    splits = [(np.asarray([i for i in range(n) if i % 3 != f]), np.asarray([i for i in range(n) if i % 3 == f])) for f in range(3)]
    # Complementary calibrated/uncalibrated base models where log-prob meta-learner can improve.
    p_true = np.where(y == 1, 0.85, 0.15)
    m1 = np.clip(p_true + rng.normal(0, 0.12, n), 0.05, 0.95)
    m2 = np.clip(0.5 + 0.25 * (p_true - 0.5) + rng.normal(0, 0.08, n), 0.05, 0.95)
    oof = {
        "m1": np.column_stack([1.0 - m1, m1]),
        "m2": np.column_stack([1.0 - m2, m2]),
    }
    res = evaluate_crossfitted_stacking(
        task="classification",
        members=["m1", "m2"],
        oof_by_member=oof,
        y_true=y,
        splits=splits,
        n_classes=2,
        config=StackedEnsembleConfig(max_layers=2, l2=1.0),
        best_single_score=0.35,
        caruana_score=0.35,
    )
    assert "accepted" in res and res["layers_evaluated"] >= 1
    if res["accepted"]:
        pred = res["predict_test_fn"](oof)
        assert pred.shape == (n, 2)
    with pytest.raises(ValidationError):
        StackedEnsembleConfig(meta_kind="unsupported")  # type: ignore[arg-type]


# ---- 4. AdaptiveDiscoveryEngine Integration + KnowledgeAtlas + CLI ----


def test_adaptive_engine_extreme_profile_disabled_pruning_and_transfer_priors(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    n = 140
    X = rng.normal(size=(n, 5))
    y = ((X[:, 0] * X[:, 1] + 0.4 * X[:, 2]) > 0.0).astype(np.int64)
    atlas_db = tmp_path / "shared_atlas.sqlite3"

    # Run 1 on dataset A (populates verified transfer prior in shared atlas).
    eng1 = AdaptiveDiscoveryEngine(tmp_path / "ws1")
    r1 = eng1.discover_tabular(
        X[:100], y[:100], X_test=X[100:], y_test=y[100:],
        task="classification", run_id="r4-run-a", dataset_id="ds_a",
        time_budget_s=20.0, seed=17,
        execution_profile="extreme_performance",
        pruning_policy="disabled",
        include_optional_gbdt=False,
        knowledge_atlas_path=atlas_db,
    )
    assert r1.verification_status == "VERIFIED"
    assert r1.execution_profile == "extreme_performance"
    assert r1.pruning_policy == "disabled"
    assert r1.halving_history == ()
    assert r1.feature_evolution_summary is not None and r1.feature_evolution_summary["fold_local"] is True
    assert r1.stacking_summary is not None
    assert r1.phase_budgets_s is not None and sum(r1.phase_budgets_s.values()) <= 20.0 + 1e-3
    assert r1.phase_timings_ms is not None and "oof" in r1.phase_timings_ms

    # Same dataset SHA must NEVER self-leak priors.
    with KnowledgeAtlas(atlas_db) as atlas:
        fp_a = KnowledgeAtlas.compute_dataset_fingerprint(task="classification", n_rows=100, n_feats=5, n_classes=2)
        self_priors = atlas.retrieve_transfer_priors(fingerprint=fp_a, exclude_dataset_sha256=r1.dataset_sha256)
        assert self_priors["compatible_verified_sources"] == []
        # Different compatible dataset receives advisory prior.
        other_priors = atlas.retrieve_transfer_priors(fingerprint=fp_a, exclude_dataset_sha256="0" * 64)
        assert other_priors["advisory_only"] is True
        assert f"exp:r4-run-a:{r1.dataset_sha256[:12]}" in other_priors["compatible_verified_sources"]
        assert len(other_priors["suggested_members"]) >= 1
        assert len(atlas.list_edges(edge_kind="DERIVED_FROM")) >= 1
        assert len(atlas.neighbors(f"exp:r4-run-a:{r1.dataset_sha256[:12]}")) >= 1
        # Different class cardinality (20-class) must NOT match 2-class prior.
        fp_20 = KnowledgeAtlas.compute_dataset_fingerprint(task="classification", n_rows=100, n_feats=5, n_classes=20)
        assert atlas.retrieve_transfer_priors(fingerprint=fp_20, exclude_dataset_sha256="1" * 64)["compatible_verified_sources"] == []


def test_cli_distributed_status_and_extreme_profile_flag(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, "-m", "amde_v8.cli", "distributed-status"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    doc = json.loads(res.stdout)
    names = {b["backend"] for b in doc["backends"]}
    assert "local_cas_multiprocess" in names and "ray" in names and "slurm" in names

    # Write tiny numeric CSV and run CLI discover --engine adaptive --pruning-policy disabled.
    rng = np.random.default_rng(5)
    csv_p = tmp_path / "mini.csv"
    lines = ["x0,x1,x2,y"]
    for _ in range(40):
        x0, x1, x2 = rng.normal(size=3)
        y = 1 if (x0 + 0.5 * x1 > 0.0) else 0
        lines.append(f"{x0:.4f},{x1:.4f},{x2:.4f},{y}")
    csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_d = tmp_path / "cli_out"
    res2 = subprocess.run(
        [
            sys.executable, "-m", "amde_v8.cli", "discover",
            "--csv", str(csv_p), "--target", "y", "--task", "classification",
            "--out", str(out_d), "--engine", "adaptive",
            "--execution-profile", "governed_deterministic",
            "--pruning-policy", "disabled", "--time-budget-s", "15",
        ],
        capture_output=True, text=True, check=True, timeout=45,
    )
    rep = json.loads(res2.stdout)
    assert rep["verification_status"] == "VERIFIED"
    assert rep["pruning_policy"] == "disabled"
    assert rep["execution_profile"] == "governed_deterministic"


# ---- 5. Distributed Consistency, Restart-Safe Idempotency & Honest Unavailable Backends ----


def test_distributed_cas_wal_restart_safe_dedup_and_multiprocess_coordinator(tmp_path: Path) -> None:
    store = LocalCasObjectStore(tmp_path / "cas")
    d1, created1 = store.put_if_absent(b'{"a":1}')
    d2, created2 = store.put_if_absent(b'{"a":1}')
    assert d1 == d2 and created1 is True and created2 is False
    assert d1 in store.list_digests()

    log = LocalPartitionedWalLog(tmp_path / "wal")
    s0, h0 = log.get_head("coordinator")
    assert (s0, h0) == (0, GENESIS_HASH)
    c1 = log.cas_commit(expected_seq=0, expected_head_sha256=GENESIS_HASH, new_event_id="e1", new_artifact_sha256=d1, payload={"k": 1})
    assert c1["seq"] == 1
    with pytest.raises(ConflictError):
        log.cas_commit(expected_seq=0, expected_head_sha256=GENESIS_HASH, new_event_id="e2", new_artifact_sha256=d1, payload={"k": 2})

    # Stale worker rejected, non-OK rejected, missing CAS rejected, duplicate rejected EVEN AFTER restart!
    cur_seq, cur_head = log.get_head("coordinator")
    stale_art = WorkerResultArtifact(
        task_id="t_stale", worker_id="w0", partition_id="p0", attempt=1,
        parent_head_seq=0, parent_head_sha256=GENESIS_HASH,
        input_payload_sha256=d1, result_artifact_sha256=d1, status="OK",
        metrics={}, elapsed_ms=1.0, created_at="2026-12-27T00:00:00Z",
    )
    assert log.commit_worker_result(stale_art, object_store=store)["status"] == "STALE_REJECTED"

    err_art = WorkerResultArtifact(
        task_id="t_err", worker_id="w0", partition_id="p0", attempt=1,
        parent_head_seq=cur_seq, parent_head_sha256=cur_head,
        input_payload_sha256=d1, result_artifact_sha256=d1, status="ERROR",
        metrics={}, elapsed_ms=1.0, created_at="2026-12-27T00:00:00Z",
    )
    assert log.commit_worker_result(err_art, object_store=store)["status"] == "REJECTED_NON_OK_RESULT"

    missing_art = WorkerResultArtifact(
        task_id="t_miss", worker_id="w0", partition_id="p0", attempt=1,
        parent_head_seq=cur_seq, parent_head_sha256=cur_head,
        input_payload_sha256=d1, result_artifact_sha256="f" * 64, status="OK",
        metrics={}, elapsed_ms=1.0, created_at="2026-12-27T00:00:00Z",
    )
    with pytest.raises(SecurityBoundaryError):
        log.commit_worker_result(missing_art, object_store=store)

    ok_art = WorkerResultArtifact(
        task_id="t_ok", worker_id="w0", partition_id="p0", attempt=1,
        parent_head_seq=cur_seq, parent_head_sha256=cur_head,
        input_payload_sha256=d1, result_artifact_sha256=d1, status="OK",
        metrics={}, elapsed_ms=1.0, created_at="2026-12-27T00:00:00Z",
    )
    assert log.commit_worker_result(ok_art, object_store=store)["status"] == "COMMITTED"
    # Fresh instance simulating process restart (empty in-memory seen set).
    log_restarted = LocalPartitionedWalLog(tmp_path / "wal")
    assert log_restarted.commit_worker_result(ok_art, object_store=store)["status"] == "DUPLICATE_IGNORED"
    assert log_restarted.verify_all()["ok"] is True

    # Real local multi-process batch.
    coord = LocalMultiProcessCoordinator(tmp_path / "mp_ws", max_workers=2)
    batch = coord.run_batch([
        ("task_a", "part_0", "sum_squares", {"values": [1, 2, 3]}),
        ("task_b", "part_1", "digest_echo", {"x": "hello"}),
    ])
    assert batch["status"] == "OK" and batch["committed"] == 2
    assert batch["wal_verification"]["ok"] is True
    assert batch["scale_qualification"] == "LOCAL_MULTIPROCESS_VERIFIED_ONLY"

    # Optional external adapters report unqualified status honestly (never fake mocks).
    backends = {b["backend"]: b for b in list_distributed_backends()}
    assert backends["local_cas_multiprocess"]["available"] is True
    for cls in (RayExecutorAdapter, SlurmExecutorAdapter, RedisQueueAdapter, S3ObjectStoreAdapter):
        p = cls().probe()
        assert p["qualification_status"] == "INTERFACE_READY_UNQUALIFIED_NO_CLUSTER"
    with pytest.raises(BackendUnavailableError):
        RayExecutorAdapter().execute({})
    with pytest.raises(BackendUnavailableError):
        SlurmExecutorAdapter().execute({})


def test_reviewer_q_adversarial_regressions(tmp_path: Path) -> None:
    """Explicit regression guards for every HIGH/CRIT defect surfaced by Reviewer Q."""
    import concurrent.futures

    # 1. Cross-instance CAS race prevented by cross-process file lock.
    d_store = LocalCasObjectStore(tmp_path / "race_cas")
    dig, _ = d_store.put_if_absent(b'{"race":1}')
    log_a = LocalPartitionedWalLog(tmp_path / "race_wal")
    log_b = LocalPartitionedWalLog(tmp_path / "race_wal")

    def _attempt(lg: LocalPartitionedWalLog, eid: str) -> str:
        try:
            lg.cas_commit(expected_seq=0, expected_head_sha256=GENESIS_HASH, new_event_id=eid, new_artifact_sha256=dig, payload={"eid": eid})
            return "COMMITTED"
        except ConflictError:
            return "CONFLICT"

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted([pool.submit(_attempt, log_a, "ev1").result(), pool.submit(_attempt, log_b, "ev2").result()])
    assert outcomes == ["COMMITTED", "CONFLICT"]

    # 2. Layer-2 stacking does NOT leak target noise via outer oof_l1 reuse!
    rng = np.random.default_rng(0)
    n = 120
    y_noise = rng.normal(size=n)
    splits = [(np.asarray([i for i in range(n) if i % 4 != f]), np.asarray([i for i in range(n) if i % 4 == f])) for f in range(4)]
    st_noise = evaluate_crossfitted_stacking(
        task="regression",
        members=["m1", "m2"],
        oof_by_member={"m1": np.zeros(n), "m2": np.ones(n)},
        y_true=y_noise,
        splits=splits,
        config=StackedEnsembleConfig(max_layers=2, l2=1.0),
        best_single_score=float(np.std(y_noise)),
        caruana_score=float(np.std(y_noise)),
    )
    assert st_noise["accepted"] is False

    # 3. Non-0..K-1 class labels ([-1, 1]) handled cleanly without aliasing.
    y_pm = np.asarray([-1 if i % 2 == 0 else 1 for i in range(n)])
    oof_pm = {
        "m1": np.column_stack([np.where(y_pm == -1, 0.8, 0.2), np.where(y_pm == 1, 0.8, 0.2)]),
        "m2": np.column_stack([np.where(y_pm == -1, 0.7, 0.3), np.where(y_pm == 1, 0.7, 0.3)]),
    }
    st_pm = evaluate_crossfitted_stacking(
        task="classification",
        members=["m1", "m2"],
        oof_by_member=oof_pm,
        y_true=y_pm,
        splits=splits,
        n_classes=2,
        best_single_score=0.5,
        caruana_score=0.5,
    )
    assert st_pm["l1_oof_score"] > 0.01  # never aliased to 0.0

    # 4. Feature evolution: fails closed without medians & rejects linear clones on pure linear y.
    x0 = rng.normal(size=200)
    x1 = rng.normal(size=200)
    x2 = rng.normal(size=200)
    X_lin = np.column_stack([x0, x1, x2])
    y_lin = x0 + 0.01 * rng.normal(size=200)
    evo_lin = fit_feature_evolution(X_lin, y_lin, seed=42)
    assert evo_lin.selected == ()  # zero spurious transforms of x0!
    evo_nl = fit_feature_evolution(X_lin, x0 * x1, seed=42)
    with pytest.raises(ValidationError, match="medians"):
        apply_feature_evolution(X_lin, evo_nl, medians=None)

    # 5. Multiclass feature evolution invariant to class integer permutation!
    X_mc = rng.normal(size=(180, 4))
    y_mc = np.where(X_mc[:, 0] > 0.5, 0, np.where(X_mc[:, 1] > 0.3, 1, 2)).astype(np.float64)
    remap = {0: 2, 1: 0, 2: 1}
    y_mc_perm = np.asarray([remap[int(v)] for v in y_mc], dtype=np.float64)
    e_mc1 = fit_feature_evolution(X_mc, y_mc, task="multiclass", seed=11)
    e_mc2 = fit_feature_evolution(X_mc, y_mc_perm, task="multiclass", seed=11)
    assert [s.formula for s in e_mc1.selected] == [s.formula for s in e_mc2.selected]

    # 6. ExecutionProfileSpec rejects garbage cpu_budget/gpu_budget & rescales custom fractions cleanly.
    with pytest.raises(ValidationError, match="cpu_budget"):
        ExecutionProfileSpec(cpu_budget="invalid_garbage")
    custom = ExecutionProfileSpec(
        screen_budget_frac=0.0, feature_evo_budget_frac=0.30, oof_budget_frac=0.25, stack_budget_frac=0.25, refit_reserve_frac=0.20,
    )
    rescaled = resolve_execution_profile(custom, pruning_policy="delayed")
    assert rescaled.screen_budget_frac >= 0.10
    assert sum(allocate_sequential_budgets(0.3333, rescaled).values()) <= 0.3333 + 1e-12

    # 7. Survival: np.bool_ rejected in landmark, Uno ESS excludes censored rows, tiny noise not claimed ESTABLISHED.
    with pytest.raises(ValidationError):
        build_landmark_cohort(["p1"], [10.0], [1], [], landmark_time=np.bool_(True), feature_keys=[])  # type: ignore[arg-type]
    u_base = uno_ipcw_c_index([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 0], [1.0, 2.0, 3.0], [1, 0, 1], [0.9, 0.2, 0.4], tau=5.0)
    u_extra = uno_ipcw_c_index([1.0, 2.0, 3.0, 4.0], [1, 0, 1, 0], [1.0, 2.0, 3.0, 20.0, 25.0], [1, 0, 1, 0, 0], [0.9, 0.2, 0.4, 0.1, 0.1], tau=5.0)
    assert u_base["g_clipped_count"] == u_extra["g_clipped_count"]
    assert u_base["weight_ess"] == u_extra["weight_ess"]

    # 8. CLI rejects adaptive-only flags with --engine pipeline.
    csv_p = tmp_path / "p_check.csv"
    csv_p.write_text("x0,x1,y\n" + "\n".join(f"{i*0.1},{i*0.2},{i%2}" for i in range(12)) + "\n", encoding="utf-8")
    bad_cli = subprocess.run(
        [sys.executable, "-m", "amde_v8.cli", "discover", "--csv", str(csv_p), "--target", "y", "--task", "classification", "--out", str(tmp_path / "p_out"), "--engine", "pipeline", "--enable-stacking"],
        capture_output=True, text=True, timeout=15,
    )
    assert bad_cli.returncode == 2

    # 9. Nondeterministic GPU profile uses valid `nondeterministic_bounded` TolerancePolicy (Q-04).
    r_nd = AdaptiveDiscoveryEngine(tmp_path / "nd_ws").discover_tabular(
        X_mc[:60], np.where(X_mc[:60, 0] > 0.0, 1, 0),
        task="classification", run_id="r-nd", time_budget_s=15.0,
        execution_profile=extreme_performance_profile(allow_gpu=True, pruning_policy="disabled"),
        include_optional_gbdt=False,
    )
    assert r_nd.verification_status == "VERIFIED"
    assert r_nd.verification_receipt is not None
    assert r_nd.verification_receipt["verdict"] == "VERIFIED"
    assert r_nd.determinism_class == "NONDETERMINISTIC"

    # 10. Crash 1->2 retry by a DIFFERENT worker_id with identical artifact succeeds (Q-01).
    from amde_v75.ledger import WalEventLedger
    c_store = LocalCasObjectStore(tmp_path / "retry_cas")
    r_dig, _ = c_store.put_if_absent(b'{"retry":1}')
    c_log = LocalPartitionedWalLog(tmp_path / "retry_wal")
    p_db = c_log.partition_db_path("p0")
    art_w1 = WorkerResultArtifact(
        task_id="t_r1", worker_id="w_old", partition_id="p0", attempt=1,
        parent_head_seq=0, parent_head_sha256=GENESIS_HASH,
        input_payload_sha256=r_dig, result_artifact_sha256=r_dig, status="OK",
        metrics={}, elapsed_ms=1.0, created_at="2026-12-27T00:00:00Z",
    )
    with WalEventLedger(p_db) as p_led:
        p_led.append(
            art_w1.event_id(),
            "WORKER_RESULT_RECORDED",
            {
                "task_id": "t_r1", "partition_id": "p0", "attempt": 1,
                "input_payload_sha256": r_dig, "result_artifact_sha256": r_dig, "status": "OK",
            },
            actor="amde_v8.coordinator",
        )
    art_w2 = WorkerResultArtifact(
        task_id="t_r1", worker_id="w_new", partition_id="p0", attempt=1,
        parent_head_seq=0, parent_head_sha256=GENESIS_HASH,
        input_payload_sha256=r_dig, result_artifact_sha256=r_dig, status="OK",
        metrics={}, elapsed_ms=9.0, created_at="2026-12-27T00:00:09Z",
    )
    assert c_log.commit_worker_result(art_w2, object_store=c_store)["status"] == "COMMITTED"
