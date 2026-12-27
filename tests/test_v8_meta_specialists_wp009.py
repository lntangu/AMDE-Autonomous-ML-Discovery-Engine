"""Tests for WP-008/WP-009 real meta-datasets, native JSON specialists, and MODEL-008."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts" / "anmc_train") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "anmc_train"))

import train_meta_specialists as trainer  # noqa: E402
from amde_v8.algo_discovery import AlgorithmDiscoveryEngine, _make_candidate_pool  # noqa: E402
from amde_v8.anmc.specialists.algo_search import AlgoSearchSpecialist  # noqa: E402
from amde_v8.anmc.specialists.data_intel import DESCRIPTOR_DIM, DataIntelSpecialist  # noqa: E402
from amde_v8.anmc.specialists.discovery_guided import SubtreePCFG, rank_ir_candidates  # noqa: E402
from amde_v8.anmc.specialists.quality_voi import (  # noqa: E402
    CALIBRATED_STATUS,
    UNCALIBRATED_STATUS,
    QualityVOISpecialist,
)
from amde_v8.anmc.specialists.resource_exec import (  # noqa: E402
    ResourceExecSpecialist,
    WorkloadHardwareFeatures,
)
from amde_v8.native_kernels import eval_tree_ensemble_f64  # noqa: E402
from amde_v8.symbolic_regression import SymExpr, discover_symbolic_equation  # noqa: E402

ARTIFACT_DIR = REPO_ROOT / "evidence" / "anmc_artifacts"
DATA_MANIFEST_PATH = REPO_ROOT / "evidence" / "anmc_data_manifests_v1.json"
META_REPORT_PATH = REPO_ROOT / "evidence" / "anmc_level_a_meta_v1.json"
REG_SUMMARY_PATH = REPO_ROOT / "evidence" / "global_family_registry_summary.json"
REG_PATH = REPO_ROOT / "evidence" / "GLOBAL_FAMILY_REGISTRY.json"


def test_zero_pickle_and_artifact_integrity() -> None:
    assert ARTIFACT_DIR.is_dir()
    forbidden_suffixes = {".pkl", ".pickle", ".joblib", ".pt", ".pth", ".bin"}
    files = list(ARTIFACT_DIR.iterdir())
    assert files, "Expected spec_m1..m4 JSON artifacts"
    for f in files:
        assert f.suffix not in forbidden_suffixes, f"Forbidden binary/pickle artifact: {f}"
        assert f.suffix == ".json", f"Expected JSON-only artifact, got: {f}"
        doc = json.loads(f.read_text(encoding="utf-8"))
        assert doc.get("serialization") == "canonical_json_no_pickle"

    report = json.loads(META_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["serialization_policy"] == "canonical_json_zero_pickle"
    assert report["holdout_accessed"] is False
    for key in ("SPEC-M1", "SPEC-M2", "SPEC-M3", "SPEC-M4"):
        art_info = report["specialists"][key]
        art_path = REPO_ROOT / art_info["artifact_path"]
        assert art_path.exists()
        assert trainer._sha256_file(art_path) == art_info["artifact_sha256"]


def test_data_manifest_q4_holdout_vault_proof() -> None:
    manifest = json.loads(DATA_MANIFEST_PATH.read_text(encoding="utf-8"))
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg_summary = json.loads(REG_SUMMARY_PATH.read_text(encoding="utf-8"))

    proof = manifest["q4_holdout_isolation_proof"]
    assert proof["holdout_data_fetched_or_read"] is False
    assert proof["p_holdout_locked_id_vault_sha256"] == reg["vault_integrity"]["p_holdout_locked_id_vault_sha256"]
    assert proof["p_holdout_locked_family_vault_sha256"] == reg["vault_integrity"]["p_holdout_locked_family_vault_sha256"]
    assert proof["p_holdout_locked_count"] == reg_summary["partition_counts"]["P-HOLDOUT-LOCKED"]
    assert proof["used_train_vs_locked_id_overlap"] == 0
    assert proof["used_dev_vs_locked_id_overlap"] == 0
    assert proof["used_train_vs_dev_id_overlap"] == 0

    locked_ids = {r["dataset_id"] for r in reg["records"] if r["partition"] == "P-HOLDOUT-LOCKED"}
    locked_fams = {r["generating_family_id"] for r in reg["records"] if r["partition"] == "P-HOLDOUT-LOCKED"}
    done_train = manifest["p_train_completed"]
    done_dev = manifest["p_dev_cal_completed"]
    assert len(done_train) >= 30
    assert len(done_dev) >= 15
    assert not ({d["dataset_id"] for d in done_train} & locked_ids)
    assert not ({d["dataset_id"] for d in done_dev} & locked_ids)
    assert not ({d["generating_family_id"] for d in done_train} & locked_fams)
    assert not ({d["generating_family_id"] for d in done_dev} & locked_fams)
    assert not ({d["generating_family_id"] for d in done_train} & {d["generating_family_id"] for d in done_dev})

    d004 = manifest["artifacts"]["data_004_resource_traces"]
    assert d004["distinct_host_profiles"] == 1
    assert d004["multi_host_qualified"] is False
    assert d004["status"] == "PARTIAL_SINGLE_HOST_ONLY"


def test_sklearn_to_native_json_tree_parity_all_supported_types() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(90, 6))
    y_reg = 1.5 * X[:, 0] - 0.7 * X[:, 1] ** 2 + 0.3 * X[:, 2]
    y_cls = (X[:, 0] + 0.5 * X[:, 3] > 0.0).astype(np.int64)

    dt = DecisionTreeRegressor(max_depth=4, random_state=42).fit(X, y_reg)
    dt_json = trainer.sklearn_to_native_tree_json(dt, X.shape[1])
    dt_par = trainer.verify_tree_parity(dt, dt_json, X, is_classifier=False, tol=1e-8)
    assert dt_par["max_abs_diff_vs_sklearn_f32_aligned"] < 1e-8

    gbr = GradientBoostingRegressor(n_estimators=25, max_depth=3, learning_rate=0.07, random_state=42).fit(X, y_reg)
    gbr_json = trainer.sklearn_to_native_tree_json(gbr, X.shape[1])
    gbr_par = trainer.verify_tree_parity(gbr, gbr_json, X, is_classifier=False, tol=1e-8)
    assert gbr_par["max_abs_diff_vs_sklearn_f32_aligned"] < 1e-8

    gbc = GradientBoostingClassifier(n_estimators=25, max_depth=3, learning_rate=0.07, random_state=42).fit(X, y_cls)
    gbc_json = trainer.sklearn_to_native_tree_json(gbc, X.shape[1])
    gbc_par = trainer.verify_tree_parity(gbc, gbc_json, X, is_classifier=True, tol=1e-8)
    assert gbc_par["max_abs_diff_vs_sklearn_f32_aligned"] < 1e-8

    # Ensure NaN feature routing executes safely without NaN/Inf output.
    nan_preds = eval_tree_ensemble_f64(gbr_json, [[math.nan] * X.shape[1]])
    assert len(nan_preds) == 1 and math.isfinite(nan_preds[0])


def test_load_spec_m1_through_m4_and_honesty_guards() -> None:
    # SPEC-M1
    m1_raw = json.loads((ARTIFACT_DIR / "spec_m1.json").read_text(encoding="utf-8"))
    assert m1_raw["leakage_target_kind"] == "heuristic_proxy_target"
    m1 = DataIntelSpecialist.from_json_file(ARTIFACT_DIR / "spec_m1.json")
    rows = [[float(i), float(i * 2), float(i) if i % 3 else math.nan] for i in range(12)]
    y = [float(i % 2) for i in range(12)]
    pred1 = m1.predict(rows, y, is_classification=True, duplicate_row_fraction=0.5, has_time_col=True)
    assert len(pred1.descriptor_64d) == DESCRIPTOR_DIM
    assert pred1.backend == "amde_native_tree_json"
    assert pred1.suggested_cv_strategy == "purged_time_series_split"
    assert math.isfinite(pred1.ood_mahalanobis) and pred1.ood_mahalanobis >= 0.0

    # SPEC-M2: normal recommendation + OOD abstention fallback
    m2 = AlgoSearchSpecialist.from_json_file(ARTIFACT_DIR / "spec_m2.json")
    rec_in = m2.recommend(
        m1_raw["train_mean_64d"],
        n_rows=500,
        n_cols=12,
        is_classification=True,
        remaining_budget_ms=12000.0,
    )
    assert rec_in.backend == "amde_native_tree_json"
    assert rec_in.diversify_fallback is False
    assert len(rec_in.ranked_families) == 5

    ood_vec = [m + 100.0 * max(s, 1.0) for m, s in zip(m1_raw["train_mean_64d"], m1_raw["train_std_64d"], strict=True)]
    rec_ood = m2.recommend(
        ood_vec,
        n_rows=500,
        n_cols=12,
        is_classification=True,
        remaining_budget_ms=12000.0,
    )
    assert rec_ood.diversify_fallback is True
    assert rec_ood.expected_gain_vs_default == 0.0
    assert all(score == 0.5 for _, score in rec_ood.ranked_families)

    # SPEC-M3: honest calibration guard
    m3_raw = json.loads((ARTIFACT_DIR / "spec_m3.json").read_text(encoding="utf-8"))
    if m3_raw["brier_delta_ci95_upper"] >= 0.0:
        assert m3_raw["calibration_status"] == UNCALIBRATED_STATUS
    m3 = QualityVOISpecialist.from_json_file(ARTIFACT_DIR / "spec_m3.json")
    feat_len = int(m3_raw["feature_dim"])
    pred3 = m3.predict([0.0] * feat_len)
    assert pred3.backend == "amde_native_tree_json"
    if m3_raw["brier_delta_ci95_upper"] >= 0.0:
        assert pred3.calibration_status == UNCALIBRATED_STATUS
        assert abs(pred3.p_improve - m3_raw["const_base_rate"]) < 1e-6

    # Tampered artifact claiming CALIBRATED with non-negative CI95 upper must still fail safe.
    tampered = dict(m3_raw, calibration_status=CALIBRATED_STATUS, brier_delta_ci95_upper=0.001)
    pred3_t = QualityVOISpecialist(tampered).predict([0.0] * feat_len)
    assert pred3_t.calibration_status == UNCALIBRATED_STATUS

    # SPEC-M4: honest single-host guard
    m4_raw = json.loads((ARTIFACT_DIR / "spec_m4.json").read_text(encoding="utf-8"))
    assert m4_raw["distinct_host_profiles"] == 1
    assert m4_raw["multi_host_qualified"] is False
    m4 = ResourceExecSpecialist.from_json_file(ARTIFACT_DIR / "spec_m4.json")
    assert m4.multi_host_qualified is False
    fc = m4.forecast(WorkloadHardwareFeatures(n_rows=1000, n_cols=20, n_classes=2, model_family_code=1))
    assert fc.source == "spec_m4_native_tree_json_single_host"
    assert math.isfinite(fc.wall_ms_p50) and fc.wall_ms_p90 >= fc.wall_ms_p50
    assert math.isfinite(fc.rss_mib_p50) and fc.rss_mib_p50 <= fc.rss_mib_p90 <= fc.rss_mib_p95
    assert fc.rss_mib_p95 >= 16.0


def test_spec_m5_model008_guided_hook_and_report(tmp_path: Path) -> None:
    report = json.loads(META_REPORT_PATH.read_text(encoding="utf-8"))
    m5 = report["specialists"]["SPEC-M5_MODEL-008"]
    assert m5["workloads_total"] >= 6
    assert m5["advisory_only"] is True and m5["can_certify"] is False
    assert m5["ir_guided_zero_divergences"] is True

    # Direct hook smoke check (IR discovery + PCFG sampling).
    pool = _make_candidate_pool()
    trap = next(p for p in pool if p.name == "diverging_overflow_trap")
    adv_pool = [trap] + [p for p in pool if p.name != "diverging_overflow_trap"]
    eng = AlgorithmDiscoveryEngine(tmp_path / "m5_wp009")
    rep = eng.discover(run_id="wp009-hook", max_candidates=6, candidate_pool=adv_pool, guided_ranker=rank_ir_candidates)
    assert rep.candidates_diverged_or_rejected == 0
    assert rep.candidates_succeeded >= 1

    pcfg = SubtreePCFG().fit_from_scored_exprs(
        [(SymExpr("add", left=SymExpr("sin", left=SymExpr("var", 0)), right=SymExpr("var", 1)), 0.99)],
        n_vars=2,
        top_quantile=1.0,
    )
    X_tr = [[float(i) * 0.2 - 1.0, float(i % 4) * 0.3] for i in range(20)]
    y_tr = [math.sin(r[0]) + r[1] for r in X_tr]
    res = discover_symbolic_equation(X_tr, y_tr, X_tr[:8], y_tr[:8], candidates_n=30, max_depth=2, seed=3, candidate_sampler=pcfg.sample)
    assert res["ast_free_no_eval"] is True and res["best"] is not None
