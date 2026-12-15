"""R4 Dry-Run Prelaunch Rehearsal (DEMO_NON_OFFICIAL) for AMDE GC2 One-Day Championship."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from amde.arena.adapters.automl.base import AutoMLFitResult  # noqa: E402
from amde.arena.gc2.budget import BudgetExceededError  # noqa: E402
from amde.arena.gc2.contextual import ContextualDatasetScheduler  # noqa: E402
from amde.arena.gc2.one_day_protocol import (  # noqa: E402
    GC2_ONE_DAY_PROTOCOL_VERSION,
    load_one_day_spec_file,
    validate_one_day_campaign_spec,
    validate_one_day_protocol_spec,
)
from amde.arena.gc2.one_day_runner import (  # noqa: E402
    ExecutionMode,
    OneDayBudgetEnforcer,
    OneDayCampaignRunner,
    evaluate_one_day_preflight,
)
from amde.arena.gc2.protocol import FailureClass  # noqa: E402
from amde.arena.gc2.registry import measure_peak_rss_mb  # noqa: E402
from amde.arena.gc2.store import ObservatoryStore  # noqa: E402


# Distinct lightweight scikit-learn model families for fast real-data dry-run rehearsal
_FAST_ENTRANT_PROFILES: dict[str, tuple[str, dict[str, Any]]] = {
    "autogluon_tabular": ("hgbt", {"max_iter": 28, "learning_rate": 0.12, "max_leaf_nodes": 31}),
    "amde_v7_1_automl": ("hgbt", {"max_iter": 24, "learning_rate": 0.10, "max_leaf_nodes": 23}),
    "flaml_automl": ("extra_trees", {"n_estimators": 20, "max_depth": 8}),
    "lightautoml": ("random_forest", {"n_estimators": 16, "max_depth": 7}),
    "mljar_supervised": ("extra_trees", {"n_estimators": 14, "max_depth": 6}),
    "bluecast_automl": ("random_forest", {"n_estimators": 12, "max_depth": 5}),
    "pycaret_core": ("linear", {}),
    "fedot_automl": ("tree", {"max_depth": 4}),
    "tpot2_automl": ("tree", {"max_depth": 3}),
    "h2o_automl_oss": ("dummy", {}),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _encode_features(
    X_train: Any,
    X_val: Any,
    X_test: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pandas as pd

    if not isinstance(X_train, pd.DataFrame):
        return (
            np.asarray(X_train, dtype=np.float64),
            np.asarray(X_val, dtype=np.float64),
            np.asarray(X_test, dtype=np.float64),
        )

    tr_cols: list[np.ndarray] = []
    va_cols: list[np.ndarray] = []
    te_cols: list[np.ndarray] = []
    for col in X_train.columns:
        ser_tr = X_train[col]
        ser_va = X_val[col] if len(X_val) else pd.Series([], dtype=ser_tr.dtype)
        ser_te = X_test[col]
        if pd.api.types.is_numeric_dtype(ser_tr.dtype) and not pd.api.types.is_bool_dtype(ser_tr.dtype):
            arr_tr = pd.to_numeric(ser_tr, errors="coerce").to_numpy(dtype=np.float64)
            arr_va = pd.to_numeric(ser_va, errors="coerce").to_numpy(dtype=np.float64)
            arr_te = pd.to_numeric(ser_te, errors="coerce").to_numpy(dtype=np.float64)
            med = float(np.nanmedian(arr_tr)) if np.any(np.isfinite(arr_tr)) else 0.0
            tr_cols.append(np.where(np.isfinite(arr_tr), arr_tr, med))
            va_cols.append(np.where(np.isfinite(arr_va), arr_va, med))
            te_cols.append(np.where(np.isfinite(arr_te), arr_te, med))
        else:
            s_tr = ser_tr.astype("object").where(ser_tr.notna(), "__NA__").map(str).tolist()
            s_va = ser_va.astype("object").where(ser_va.notna(), "__NA__").map(str).tolist()
            s_te = ser_te.astype("object").where(ser_te.notna(), "__NA__").map(str).tolist()
            vocab = {val: float(idx) for idx, val in enumerate(sorted(set(s_tr)))}
            tr_cols.append(np.asarray([vocab.get(v, -1.0) for v in s_tr], dtype=np.float64))
            va_cols.append(np.asarray([vocab.get(v, -1.0) for v in s_va], dtype=np.float64))
            te_cols.append(np.asarray([vocab.get(v, -1.0) for v in s_te], dtype=np.float64))

    return np.column_stack(tr_cols), np.column_stack(va_cols) if len(X_val) else np.empty((0, len(tr_cols))), np.column_stack(te_cols)


def _fast_real_data_executor(
    *,
    entrant_id: str,
    dataset_id: str,
    stage: str,
    fidelity: str,
    task_type: str,
    seed: int,
    budget_tier: str,
    time_budget_s: float,
    max_evals: int,
    max_workers: int,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    X_test: Any,
) -> AutoMLFitResult:
    """Train genuine lightweight scikit-learn models on real staged OpenML splits for fast rehearsal."""
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    t0 = time.perf_counter()
    y_tr_raw = np.asarray(y_train)
    X_tr, X_va, X_te = _encode_features(X_train, X_val, X_test)

    # Bounded sub-sampling on large datasets for sub-minute rehearsal while preserving all classes
    max_rows = 450 if fidelity == "low" else (900 if fidelity == "medium" else 1800)
    if len(X_tr) > max_rows:
        rng = np.random.default_rng(int(seed) + len(dataset_id))
        if task_type in ("binary", "multiclass"):
            classes_all = np.unique(y_tr_raw)
            chosen: list[int] = []
            for cls in classes_all:
                cls_idx = np.flatnonzero(y_tr_raw == cls)
                take = max(1, int(round(max_rows * len(cls_idx) / len(y_tr_raw))))
                take = min(len(cls_idx), take)
                chosen.extend(rng.choice(cls_idx, size=take, replace=False).tolist())
            sub_idx = np.sort(np.asarray(chosen[:max_rows], dtype=np.int64))
        else:
            sub_idx = np.sort(rng.choice(len(X_tr), size=max_rows, replace=False))
        X_fit = X_tr[sub_idx]
        y_fit_raw = y_tr_raw[sub_idx]
    else:
        X_fit = X_tr
        y_fit_raw = y_tr_raw

    family, params = _FAST_ENTRANT_PROFILES.get(entrant_id, ("tree", {"max_depth": 4}))
    fid_scale = 0.45 if fidelity == "low" else (0.75 if fidelity == "medium" else 1.0)

    if task_type == "regression":
        y_fit = y_fit_raw.astype(np.float64)
        scaler = None
        if family == "hgbt":
            est: Any = HistGradientBoostingRegressor(
                max_iter=max(6, int(round(params["max_iter"] * fid_scale))),
                learning_rate=float(params["learning_rate"]),
                max_leaf_nodes=int(params["max_leaf_nodes"]),
                random_state=int(seed),
            )
        elif family == "extra_trees":
            est = ExtraTreesRegressor(
                n_estimators=max(5, int(round(params["n_estimators"] * fid_scale))),
                max_depth=int(params["max_depth"]),
                n_jobs=1,
                random_state=int(seed),
            )
        elif family == "random_forest":
            est = RandomForestRegressor(
                n_estimators=max(5, int(round(params["n_estimators"] * fid_scale))),
                max_depth=int(params["max_depth"]),
                n_jobs=1,
                random_state=int(seed),
            )
        elif family == "linear":
            scaler = StandardScaler()
            X_fit = np.nan_to_num(scaler.fit_transform(X_fit), nan=0.0, posinf=0.0, neginf=0.0)
            est = Ridge(alpha=1.0)
        elif family == "tree":
            est = DecisionTreeRegressor(max_depth=int(params["max_depth"]), random_state=int(seed))
        else:
            est = DummyRegressor(strategy="mean")

        if family in ("extra_trees", "random_forest", "tree"):
            X_fit = np.nan_to_num(X_fit, nan=0.0)
            X_va_use = np.nan_to_num(X_va, nan=0.0) if len(X_va) else X_va
            X_te_use = np.nan_to_num(X_te, nan=0.0)
        elif scaler is not None:
            X_va_use = np.nan_to_num(scaler.transform(X_va), nan=0.0, posinf=0.0, neginf=0.0) if len(X_va) else X_va
            X_te_use = np.nan_to_num(scaler.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X_va_use, X_te_use = X_va, X_te

        est.fit(X_fit, y_fit)
        train_s = time.perf_counter() - t0
        val_pred = np.asarray(est.predict(X_va_use), dtype=np.float64) if len(X_va_use) else None
        t_inf0 = time.perf_counter()
        test_pred = np.asarray(est.predict(X_te_use), dtype=np.float64)
        inf_s = time.perf_counter() - t_inf0
        val_proba = None
        test_proba = None
    else:
        classes_full = np.unique(y_tr_raw)
        cls_to_idx = {c: i for i, c in enumerate(classes_full)}
        y_fit_idx = np.asarray([cls_to_idx[v] for v in y_fit_raw], dtype=np.int64)
        scaler = None

        if family == "hgbt":
            est = HistGradientBoostingClassifier(
                max_iter=max(6, int(round(params["max_iter"] * fid_scale))),
                learning_rate=float(params["learning_rate"]),
                max_leaf_nodes=int(params["max_leaf_nodes"]),
                random_state=int(seed),
            )
        elif family == "extra_trees":
            est = ExtraTreesClassifier(
                n_estimators=max(5, int(round(params["n_estimators"] * fid_scale))),
                max_depth=int(params["max_depth"]),
                n_jobs=1,
                random_state=int(seed),
            )
        elif family == "random_forest":
            est = RandomForestClassifier(
                n_estimators=max(5, int(round(params["n_estimators"] * fid_scale))),
                max_depth=int(params["max_depth"]),
                n_jobs=1,
                random_state=int(seed),
            )
        elif family == "linear":
            scaler = StandardScaler()
            X_fit = np.nan_to_num(scaler.fit_transform(X_fit), nan=0.0, posinf=0.0, neginf=0.0)
            est = LogisticRegression(max_iter=150, random_state=int(seed))
        elif family == "tree":
            est = DecisionTreeClassifier(max_depth=int(params["max_depth"]), random_state=int(seed))
        else:
            est = DummyClassifier(strategy="prior")

        if family in ("extra_trees", "random_forest", "tree"):
            X_fit = np.nan_to_num(X_fit, nan=0.0)
            X_va_use = np.nan_to_num(X_va, nan=0.0) if len(X_va) else X_va
            X_te_use = np.nan_to_num(X_te, nan=0.0)
        elif scaler is not None:
            X_va_use = np.nan_to_num(scaler.transform(X_va), nan=0.0, posinf=0.0, neginf=0.0) if len(X_va) else X_va
            X_te_use = np.nan_to_num(scaler.transform(X_te), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X_va_use, X_te_use = X_va, X_te

        est.fit(X_fit, y_fit_idx)
        train_s = time.perf_counter() - t0

        def _predict_full(X_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            raw_p = np.asarray(est.predict_proba(X_in), dtype=np.float64)
            est_cls = getattr(est, "classes_", np.arange(raw_p.shape[1]))
            full_p = np.full((len(X_in), len(classes_full)), 1e-6, dtype=np.float64)
            for col_i, c_idx in enumerate(est_cls):
                if 0 <= int(c_idx) < len(classes_full):
                    full_p[:, int(c_idx)] = raw_p[:, col_i]
            full_p = np.clip(full_p, 1e-7, 1.0)
            full_p = full_p / np.sum(full_p, axis=1, keepdims=True)
            pred_labels = classes_full[np.argmax(full_p, axis=1)]
            return pred_labels, full_p

        val_pred, val_proba = _predict_full(X_va_use) if len(X_va_use) else (None, None)
        t_inf0 = time.perf_counter()
        test_pred, test_proba = _predict_full(X_te_use)
        inf_s = time.perf_counter() - t_inf0

    return AutoMLFitResult(
        entrant_id=entrant_id,
        status="ok",
        train_time_s=round(train_s, 4),
        inference_time_s=round(inf_s, 5),
        peak_rss_mb=measure_peak_rss_mb(),
        y_val_pred=val_pred,
        y_val_proba=val_proba,
        y_test_pred=test_pred,
        y_test_proba=test_proba,
        eval_trials=1,
        metadata={
            "rehearsal_mode": "fast_real_data",
            "model_family": family,
            "failure_class": FailureClass.NONE.value,
            "max_workers": int(max_workers),
            "time_budget_s": float(time_budget_s),
        },
    )


def _enrich_dataset_entries(
    entries: list[Mapping[str, Any]],
    manifest_index: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ds in entries:
        item = dict(ds)
        m = manifest_index.get(str(item["dataset_id"]), {})
        if "target_column" not in item and "target_column" in m:
            item["target_column"] = m["target_column"]
        if "split_meta" not in item and "split_meta" in m:
            item["split_meta"] = m["split_meta"]
        out.append(item)
    return out


def _verify_single_active_parity_guard() -> dict[str, Any]:
    enforcer = OneDayBudgetEnforcer(max_wall_clock_s=600.0, max_concurrent_main_entrants=1)
    concurrent_rejected = False
    with enforcer.main_track_slot("entrant_a"):
        try:
            with enforcer.main_track_slot("entrant_b"):
                pass
        except BudgetExceededError:
            concurrent_rejected = True
    return {
        "max_concurrent_main_entrants": enforcer.max_concurrent_main_entrants,
        "concurrent_second_entrant_rejected": concurrent_rejected,
    }


def _verify_official_isolation(store: ObservatoryStore, *, expected_demo_runs: int) -> dict[str, Any]:
    ov_official = store.get_overview(include_demo=False)
    ov_demo = store.get_overview(include_demo=True)
    camps_off = store.list_campaigns(include_demo=False)
    runs_off = store.list_runs(include_demo=False)
    events_off = store.list_events(include_demo=False)
    bundles_off = store.list_evidence_bundles(include_demo=False)
    bundles_demo = store.list_evidence_bundles(include_demo=True)

    bundle_checks = [store.verify_evidence_bundle(b["bundle_id"], include_demo=True) for b in bundles_demo[:10]]
    all_checked_bundles_ok = bool(bundle_checks) and all(bool(c and c.get("passed")) for c in bundle_checks)

    passed = (
        ov_official["total_recorded_runs"] == 0
        and ov_official["officiality"] == "NO_OFFICIAL_RUNS_RECORDED"
        and len(camps_off) == 0
        and runs_off["total"] == 0
        and len(events_off) == 0
        and len(bundles_off) == 0
        and ov_demo["total_recorded_runs"] == expected_demo_runs
        and all_checked_bundles_ok
    )
    return {
        "passed": passed,
        "official_view_total_runs": ov_official["total_recorded_runs"],
        "official_view_banner": ov_official["officiality"],
        "official_view_campaigns": len(camps_off),
        "official_view_events": len(events_off),
        "official_view_bundles": len(bundles_off),
        "demo_view_total_runs": ov_demo["total_recorded_runs"],
        "demo_view_bundles": len(bundles_demo),
        "sampled_bundles_verified": len(bundle_checks),
        "all_sampled_bundles_passed": all_checked_bundles_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/generated/gc2_one_day_rehearsal.json"))
    parser.add_argument("--staging-dir", type=Path, default=None)
    parser.add_argument("--time-budget-s", type=float, default=6.0)
    parser.add_argument("--n-stage-a", type=int, default=8)
    parser.add_argument("--n-stage-b", type=int, default=12)
    parser.add_argument("--min-confirmation-datasets", type=int, default=12)
    parser.add_argument("--executor-mode", choices=["fast_real_data", "real_adapters"], default="fast_real_data")
    parser.add_argument("--max-entrants", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args(argv)

    if not (2 <= int(args.max_entrants) <= 4):
        raise SystemExit("--max-entrants must be between 2 and 4 for a bounded non-official rehearsal.")
    if not (1 <= int(args.max_workers) <= 2):
        raise SystemExit("--max-workers must be 1 or 2 to respect the local rehearsal resource ceiling.")

    t0 = time.perf_counter()
    staging_dir = args.staging_dir or Path(
        os.environ.get("GC2_STAGING_DIR") or (Path.home() / "Downloads" / "AMDE_GC2_STAGED_DATA")
    )

    # 1. Preflight checks (both DEMO_NON_OFFICIAL and OFFICIAL_SANDBOXED)
    preflight_demo = evaluate_one_day_preflight(
        REPO_ROOT,
        mode="DEMO_NON_OFFICIAL",
        staging_dir=staging_dir,
    )
    preflight_official = evaluate_one_day_preflight(
        REPO_ROOT,
        mode="OFFICIAL_SANDBOXED",
        staging_dir=staging_dir,
    )

    # 2. Validate One-Day protocol JSON and campaign YAML
    proto_path = REPO_ROOT / "docs" / "championship" / "one-day" / "protocol_one_day_2_1_0.json"
    camp_path = REPO_ROOT / "docs" / "championship" / "one-day" / "campaign_one_day.yaml"
    proto_raw = load_one_day_spec_file(proto_path)
    proto_errors = validate_one_day_protocol_spec(proto_raw)
    camp_raw = load_one_day_spec_file(camp_path)
    camp_summary = validate_one_day_campaign_spec(camp_raw)

    main_entrants = list(camp_raw["entrants_main_track"])
    gpu_entrants = list(camp_raw.get("entrants_gpu_track") or [])
    gpu_excluded_from_main = set(main_entrants).isdisjoint(set(gpu_entrants))

    if args.executor_mode == "real_adapters":
        chosen_entrants = ["amde_v7_1_automl", "flaml_automl"]
        if args.max_entrants is not None and args.max_entrants < len(chosen_entrants):
            chosen_entrants = chosen_entrants[: max(2, int(args.max_entrants))]
    elif args.max_entrants == 4:
        chosen_entrants = ["autogluon_tabular", "amde_v7_1_automl", "flaml_automl", "h2o_automl_oss"]
    elif args.max_entrants is not None:
        chosen_entrants = main_entrants[: max(2, int(args.max_entrants))]
    else:
        chosen_entrants = main_entrants

    # 3. Enrich Stage A & Stage B datasets with staging manifest metadata and select stratified subsets
    manifest_path = REPO_ROOT / "docs" / "championship" / "global-v2" / "dataset_staging_manifest.json"
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_index = {str(d["dataset_id"]): d for d in manifest_doc.get("datasets", [])}

    sched = ContextualDatasetScheduler(campaign_id="rehearsal-plan")
    sa_all = _enrich_dataset_entries(camp_raw["stages"]["stage_a_screening"]["datasets"], manifest_index)
    sb_all = _enrich_dataset_entries(camp_raw["stages"]["stage_b_confirmatory"]["datasets"], manifest_index)

    sa_ordered = sched.plan_stratified_order(sa_all, campaign_id="rehearsal-plan", stage="stage_a_screening")
    sb_ordered = sched.plan_stratified_order(sb_all, campaign_id="rehearsal-plan", stage="stage_b_confirmatory")

    sa_subset = sa_ordered[: max(1, min(int(args.n_stage_a), len(sa_ordered)))]
    sb_subset = sb_ordered[: max(1, min(int(args.n_stage_b), len(sb_ordered)))]

    # Verify strict 4-key disjointness on selected subsets
    sa_keys = {(d["dataset_id"], d["external_id"], str(d["openml_data_id"]), d["dataset_family_key"]) for d in sa_subset}
    sb_keys = {(d["dataset_id"], d["external_id"], str(d["openml_data_id"]), d["dataset_family_key"]) for d in sb_subset}
    subset_disjoint = (
        {k[0] for k in sa_keys}.isdisjoint({k[0] for k in sb_keys})
        and {k[1] for k in sa_keys}.isdisjoint({k[1] for k in sb_keys})
        and {k[2] for k in sa_keys}.isdisjoint({k[2] for k in sb_keys})
        and {k[3] for k in sa_keys}.isdisjoint({k[3] for k in sb_keys})
    )

    # 4. Isolated temp artifact root under reports/generated/rehearsal_run_*
    run_tag = f"rehearsal_run_{_utc_stamp()}_{uuid.uuid4().hex[:8]}"
    rehearsal_root = REPO_ROOT / "reports" / "generated" / run_tag
    rehearsal_root.mkdir(parents=True, exist_ok=True)
    db_path = rehearsal_root / "observatory.db"
    evidence_root = rehearsal_root / "evidence"
    store = ObservatoryStore(db_path)

    reg_path = REPO_ROOT / "docs" / "championship" / "global-v2" / "competitor_registry_draft.json"
    if reg_path.is_file():
        reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
        store.upsert_competitors(reg_doc.get("entrants", []))

    concurrency_check = _verify_single_active_parity_guard()

    # 5. Execute OneDayCampaignRunner in strictly DEMO_NON_OFFICIAL mode
    runner = OneDayCampaignRunner(
        repo_root=REPO_ROOT,
        store=store,
        evidence_root=evidence_root,
        campaign_id=f"rehearsal_{run_tag}",
        mode=ExecutionMode.DEMO_NON_OFFICIAL,
        staging_dir=staging_dir,
        max_wall_clock_s=1200.0,
        max_concurrent_main_entrants=1,
        min_datasets_before_elim=max(8, int(args.n_stage_a)) if int(args.n_stage_a) >= 8 else 8,
        min_confirmation_datasets=max(12, int(args.min_confirmation_datasets)),
        custom_executor=_fast_real_data_executor if args.executor_mode == "fast_real_data" else None,
    )

    low_cal_n = min(4, len(sa_subset))
    campaign_result = runner.run_campaign(
        entrants=chosen_entrants,
        stage_a_datasets=sa_subset,
        stage_b_datasets=sb_subset,
        stage_a_seeds=[101, 202],
        stage_b_seeds=[303, 404],
        fidelities=("low", "high"),
        low_calibration_datasets=low_cal_n,
        medium_calibration_datasets=0,
        time_budget_override_s={"low": min(4.0, float(args.time_budget_s)), "high": float(args.time_budget_s)},
        max_evals=3,
        max_workers=int(args.max_workers),
        early_stop_phase2=False,
        run_stage_c=True,
        run_stage_d=True,
    )

    # 6. Official isolation and evidence verification
    isolation_check = _verify_official_isolation(
        store,
        expected_demo_runs=int(campaign_result["total_runs_executed"]),
    )

    conf = campaign_result["confirmation"]
    pq_top = conf.get("leaderboards", {}).get("predictive_quality", [])
    overall_top = conf.get("leaderboards", {}).get("overall_complete_automl", [])

    report = {
        "protocol_version": GC2_ONE_DAY_PROTOCOL_VERSION,
        "generated_utc": _utc_now(),
        "rehearsal_duration_s": round(time.perf_counter() - t0, 3),
        "execution_mode": ExecutionMode.DEMO_NON_OFFICIAL.value,
        "executor_mode": args.executor_mode,
        "staging_dir": str(staging_dir),
        "rehearsal_artifact_root": str(rehearsal_root.relative_to(REPO_ROOT).as_posix()),
        "preflight": {
            "demo_non_official": preflight_demo,
            "official_sandboxed": preflight_official,
        },
        "spec_validation": {
            "protocol_valid": len(proto_errors) == 0,
            "protocol_errors": proto_errors,
            "campaign_summary": camp_summary,
            "gpu_entrants_excluded_from_main_track": gpu_excluded_from_main,
            "entrants_gpu_track": gpu_entrants,
        },
        "dataset_plan": {
            "stage_a_count": len(sa_subset),
            "stage_b_count": len(sb_subset),
            "stage_a_dataset_ids": [d["dataset_id"] for d in sa_subset],
            "stage_b_dataset_ids": [d["dataset_id"] for d in sb_subset],
            "stage_ab_four_key_disjoint": subset_disjoint,
        },
        "parity_and_isolation_checks": {
            "single_active_main_entrant_guard": concurrency_check,
            "official_isolation_include_demo_false": isolation_check,
        },
        "campaign_execution": {
            "campaign_id": campaign_result["campaign_id"],
            "entrants_run": chosen_entrants,
            "verdict": campaign_result["verdict"],
            "confirmation_reason": conf.get("reason"),
            "integrity_passed": conf.get("integrity_passed"),
            "leader": conf.get("leader"),
            "runner_up": conf.get("runner_up"),
            "n_attempted_confirm_datasets": conf.get("n_attempted_confirm_datasets"),
            "pq_separation_passed": conf.get("pq_separation_passed"),
            "composite_gate_passed": conf.get("composite_gate_passed"),
            "composite_gate_downgraded": conf.get("composite_gate_downgraded"),
            "phase1_summary": campaign_result["phase1_summary"],
            "policy_frozen": campaign_result["policy_frozen"],
            "frozen_policy_snapshot": campaign_result["frozen_policy_snapshot"],
            "calibration_low_to_high": campaign_result["calibration_low_to_high"],
            "phase1_contexts_count": campaign_result["phase1_contexts_count"],
            "scheduler_summary": {
                "tracked_buckets": campaign_result["scheduler_summary"]["tracked_buckets"],
            },
            "budget_snapshot": campaign_result["budget_snapshot"],
            "event_chain_valid": campaign_result["event_chain_valid"],
            "event_chain": campaign_result["event_chain"],
            "total_runs_executed": campaign_result["total_runs_executed"],
            "predictive_quality_standings": pq_top,
            "overall_composite_standings": overall_top,
            "pairwise_vs_leader": conf.get("pairwise_vs_leader", {}),
            "feasibility_projection": campaign_result["feasibility_summary"],
        },
        "verifications_passed": bool(
            preflight_demo["ready_for_demo"]
            and len(proto_errors) == 0
            and camp_summary["valid"]
            and gpu_excluded_from_main
            and subset_disjoint
            and concurrency_check["concurrent_second_entrant_rejected"]
            and campaign_result["policy_frozen"]
            and campaign_result["phase1_contexts_count"] > 0
            and campaign_result["event_chain_valid"]
            and isolation_check["passed"]
            and conf.get("integrity_passed")
        ),
    }

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {
        "out": str(out_path),
        "rehearsal_duration_s": report["rehearsal_duration_s"],
        "verifications_passed": report["verifications_passed"],
        "demo_preflight_ready": preflight_demo["ready_for_demo"],
        "official_preflight_ready": preflight_official["ready_for_official_campaign"],
        "official_blockers": preflight_official["blockers"],
        "total_runs_executed": campaign_result["total_runs_executed"],
        "phase1_contexts_count": campaign_result["phase1_contexts_count"],
        "phase1_survivors": campaign_result["frozen_policy_snapshot"]["phase1_survivors"],
        "eliminated_entrants": list(campaign_result["frozen_policy_snapshot"]["eliminated_entrants"].keys()),
        "verdict": campaign_result["verdict"],
        "leader": conf.get("leader"),
        "runner_up": conf.get("runner_up"),
        "event_chain_valid": campaign_result["event_chain_valid"],
        "official_isolation_passed": isolation_check["passed"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if report["verifications_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
