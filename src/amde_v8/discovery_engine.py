"""AMDE V8 Adaptive Discovery Engine — Unified Tabular & Multimodal Orchestrator.

Connects previously isolated V8 modules directly onto the canonical V7.5 persistence,
resource, and governance stack (zero parallel stores, ledgers, or registries; zero
eager heavy-ML imports at module load per PR-010):

  Data/Task Intelligence (`task_intelligence`, `adaptive_compute`, `failure_frontier`)
  -> N-D Contract Validation (`nd_data.NDTensorContract`)
  -> Anti-Leakage Group Splits (`amde_v75.classic.assert_zero_duplicate_leakage`)
  -> Multi-Fidelity Successive Halving (`algorithm_ecosystem.successive_halving`)
  -> Pareto Quality-vs-Latency Frontier (`algorithm_ecosystem.pareto_frontier`)
  -> Leak-Free OOF Caruana Ensemble (Classification log-loss & Regression RMSE)
  -> Cross-Fitted Calibration Gate (`calibration.PlattCalibrator`, Brier-guarded)
  -> Drift Summary (`calibration.detect_distribution_shift`)
  -> Canonical V7.5 Evidence Bundle (CAS `ArtifactRegistry` + `ExperimentStore`
     + `WalEventLedger` + `KnowledgeAtlas` + `ResourceControllerV2`)

Scope note:
- Keeps `amde_v8.pipeline.DiscoveryPipeline` untouched for full backward compatibility.
- Optional GBDT providers (`lightgbm`, `xgboost`, `catboost`) load lazily only when
  `include_optional_gbdt=True` and degrade cleanly on `ImportError` / `OSError`.
- Reports `ResourceControllerV2` enforcement truthfully (`MONITORED` vs `ENFORCED`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from amde_v75.classic import assert_zero_duplicate_leakage
from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.adaptive_compute import CancellationToken, plan_adaptive_compute
from amde_v8.algorithm_ecosystem import (
    _caruana_regression_weights,
    pareto_frontier,
    select_adaptive_caruana_budget,
    successive_halving,
)
from amde_v8.calibration import (
    PlattCalibrator,
    brier_score,
    detect_distribution_shift,
    expected_calibration_error,
    log_loss_binary,
)
from amde_v8.capability_registry import build_default_capability_registry
from amde_v8.compat import build_logistic_regression
from amde_v8.failure_frontier import FailureFrontierStore, seed_default_v8_frontier
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.modalities import accuracy as mod_accuracy
from amde_v8.modalities import cosine_sim, l2_normalize, macro_f1 as mod_macro_f1, nearest_centroid_fit
from amde_v8.modalities.cross_modal import fuse_multimodal_classify
from amde_v8.nd_data import NDTensorContract
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    TruthfulVerificationStatus,
    VerificationReceipt,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)
from amde_v8.task_intelligence import analyze_tabular_rows


@dataclass(frozen=True)
class AdaptiveDiscoveryReport:
    run_id: str
    mode: str  # "tabular" | "multimodal"
    task: str
    status: str  # "COMPLETED" | "PARTIAL_BUDGET_EXHAUSTED"
    dataset_sha256: str
    selection_decision: str
    selected_members: dict[str, float]
    data_quality_warnings: tuple[str, ...]
    calibration_decision: str
    calibration_metrics: dict[str, Any]
    cv_summary: dict[str, Any]
    test_metrics: dict[str, Any]
    pareto_points: tuple[dict[str, Any], ...]
    halving_history: tuple[dict[str, Any], ...]
    drift_summary: dict[str, Any]
    missing_modality_stress: dict[str, Any]
    resource_report: dict[str, Any]
    plan_artifact_sha256: str
    report_artifact_sha256: str
    ledger_head_seq: int
    elapsed_ms: float
    verification_status: str = "EVALUATED_UNVERIFIED"
    verification_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "task": self.task,
            "status": self.status,
            "dataset_sha256": self.dataset_sha256,
            "selection_decision": self.selection_decision,
            "selected_members": self.selected_members,
            "data_quality_warnings": list(self.data_quality_warnings),
            "calibration_decision": self.calibration_decision,
            "calibration_metrics": self.calibration_metrics,
            "cv_summary": self.cv_summary,
            "test_metrics": self.test_metrics,
            "pareto_points": list(self.pareto_points),
            "halving_history": list(self.halving_history),
            "drift_summary": self.drift_summary,
            "missing_modality_stress": self.missing_modality_stress,
            "resource_report": self.resource_report,
            "plan_artifact_sha256": self.plan_artifact_sha256,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "elapsed_ms": self.elapsed_ms,
            "verification_status": self.verification_status,
            "verification_receipt": self.verification_receipt,
        }


def _logit(p: float, eps: float = 1e-6) -> float:
    cp = min(1.0 - eps, max(eps, float(p)))
    return math.log(cp / (1.0 - cp))


def _multiclass_log_loss(proba_rows: Sequence[Sequence[float]], y_idx: Sequence[int]) -> float:
    if not proba_rows:
        return math.inf
    eps = 1e-12
    acc = 0.0
    for row, yi in zip(proba_rows, y_idx, strict=True):
        s = sum(max(0.0, float(v)) for v in row)
        p = (max(0.0, float(row[yi])) / s) if s > 0.0 else eps
        acc -= math.log(min(1.0 - eps, max(eps, p)))
    return acc / len(proba_rows)


def _caruana_clf_logloss_weights(
    oof_probas: Mapping[str, Any],
    y_idx: Sequence[int],
    *,
    max_steps: int = 20,
) -> dict[str, float]:
    """Leak-free greedy forward ensemble selection minimizing OOF multiclass log-loss."""
    import numpy as np

    names = sorted(oof_probas)
    n = len(y_idx)
    if not names or n == 0:
        raise ValidationError("Cannot compute classification ensemble weights on empty OOF probabilities")
    n_classes = int(oof_probas[names[0]].shape[1])
    y_arr = np.asarray(y_idx, dtype=np.int64)
    counts = {k: 0 for k in names}
    running = np.zeros((n, n_classes), dtype=np.float64)
    best_ll = math.inf
    eps = 1e-12

    def _ll(probs: Any) -> float:
        p = np.clip(probs, eps, 1.0 - eps)
        row_sums = np.clip(p.sum(axis=1, keepdims=True), eps, None)
        p = p / row_sums
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y_arr], eps, 1.0))))

    for step in range(1, max_steps + 1):
        best_cand = None
        cand_best_ll = math.inf
        for k in names:
            cand_ll = _ll((running + oof_probas[k]) / step)
            if cand_ll < cand_best_ll:
                cand_best_ll = cand_ll
                best_cand = k
        if best_cand is None:
            break
        if step > 1 and cand_best_ll >= best_ll - 1e-7:
            break
        counts[best_cand] += 1
        running = running + oof_probas[best_cand]
        best_ll = cand_best_ll

    total = sum(counts.values())
    if total == 0:
        best_single = min(names, key=lambda k: _ll(oof_probas[k]))
        return {k: (1.0 if k == best_single else 0.0) for k in names}
    return {k: round(counts[k] / total, 6) for k in names}


def _row_group_ids(X_arr: Any) -> list[int]:
    """Assign identical rows the same group ID so duplicates never leak across CV folds."""
    import numpy as np

    groups: list[int] = []
    seen: dict[bytes, int] = {}
    arr = np.asarray(X_arr, dtype=np.float64)
    for row in arr:
        # Canonicalize -0.0 and NaN bit patterns deterministically.
        norm = np.where(np.isnan(row), np.nan, np.where(row == 0.0, 0.0, row))
        key = hashlib.blake2b(norm.tobytes(), digest_size=12).digest()
        gid = seen.get(key)
        if gid is None:
            gid = len(seen)
            seen[key] = gid
        groups.append(gid)
    return groups


def _make_group_splits(X_arr: Any, y_arr: Any, *, task: str, n_splits: int, seed: int) -> list[tuple[Any, Any]]:
    import numpy as np
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold, KFold

    groups = np.asarray(_row_group_ids(X_arr), dtype=np.int64)
    unique_g = int(len(np.unique(groups)))
    k = max(2, min(int(n_splits), unique_g))
    if task == "classification":
        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) >= 2 and int(counts.min()) >= k and unique_g >= k:
            # When every row is its own unique group, StratifiedKFold is mathematically equivalent
            # to StratifiedGroupKFold (zero duplicate rows exist) and ~100x faster on sklearn.
            if unique_g == len(X_arr):
                skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
                return list(skf.split(X_arr, y_arr))
            try:
                sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                splits = [(tr, va) for tr, va in sgkf.split(X_arr, y_arr, groups)]
                if all(len(np.unique(y_arr[tr])) == len(classes) for tr, _ in splits):
                    return splits
            except ValueError:
                pass
        if len(classes) >= 2 and int(counts.min()) >= 2:
            k_s = min(k, int(counts.min()))
            return list(StratifiedKFold(n_splits=k_s, shuffle=True, random_state=seed).split(X_arr, y_arr))
        return list(KFold(n_splits=min(k, len(X_arr)), shuffle=True, random_state=seed).split(X_arr))
    if unique_g >= k:
        return list(GroupKFold(n_splits=k).split(X_arr, y_arr, groups))
    return list(KFold(n_splits=min(k, len(X_arr)), shuffle=True, random_state=seed).split(X_arr))


def _build_candidate_pool(
    task: str,
    *,
    seed: int,
    n_estimators: int,
    include_optional_gbdt: bool,
    n_jobs: int = 1,
    temp_dir: str | None = None,
) -> list[tuple[str, Any]]:
    """Construct diverse CPU-first sklearn estimators + optional GBDTs (lazy, fault-tolerant)."""
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_est = max(12, int(n_estimators))
    pool: list[tuple[str, Any]] = []
    if task == "classification":
        pool.extend(
            [
                (
                    "logreg_c0.3",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), build_logistic_regression(c_value=0.3, max_iter=400, random_state=seed)),
                ),
                (
                    "logreg_c2.0",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), build_logistic_regression(c_value=2.0, max_iter=400, random_state=seed)),
                ),
                (
                    "hist_gbdt",
                    make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=max(60, n_est * 2), max_depth=6, random_state=seed)),
                ),
                (
                    "extra_trees",
                    make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=n_est, n_jobs=n_jobs, random_state=seed)),
                ),
                (
                    "random_forest",
                    make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=n_est, n_jobs=n_jobs, random_state=seed)),
                ),
            ]
        )
        if include_optional_gbdt:
            try:
                import lightgbm as lgb

                pool.append(("lightgbm", make_pipeline(SimpleImputer(strategy="median"), lgb.LGBMClassifier(n_estimators=n_est, learning_rate=0.07, n_jobs=n_jobs, random_state=seed, verbose=-1))))
            except (ImportError, OSError):
                pass
            try:
                import xgboost as xgb

                pool.append(("xgboost", make_pipeline(SimpleImputer(strategy="median"), xgb.XGBClassifier(n_estimators=n_est, learning_rate=0.07, max_depth=5, n_jobs=n_jobs, random_state=seed, eval_metric="logloss"))))
            except (ImportError, OSError):
                pass
            try:
                from catboost import CatBoostClassifier

                kwargs: dict[str, Any] = {"iterations": n_est, "learning_rate": 0.08, "random_seed": seed, "thread_count": n_jobs, "verbose": 0, "allow_writing_files": False}
                if temp_dir:
                    kwargs["train_dir"] = f"{temp_dir}/cb_clf_{n_est}"
                pool.append(("catboost", make_pipeline(SimpleImputer(strategy="median"), CatBoostClassifier(**kwargs))))
            except (ImportError, OSError):
                pass
    elif task == "regression":
        pool.extend(
            [
                ("ridge_a1.0", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))),
                ("elastic_net", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=1500, random_state=seed))),
                ("hist_gbdt", make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=max(60, n_est * 2), max_depth=6, random_state=seed))),
                ("extra_trees", make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=n_est, n_jobs=n_jobs, random_state=seed))),
                ("random_forest", make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=n_est, n_jobs=n_jobs, random_state=seed))),
            ]
        )
        if include_optional_gbdt:
            try:
                import lightgbm as lgb

                pool.append(("lightgbm", make_pipeline(SimpleImputer(strategy="median"), lgb.LGBMRegressor(n_estimators=n_est, learning_rate=0.07, n_jobs=n_jobs, random_state=seed, verbose=-1))))
            except (ImportError, OSError):
                pass
            try:
                import xgboost as xgb

                pool.append(("xgboost", make_pipeline(SimpleImputer(strategy="median"), xgb.XGBRegressor(n_estimators=n_est, learning_rate=0.07, max_depth=5, n_jobs=n_jobs, random_state=seed))))
            except (ImportError, OSError):
                pass
            try:
                from catboost import CatBoostRegressor

                kwargs = {"iterations": n_est, "learning_rate": 0.08, "random_seed": seed, "thread_count": n_jobs, "verbose": 0, "allow_writing_files": False}
                if temp_dir:
                    kwargs["train_dir"] = f"{temp_dir}/cb_reg_{n_est}"
                pool.append(("catboost", make_pipeline(SimpleImputer(strategy="median"), CatBoostRegressor(**kwargs))))
            except (ImportError, OSError):
                pass
    else:
        raise ValidationError(f"Unsupported task: {task!r}")
    return pool


def _sample_feature_drift(X_train: Any, X_test: Any, feature_names: Sequence[str], *, max_features: int = 6) -> dict[str, Any]:
    """Compute lightweight PSI/KS distribution-shift diagnostics over numeric features."""
    import numpy as np

    out: dict[str, Any] = {}
    flagged = 0
    for idx in range(min(int(max_features), X_train.shape[1])):
        tr = X_train[:, idx]
        te = X_test[:, idx]
        tr = tr[np.isfinite(tr)]
        te = te[np.isfinite(te)]
        if len(tr) < 10 or len(te) < 10:
            continue
        rep = detect_distribution_shift(tr.tolist(), te.tolist())
        name = str(feature_names[idx]) if idx < len(feature_names) else f"f{idx}"
        out[name] = rep
        if rep.get("shift_level") in ("MODERATE", "SEVERE"):
            flagged += 1
    return {"features_checked": len(out), "features_flagged": flagged, "details": out}


def verify_and_replay_bundle(workspace_dir: str | Path, report_artifact_sha256: str) -> dict[str, Any]:
    """Independently verify CAS manifest hash, linked plan hash, and WAL ledger chain."""
    ws = Path(workspace_dir)
    registry = ArtifactRegistry(ws / "cas")
    raw_report = registry.get_bytes(report_artifact_sha256)
    import json

    report_doc = json.loads(raw_report.decode("utf-8"))
    plan_sha = str(report_doc["plan_artifact_sha256"])
    raw_plan = registry.get_bytes(plan_sha)
    plan_doc = json.loads(raw_plan.decode("utf-8"))
    if plan_doc.get("dataset_sha256") != report_doc.get("dataset_sha256"):
        return {"verified": False, "reason": "dataset_sha256_mismatch_between_plan_and_report"}
    with WalEventLedger(ws / "ledger.sqlite3") as ledger:
        ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
    return {
        "verified": bool(ok_chain),
        "run_id": report_doc.get("run_id"),
        "dataset_sha256": report_doc.get("dataset_sha256"),
        "plan_artifact_sha256": plan_sha,
        "report_artifact_sha256": report_artifact_sha256,
        "ledger_head_seq": head_seq,
        "ledger_msg": chain_msg,
        "memory_limit_enforced": bool(report_doc.get("resource_report", {}).get("memory_limit_enforced", False)),
    }


class AdaptiveDiscoveryEngine:
    """Unified V8 discovery engine reusing canonical V7.5 storage, ledger, atlas, and resource contracts."""

    def __init__(self, workspace_dir: str | Path, *, resource_profile: ResourceProfile | None = None) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))

    def discover_tabular(
        self,
        X_train: Any,
        y_train: Any,
        *,
        X_test: Any | None = None,
        y_test: Any | None = None,
        feature_columns: Sequence[str] | None = None,
        task: str = "classification",
        run_id: str = "adaptive-tab-001",
        dataset_id: str = "tabular_dataset",
        time_budget_s: float = 15.0,
        seed: int = 42,
        include_optional_gbdt: bool = False,
        enable_multi_fidelity: bool = True,
        enable_calibration_gate: bool = True,
        caruana_max_steps: int = 20,
        n_jobs: int = 1,
    ) -> AdaptiveDiscoveryReport:
        import tempfile
        import numpy as np
        from sklearn.base import clone
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

        t0 = time.perf_counter()
        if task not in ("classification", "regression"):
            raise ValidationError(f"Unsupported task: {task!r}")
        Xtr = np.asarray(X_train, dtype=np.float64)
        ytr = np.asarray(y_train)
        if Xtr.ndim != 2 or Xtr.shape[0] < 8 or len(ytr) != Xtr.shape[0]:
            raise ValidationError("X_train must be 2D with >= 8 rows matching y_train length")
        has_test = X_test is not None and y_test is not None
        Xte = np.asarray(X_test, dtype=np.float64) if has_test else None
        yte = np.asarray(y_test) if has_test else None
        if has_test and (Xte.ndim != 2 or Xte.shape[1] != Xtr.shape[1] or len(yte) != Xte.shape[0]):
            raise ValidationError("X_test/y_test dimensions must match X_train")

        n_rows, n_feats = int(Xtr.shape[0]), int(Xtr.shape[1])
        cols = tuple(feature_columns) if feature_columns is not None else tuple(f"f{i}" for i in range(n_feats))
        if len(cols) != n_feats:
            raise ValidationError("feature_columns length must match X_train columns")

        # 1. Data & Task Intelligence (leak-free: inspects training split ONLY)
        sample_n = min(n_rows, 500)
        sample_rows = [
            {cols[j]: (None if not math.isfinite(Xtr[i, j]) else float(Xtr[i, j])) for j in range(n_feats)} | {"__target__": (int(ytr[i]) if task == "classification" and np.issubdtype(ytr.dtype, np.integer) else float(ytr[i]) if np.issubdtype(ytr.dtype, np.number) else str(ytr[i]))}
            for i in range(sample_n)
        ]
        dq = analyze_tabular_rows(sample_rows, target="__target__")
        budget_policy = select_adaptive_caruana_budget(
            n_rows,
            n_feats,
            time_budget_s=time_budget_s,
            memory_limit_mb=self.resources.profile.configured_limit_mb,
            n_candidates=8 if include_optional_gbdt else 5,
        )
        cplan = plan_adaptive_compute(
            configured_limit_mb=self.resources.profile.configured_limit_mb,
            max_threads=max(1, int(n_jobs)),
        )
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        # Reserve wall-clock headroom for final refit, calibration gate, drift check, and WAL/CAS commit.
        oof_token = CancellationToken(deadline_s=max(0.5, 0.72 * float(time_budget_s)))
        screen_token = CancellationToken(deadline_s=max(0.3, 0.25 * float(time_budget_s)))
        ff = FailureFrontierStore()
        ff.entries = seed_default_v8_frontier()
        reg_summary = build_default_capability_registry().query(allowed_profiles=("classic",))

        # Validate tabular tensor contract (rank 2 semantics).
        NDTensorContract(
            modality="tabular",
            shape=(n_rows, n_feats),
            axis_roles=("N", "F"),
            dtype="float64",
            metadata={"feature_names": list(cols)},
        ).validate()

        ds_sha = sha256_bytes(Xtr.tobytes() + b"::" + ytr.astype(str).tobytes() + strict_json_dumps(list(cols)).encode("utf-8"))

        # Encode classification targets cleanly for probabilistic log-loss & calibration.
        classes: list[Any] = []
        ytr_work = ytr
        yte_work = yte
        if task == "classification":
            classes = np.unique(ytr).tolist()
            if len(classes) < 2:
                raise ValidationError("Classification requires >= 2 classes in y_train")
            c_to_i = {c: i for i, c in enumerate(classes)}
            ytr_work = np.asarray([c_to_i[v] for v in ytr], dtype=np.int64)
            if has_test:
                yte_work = np.asarray([c_to_i.get(v, -1) for v in yte], dtype=np.int64)

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas,
            tempfile.TemporaryDirectory(prefix="amde_disc_") as td,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "v8-adaptive", (n_rows, n_feats), "float64", cols, ds_sha))
            atlas.upsert_node(
                f"dataset:{dataset_id}:{ds_sha[:12]}",
                "dataset",
                dataset_id,
                status="OBSERVED",
                metadata={"shape": [n_rows, n_feats], "warnings": list(dq.warnings)},
                provenance={"run_id": run_id},
            )
            plan_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "mode": "tabular",
                "task": task,
                "dataset_id": dataset_id,
                "dataset_sha256": ds_sha,
                "budget_policy": budget_policy,
                "compute_plan": cplan.to_dict(),
                "data_quality": dq.to_dict(),
                "classic_capabilities_count": len(reg_summary),
                "failure_frontier_count": len(ff.entries),
                "include_optional_gbdt": bool(include_optional_gbdt),
                "enable_multi_fidelity": bool(enable_multi_fidelity),
                "seed": seed,
            }
            plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))
            ledger.append(f"{run_id}:plan", "ADAPTIVE_PLAN_CREATED", {"plan_sha256": plan_sha, "regime": budget_policy["regime"]}, actor="amde_v8.discovery_engine")

            # 2. Anti-leakage duplicate-group splits (fast NumPy path when finite, list fallback otherwise)
            n_splits = int(budget_policy["n_splits"])
            full_splits = _make_group_splits(Xtr, ytr_work, task=task, n_splits=n_splits, seed=seed)
            xtr_all_finite = bool(np.isfinite(Xtr).all())
            for tr_i, va_i in full_splits:
                if xtr_all_finite:
                    assert_zero_duplicate_leakage(Xtr[tr_i], Xtr[va_i])
                else:
                    tr_list = [[(None if not math.isfinite(x) else float(x)) for x in row] for row in Xtr[tr_i]]
                    va_list = [[(None if not math.isfinite(x) else float(x)) for x in row] for row in Xtr[va_i]]
                    assert_zero_duplicate_leakage(tr_list, va_list)

            # 3. Adaptive Multi-Fidelity Successive Halving screening
            # Avoid joblib thread-pool dispatch overhead on small datasets (saves ~1s on bc300).
            eff_n_jobs = 1 if (n_rows * n_feats <= 200_000) else max(1, int(n_jobs))
            full_n_est = int(budget_policy["max_estimators"])
            low_n_est = max(12, full_n_est // 2)
            full_pool = _build_candidate_pool(task, seed=seed, n_estimators=full_n_est, include_optional_gbdt=include_optional_gbdt, n_jobs=eff_n_jobs, temp_dir=td)
            cand_names = [name for name, _ in full_pool]
            est_map = dict(full_pool)
            halving_history: list[dict[str, Any]] = []
            screened_names = list(cand_names)

            if enable_multi_fidelity and len(cand_names) >= 4 and n_rows >= 80:
                rng = np.random.default_rng(seed)
                # Fast stratified/random subsample for low-fidelity screening rung.
                sub_n = min(n_rows, max(80, int(0.45 * n_rows)))
                if task == "classification":
                    # Ensure every class is represented in the low-fidelity subsample.
                    chosen: list[int] = []
                    for ci in range(len(classes)):
                        idxs = np.where(ytr_work == ci)[0]
                        take = max(2, int(round(sub_n * len(idxs) / n_rows)))
                        chosen.extend(rng.choice(idxs, size=min(len(idxs), take), replace=False).tolist())
                    sub_idx = np.asarray(sorted(set(chosen)), dtype=np.int64)
                else:
                    sub_idx = np.asarray(sorted(rng.choice(n_rows, size=sub_n, replace=False).tolist()), dtype=np.int64)
                Xs, ys = Xtr[sub_idx], ytr_work[sub_idx]
                # Group subsample rows by canonical content hash so duplicates never split across s_tr/s_va.
                cut = max(2, int(0.75 * len(sub_idx)))
                row_groups: dict[bytes, list[int]] = {}
                xs_norm = np.where(Xs == 0.0, 0.0, Xs)
                xs_nan_mask = ~np.isfinite(xs_norm)
                for local_i in range(len(sub_idx)):
                    if xs_nan_mask[local_i].any():
                        rk = strict_json_dumps([(None if not math.isfinite(x) else float(x)) for x in Xs[local_i]]).encode("utf-8")
                    else:
                        rk = b"N" + xs_norm[local_i].tobytes()
                    row_groups.setdefault(rk, []).append(local_i)
                g_keys = list(row_groups.keys())
                rng.shuffle(g_keys)
                s_tr_l: list[int] = []
                s_va_l: list[int] = []
                for gk in g_keys:
                    if len(s_tr_l) < cut:
                        s_tr_l.extend(row_groups[gk])
                    else:
                        s_va_l.extend(row_groups[gk])
                if not s_va_l:
                    s_tr = np.arange(len(sub_idx))
                    s_va = np.arange(len(sub_idx))
                elif task == "classification" and len(np.unique(ys[s_tr_l])) < len(classes):
                    s_tr = np.arange(len(sub_idx))
                    s_va = np.arange(len(sub_idx))
                else:
                    s_tr = np.asarray(s_tr_l, dtype=np.int64)
                    s_va = np.asarray(s_va_l, dtype=np.int64)
                if not np.array_equal(s_tr, s_va):
                    if xtr_all_finite:
                        assert_zero_duplicate_leakage(Xs[s_tr], Xs[s_va])
                    else:
                        s_tr_rows = [[(None if not math.isfinite(x) else float(x)) for x in row] for row in Xs[s_tr]]
                        s_va_rows = [[(None if not math.isfinite(x) else float(x)) for x in row] for row in Xs[s_va]]
                        assert_zero_duplicate_leakage(s_tr_rows, s_va_rows)

                low_rmap = dict(_build_candidate_pool(task, seed=seed, n_estimators=low_n_est, include_optional_gbdt=include_optional_gbdt, n_jobs=eff_n_jobs, temp_dir=td))
                eval_timings_ms: dict[str, float] = {}

                def _eval_rung(cid: str, res_level: int) -> float:
                    if screen_token.is_cancelled():
                        return -1e9
                    st0 = time.perf_counter()
                    rmap = low_rmap if res_level == 1 else est_map
                    est = clone(rmap[cid])
                    est.fit(Xs[s_tr], ys[s_tr])
                    if task == "classification":
                        p_va = np.asarray(est.predict_proba(Xs[s_va]), dtype=np.float64)
                        val = -_multiclass_log_loss(p_va.tolist(), ys[s_va].tolist())
                    else:
                        pr = np.asarray(est.predict(Xs[s_va]), dtype=np.float64)
                        val = -math.sqrt(float(mean_squared_error(ys[s_va], pr)))
                    eval_timings_ms[cid] = (time.perf_counter() - st0) * 1000.0
                    return val

                # Single fast low-fidelity screening rung (eta >= n_cands) avoids burning the
                # OOF budget re-fitting the same subsample across redundant higher rungs.
                hist = successive_halving(cand_names, _eval_rung, min_resource=1, eta=len(cand_names), maximize=True)
                halving_history = hist
                first_res = [r for r in hist[0]["results"] if r["score"] > -1e8]
                if not first_res:
                    screened_names = list(cand_names)
                else:
                    keep_k = max(min(4, len(cand_names)), (len(first_res) + 1) // 2)
                    screened_names = [row["id"] for row in first_res[:keep_k]]
                    # Guarantee a fast linear/calibrated anchor survives screening so tight budgets
                    # never collapse to a lone uncalibrated tree or underfitted boosted model.
                    anchor = next((n for n in cand_names if n.startswith(("logreg_", "ridge_"))), None)
                    if anchor and anchor not in screened_names:
                        screened_names.append(anchor)
                    # Evaluate cheaper survivors first so budgets always retain strong diverse members.
                    screened_names.sort(key=lambda cid: (0 if cid.startswith(("logreg_", "ridge_")) else 1, eval_timings_ms.get(cid, 1e9), cid))
                ledger.append(f"{run_id}:halving", "MULTI_FIDELITY_SCREENED", {"input": cand_names, "survivors": screened_names, "screen_timings_ms": {k: round(v, 2) for k, v in eval_timings_ms.items()}}, actor="amde_v8.discovery_engine")

            # 4. Full-fidelity OOF evaluation (bounded by CancellationToken)
            oof_scores_by_member: dict[str, dict[str, Any]] = {}
            raw_oof_metric_by_member: dict[str, float] = {}
            oof_preds_reg: dict[str, list[float]] = {}
            oof_probas_clf: dict[str, Any] = {}
            pareto_inputs: list[dict[str, Any]] = []
            budget_exhausted = False

            # Cap OOF rows only when adaptive policy mandates it (training rows unchanged for final fit).
            oof_limit = budget_policy["max_oof_samples"]
            if oof_limit is not None and n_rows > int(oof_limit):
                rng = np.random.default_rng(seed)
                oof_idx = np.asarray(sorted(rng.choice(n_rows, size=int(oof_limit), replace=False).tolist()), dtype=np.int64)
                X_oof, y_oof = Xtr[oof_idx], ytr_work[oof_idx]
                oof_splits = _make_group_splits(X_oof, y_oof, task=task, n_splits=n_splits, seed=seed)
            else:
                X_oof, y_oof = Xtr, ytr_work
                oof_splits = full_splits

            with self.resources.reserve_threads("v8_adaptive_oof", 1):
                for cid in screened_names:
                    if oof_scores_by_member and oof_token.is_cancelled():
                        budget_exhausted = True
                        break
                    mt0 = time.perf_counter()
                    if task == "classification":
                        oof_p = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                        for tr_i, va_i in oof_splits:
                            est = clone(est_map[cid])
                            est.fit(X_oof[tr_i], y_oof[tr_i])
                            pr = np.asarray(est.predict_proba(X_oof[va_i]), dtype=np.float64)
                            if pr.shape[1] == len(classes):
                                oof_p[va_i] = pr
                            else:
                                for col_i, cls_label in enumerate(est.classes_):
                                    oof_p[va_i, int(cls_label)] = pr[:, col_i]
                        el_ms = round((time.perf_counter() - mt0) * 1000.0, 2)
                        ll = _multiclass_log_loss(oof_p.tolist(), y_oof.tolist())
                        y_hat = np.argmax(oof_p, axis=1)
                        acc = float(accuracy_score(y_oof, y_hat))
                        oof_probas_clf[cid] = oof_p
                        raw_oof_metric_by_member[cid] = ll
                        oof_scores_by_member[cid] = {"log_loss": round(ll, 6), "accuracy": round(acc, 6), "elapsed_ms": el_ms}
                        pareto_inputs.append({"id": cid, "loss": round(ll, 6), "elapsed_ms": el_ms})
                        store.record_experiment(f"{run_id}:{cid}", dataset_id, cid, "log_loss", ll, seed, {"accuracy": acc, "elapsed_ms": el_ms})
                    else:
                        oof_r = np.zeros(len(y_oof), dtype=np.float64)
                        for tr_i, va_i in oof_splits:
                            est = clone(est_map[cid])
                            est.fit(X_oof[tr_i], y_oof[tr_i])
                            oof_r[va_i] = np.asarray(est.predict(X_oof[va_i]), dtype=np.float64)
                        el_ms = round((time.perf_counter() - mt0) * 1000.0, 2)
                        rmse = math.sqrt(float(mean_squared_error(y_oof, oof_r)))
                        r2 = float(r2_score(y_oof, oof_r))
                        oof_preds_reg[cid] = oof_r.tolist()
                        raw_oof_metric_by_member[cid] = rmse
                        oof_scores_by_member[cid] = {"rmse": round(rmse, 6), "r2": round(r2, 6), "elapsed_ms": el_ms}
                        pareto_inputs.append({"id": cid, "loss": round(rmse, 6), "elapsed_ms": el_ms})
                        store.record_experiment(f"{run_id}:{cid}", dataset_id, cid, "rmse", rmse, seed, {"r2": r2, "elapsed_ms": el_ms})

            front = pareto_frontier(pareto_inputs, keys_minimize=("loss", "elapsed_ms"))

            # 5. Leak-free OOF Caruana Ensemble Selection (keep only if >= best single)
            if task == "classification":
                best_single = min(raw_oof_metric_by_member, key=lambda k: raw_oof_metric_by_member[k])
                ens_weights = _caruana_clf_logloss_weights(oof_probas_clf, y_oof.tolist(), max_steps=caruana_max_steps)
                ens_oof_p = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                for k, w in ens_weights.items():
                    if w > 0.0:
                        ens_oof_p += w * oof_probas_clf[k]
                ens_ll = _multiclass_log_loss(ens_oof_p.tolist(), y_oof.tolist())
                best_ll = raw_oof_metric_by_member[best_single]
                if sum(1 for w in ens_weights.values() if w > 0.0) >= 2 and ens_ll <= best_ll + 1e-9:
                    selection_decision = "SELECTED_CARUANA_ENSEMBLE"
                    selected_weights = {k: v for k, v in ens_weights.items() if v > 0.0}
                    selected_oof_p = ens_oof_p
                else:
                    selection_decision = "SELECTED_SINGLE"
                    selected_weights = {best_single: 1.0}
                    selected_oof_p = oof_probas_clf[best_single]
                cv_summary = {
                    "oof_rows": int(len(y_oof)),
                    "members": oof_scores_by_member,
                    "best_single": best_single,
                    "best_single_log_loss": round(best_ll, 6),
                    "ensemble_oof_log_loss": round(ens_ll, 6),
                }
            else:
                best_single = min(raw_oof_metric_by_member, key=lambda k: raw_oof_metric_by_member[k])
                ens_weights = _caruana_regression_weights(oof_preds_reg, y_oof.tolist(), max_steps=caruana_max_steps)
                ens_oof_r = np.zeros(len(y_oof), dtype=np.float64)
                for k, w in ens_weights.items():
                    if w > 0.0:
                        ens_oof_r += w * np.asarray(oof_preds_reg[k], dtype=np.float64)
                ens_rmse = math.sqrt(float(mean_squared_error(y_oof, ens_oof_r)))
                best_rmse = raw_oof_metric_by_member[best_single]
                if sum(1 for w in ens_weights.values() if w > 0.0) >= 2 and ens_rmse <= best_rmse + 1e-9:
                    selection_decision = "SELECTED_CARUANA_ENSEMBLE"
                    selected_weights = {k: v for k, v in ens_weights.items() if v > 0.0}
                else:
                    selection_decision = "SELECTED_SINGLE"
                    selected_weights = {best_single: 1.0}
                cv_summary = {
                    "oof_rows": int(len(y_oof)),
                    "members": oof_scores_by_member,
                    "best_single": best_single,
                    "best_single_rmse": round(best_rmse, 6),
                    "ensemble_oof_rmse": round(ens_rmse, 6),
                }

            # 6. Cross-fitted out-of-fold Platt calibration gate (binary classification ONLY)
            cal_decision = "NOT_APPLICABLE"
            cal_metrics: dict[str, Any] = {}
            final_cal: PlattCalibrator | None = None
            if task == "classification" and enable_calibration_gate and len(classes) == 2:
                raw_p1 = np.clip(selected_oof_p[:, 1], 1e-6, 1.0 - 1e-6)
                logits_oof = [_logit(float(p)) for p in raw_p1]
                y_bin = [int(v) for v in y_oof.tolist()]
                cal_oof = np.zeros(len(y_bin), dtype=np.float64)
                for tr_i, va_i in oof_splits:
                    cal = PlattCalibrator(lr=0.1, steps=250).fit([logits_oof[i] for i in tr_i], [y_bin[i] for i in tr_i])
                    cal_oof[va_i] = np.asarray(cal.predict_proba([logits_oof[i] for i in va_i]), dtype=np.float64)
                raw_brier = brier_score(raw_p1.tolist(), y_bin)
                cal_brier = brier_score(cal_oof.tolist(), y_bin)
                raw_ece = expected_calibration_error(raw_p1.tolist(), y_bin, n_bins=8)
                cal_ece = expected_calibration_error(cal_oof.tolist(), y_bin, n_bins=8)
                raw_ll = log_loss_binary(raw_p1.tolist(), y_bin)
                cal_ll = log_loss_binary(cal_oof.tolist(), y_bin)
                cal_metrics = {
                    "raw_oof_brier": round(raw_brier, 6),
                    "calibrated_oof_brier": round(cal_brier, 6),
                    "raw_oof_ece": round(raw_ece, 6),
                    "calibrated_oof_ece": round(cal_ece, 6),
                    "raw_oof_log_loss": round(raw_ll, 6),
                    "calibrated_oof_log_loss": round(cal_ll, 6),
                }
                if cal_brier < raw_brier - 1e-5:
                    cal_decision = "CALIBRATION_ACCEPTED"
                    final_cal = PlattCalibrator(lr=0.1, steps=250).fit(logits_oof, y_bin)
                else:
                    cal_decision = "CALIBRATION_REJECTED_WORSENED_BRIER"

            # 7. Refit selected member(s) on full X_train; evaluate untouched X_test if supplied
            test_metrics: dict[str, Any] = {}
            drift_summary: dict[str, Any] = {}
            if has_test:
                drift_summary = _sample_feature_drift(Xtr, Xte, cols)
                if task == "classification":
                    test_p = np.zeros((len(yte_work), len(classes)), dtype=np.float64)
                    for cid, w in selected_weights.items():
                        est = clone(est_map[cid])
                        est.fit(Xtr, ytr_work)
                        pr = np.asarray(est.predict_proba(Xte), dtype=np.float64)
                        if pr.shape[1] == len(classes):
                            test_p += w * pr
                        else:
                            for col_i, cls_label in enumerate(est.classes_):
                                test_p[:, int(cls_label)] += w * pr[:, col_i]
                    if final_cal is not None and len(classes) == 2:
                        cp1 = np.asarray(final_cal.predict_proba([_logit(float(p)) for p in test_p[:, 1]]), dtype=np.float64)
                        test_p = np.column_stack([1.0 - cp1, cp1])
                    y_pred = np.argmax(test_p, axis=1)
                    valid_mask = yte_work >= 0
                    test_metrics = {
                        "accuracy": round(float(accuracy_score(yte_work[valid_mask], y_pred[valid_mask])), 6),
                        "balanced_accuracy": round(float(balanced_accuracy_score(yte_work[valid_mask], y_pred[valid_mask])), 6),
                        "f1_macro": round(float(f1_score(yte_work[valid_mask], y_pred[valid_mask], average="macro")), 6),
                        "log_loss": round(_multiclass_log_loss(test_p[valid_mask].tolist(), yte_work[valid_mask].tolist()), 6),
                    }
                    if len(classes) == 2:
                        test_metrics["brier"] = round(brier_score(test_p[valid_mask, 1].tolist(), [int(v) for v in yte_work[valid_mask].tolist()]), 6)
                        test_metrics["ece"] = round(expected_calibration_error(test_p[valid_mask, 1].tolist(), [int(v) for v in yte_work[valid_mask].tolist()], n_bins=8), 6)
                else:
                    pred_r = np.zeros(len(yte_work), dtype=np.float64)
                    for cid, w in selected_weights.items():
                        est = clone(est_map[cid])
                        est.fit(Xtr, ytr_work)
                        pred_r += w * np.asarray(est.predict(Xte), dtype=np.float64)
                    test_metrics = {
                        "rmse": round(math.sqrt(float(mean_squared_error(yte_work, pred_r))), 6),
                        "mae": round(float(mean_absolute_error(yte_work, pred_r)), 6),
                        "r2": round(float(r2_score(yte_work, pred_r)), 6),
                    }

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            status = "PARTIAL_BUDGET_EXHAUSTED" if budget_exhausted else "COMPLETED"

            # 8. Independent Replay Verification (zero shared cache/fitted estimators with selection step!)
            metric_id = "log_loss" if task == "classification" else "rmse"
            reported_oof_metric = float(
                (cv_summary["ensemble_oof_log_loss"] if selection_decision == "SELECTED_CARUANA_ENSEMBLE" else cv_summary["best_single_log_loss"])
                if task == "classification"
                else (cv_summary["ensemble_oof_rmse"] if selection_decision == "SELECTED_CARUANA_ENSEMBLE" else cv_summary["best_single_rmse"])
            )
            # Use full-precision metric captured before rounding in cv_summary.
            exact_reported_oof = float(ens_ll if (task == "classification" and selection_decision == "SELECTED_CARUANA_ENSEMBLE") else (best_ll if task == "classification" else (ens_rmse if selection_decision == "SELECTED_CARUANA_ENSEMBLE" else best_rmse)))
            # Note: cv_summary stores rounded(6) for display; compare against exact float in receipt.
            tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
            replay_spec = TaskReplaySpec(
                orchestrator_id="adaptive_discovery_engine",
                task_id=run_id,
                objective=f"{task}:{metric_id}",
                adapter_id="adaptive_discovery_engine",
                adapter_version="8.0.0",
                input_digest_sha256=ds_sha,
                preprocessing_spec={"kind": "SimpleImputer(median)+StandardScaler(linear)", "feature_columns": list(cols)},
                split_spec={"method": "StratifiedGroupKFold_or_GroupKFold", "n_splits": int(n_splits), "oof_rows": int(len(y_oof))},
                seed=int(seed),
                resource_budget={"time_budget_s": float(max(1e-3, time_budget_s)), "max_threads": int(max(1, n_jobs))},
                search_space={"members": sorted(selected_weights.keys()), "include_optional_gbdt": bool(include_optional_gbdt)},
                constraints={"caruana_max_steps": int(caruana_max_steps), "enable_multi_fidelity": bool(enable_multi_fidelity)},
                environment_fingerprint=default_environment_fingerprint(),
                output_contract={"metric_id": metric_id, "direction": "minimize"},
                tolerance_policy=tol_policy,
            )
            ver_receipt: VerificationReceipt | None = None
            ver_status = TruthfulVerificationStatus.INCOMPLETE
            ver_reason = "budget_exhausted"
            if not budget_exhausted:
                try:
                    fresh_splits = _make_group_splits(X_oof, y_oof, task=task, n_splits=n_splits, seed=seed)
                    cand_digest = canonical_digest_sha256({"members": selected_weights, "selection_decision": selection_decision})
                    if task == "classification":
                        rpl_p = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            for tr_i, va_i in fresh_splits:
                                est = clone(est_map[cid])
                                est.fit(X_oof[tr_i], y_oof[tr_i])
                                pr = np.asarray(est.predict_proba(X_oof[va_i]), dtype=np.float64)
                                if pr.shape[1] == len(classes):
                                    rpl_p[va_i] += w * pr
                                else:
                                    for col_i, cls_label in enumerate(est.classes_):
                                        rpl_p[va_i, int(cls_label)] += w * pr[:, col_i]
                        replayed_metric = _multiclass_log_loss(rpl_p.tolist(), y_oof.tolist())
                    else:
                        rpl_r = np.zeros(len(y_oof), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            for tr_i, va_i in fresh_splits:
                                est = clone(est_map[cid])
                                est.fit(X_oof[tr_i], y_oof[tr_i])
                                rpl_r[va_i] += w * np.asarray(est.predict(X_oof[va_i]), dtype=np.float64)
                        replayed_metric = math.sqrt(float(mean_squared_error(y_oof, rpl_r)))
                    within_tol, abs_diff = compare_metric_with_tolerance(exact_reported_oof, replayed_metric, tol_policy)
                    r_checks = [
                        {"check": "fresh_oof_replay_match", "ok": within_tol, "reported": exact_reported_oof, "replayed": replayed_metric, "abs_diff": abs_diff},
                        {"check": "reported_summary_rounded_consistency", "ok": abs(round(exact_reported_oof, 6) - reported_oof_metric) <= 1e-6},
                    ]
                    ver_receipt = make_verification_receipt(
                        receipt_id=f"ade:{run_id}:{replay_spec.spec_sha256()[:12]}",
                        spec=replay_spec,
                        candidate_id=selection_decision,
                        candidate_digest_sha256=cand_digest,
                        artifact_digest_sha256=plan_sha,
                        verifier_id="adaptive-engine-independent-replay-v8",
                        verifier_version="1.0.0",
                        verdict="VERIFIED" if all(c["ok"] for c in r_checks) else "REJECTED",
                        reported_metric=exact_reported_oof,
                        replayed_metric=replayed_metric,
                        abs_diff=abs_diff,
                        within_tolerance=within_tol,
                        checks=r_checks,
                        reason="verified" if all(c["ok"] for c in r_checks) else "oof_replay_mismatch",
                        source_role="VERIFIER",
                        isolated_replay=False,
                    )
                    ver_status, ver_reason = resolve_truthful_status(
                        eval_ok=True,
                        receipt=ver_receipt,
                        expected_spec=replay_spec,
                        expected_candidate_digest=cand_digest,
                        expected_artifact_digest=plan_sha,
                    )
                except Exception as exc:
                    ver_status = TruthfulVerificationStatus.ERROR
                    ver_reason = f"replay_error:{type(exc).__name__}:{exc}"

            ver_receipt_dict = None if ver_receipt is None else ver_receipt.to_dict()
            atlas.upsert_node(
                f"exp:{run_id}",
                "experiment",
                f"{run_id}:{selection_decision}",
                status=ver_status.value,
                metadata={
                    "members": selected_weights,
                    "calibration_decision": cal_decision,
                    "test_metrics": test_metrics,
                    "independent_replay_verified": ver_status == TruthfulVerificationStatus.VERIFIED,
                    "verification_reason": ver_reason,
                    "replay_spec_sha256": replay_spec.spec_sha256(),
                    "receipt_sha256": None if ver_receipt is None else ver_receipt.receipt_sha256,
                },
                provenance={"plan_artifact_sha256": plan_sha},
            )
            atlas.add_edge(f"exp:{run_id}", "EVALUATED_ON", f"dataset:{dataset_id}:{ds_sha[:12]}", evidence={"task": task})
            report_doc = {
                "run_id": run_id,
                "mode": "tabular",
                "task": task,
                "status": status,
                "dataset_sha256": ds_sha,
                "selection_decision": selection_decision,
                "selected_members": selected_weights,
                "data_quality_warnings": list(dq.warnings),
                "calibration_decision": cal_decision,
                "calibration_metrics": cal_metrics,
                "cv_summary": cv_summary,
                "test_metrics": test_metrics,
                "pareto_points": front,
                "halving_history": halving_history,
                "drift_summary": drift_summary,
                "missing_modality_stress": {},
                "resource_report": mem_rep,
                "plan_artifact_sha256": plan_sha,
                "replay_spec": replay_spec.to_dict(),
                "verification_status": ver_status.value,
                "verification_receipt": ver_receipt_dict,
                "elapsed_ms": elapsed_ms,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(report_doc).encode("utf-8"))
            ledger.append(f"{run_id}:done", "ADAPTIVE_DISCOVERY_COMPLETED", {"report_sha256": rep_sha, "selection": selection_decision, "status": status, "verification_status": ver_status.value}, actor="amde_v8.discovery_engine")
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return AdaptiveDiscoveryReport(
            run_id=run_id,
            mode="tabular",
            task=task,
            status=status,
            dataset_sha256=ds_sha,
            selection_decision=selection_decision,
            selected_members=selected_weights,
            data_quality_warnings=dq.warnings,
            calibration_decision=cal_decision,
            calibration_metrics=cal_metrics,
            cv_summary=cv_summary,
            test_metrics=test_metrics,
            pareto_points=tuple(front),
            halving_history=tuple(halving_history),
            drift_summary=drift_summary,
            missing_modality_stress={},
            resource_report=mem_rep,
            plan_artifact_sha256=plan_sha,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            elapsed_ms=elapsed_ms,
            verification_status=ver_status.value,
            verification_receipt=ver_receipt_dict,
        )

    def discover_multimodal(
        self,
        train_modalities: Mapping[str, Sequence[Sequence[float] | None]],
        train_labels: Sequence[Any],
        test_modalities: Mapping[str, Sequence[Sequence[float] | None]],
        test_labels: Sequence[Any],
        *,
        nd_contracts: Sequence[NDTensorContract] = (),
        run_id: str = "adaptive-mm-001",
        dataset_id: str = "multimodal_dataset",
        seed: int = 42,
    ) -> AdaptiveDiscoveryReport:
        """Unified multimodal discovery with N-D contract checks, fusion selection & missing-modality stress."""
        t0 = time.perf_counter()
        mod_names = sorted(train_modalities.keys())
        if len(mod_names) < 2:
            raise ValidationError("Multimodal discovery requires >= 2 modalities")
        for c in nd_contracts:
            c.validate()

        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        ds_sha = sha256_bytes(
            strict_json_dumps(
                {
                    "mods": mod_names,
                    "train_modalities": {m: [None if v is None else [float(x) for x in v] for v in train_modalities[m]] for m in mod_names},
                    "train_labels": list(train_labels),
                    "test_modalities": {m: [None if v is None else [float(x) for x in v] for v in test_modalities[m]] for m in mod_names},
                    "test_labels": list(test_labels),
                    "seed": int(seed),
                }
            ).encode("utf-8")
        )

        # Split train -> inner train/val so fusion strategy selection NEVER peeks at test!
        n_tr = len(train_labels)
        classes = sorted(set(train_labels), key=str)
        val_idx = {i for i in range(n_tr) if i % 4 == 0}
        tr_idx = [i for i in range(n_tr) if i not in val_idx]
        va_idx = sorted(val_idx)
        if not va_idx or len(set(train_labels[i] for i in tr_idx)) < len(classes):
            tr_idx = list(range(n_tr))
            va_idx = list(range(n_tr))

        sub_tr = {m: [train_modalities[m][i] for i in tr_idx] for m in mod_names}
        sub_va = {m: [train_modalities[m][i] for i in va_idx] for m in mod_names}
        y_sub_tr = [train_labels[i] for i in tr_idx]
        y_sub_va = [train_labels[i] for i in va_idx]

        # Single-modality baselines on validation split
        single_val_scores: dict[str, dict[str, Any]] = {}
        pareto_inputs: list[dict[str, Any]] = []
        for m in mod_names:
            mt0 = time.perf_counter()
            present = [(x, y) for x, y in zip(sub_tr[m], y_sub_tr, strict=True) if x is not None]
            centroids = nearest_centroid_fit([l2_normalize(x) for x, _ in present], [y for _, y in present])
            preds = []
            for x in sub_va[m]:
                if x is None:
                    preds.append(classes[0])
                else:
                    nx = l2_normalize(x)
                    preds.append(max(classes, key=lambda c: cosine_sim(nx, centroids[c])))
            f1 = float(mod_macro_f1(y_sub_va, preds))
            acc = float(mod_accuracy(y_sub_va, preds))
            el = round((time.perf_counter() - mt0) * 1000.0, 2)
            single_val_scores[f"single:{m}"] = {"f1_macro": round(f1, 6), "accuracy": round(acc, 6), "elapsed_ms": el}
            pareto_inputs.append({"id": f"single:{m}", "loss": round(1.0 - f1, 6), "elapsed_ms": el})

        # Evaluate early, late, hybrid fusion strictly on validation split
        fusion_val_scores: dict[str, dict[str, Any]] = {}
        for mode in ("early", "late", "hybrid"):
            mt0 = time.perf_counter()
            res = fuse_multimodal_classify(sub_tr, y_sub_tr, sub_va, y_sub_va, fusion=mode)
            el = round((time.perf_counter() - mt0) * 1000.0, 2)
            f1 = float(res.metrics["f1_macro"])
            acc = float(res.metrics["accuracy"])
            fusion_val_scores[f"fusion:{mode}"] = {"f1_macro": round(f1, 6), "accuracy": round(acc, 6), "elapsed_ms": el}
            pareto_inputs.append({"id": f"fusion:{mode}", "loss": round(1.0 - f1, 6), "elapsed_ms": el})

        all_val = {**single_val_scores, **fusion_val_scores}
        winner_id = max(all_val, key=lambda k: (all_val[k]["f1_macro"], all_val[k]["accuracy"], k.startswith("fusion:")))
        chosen_fusion = winner_id.split(":", 1)[1] if winner_id.startswith("fusion:") else "hybrid"
        front = pareto_frontier(pareto_inputs, keys_minimize=("loss", "elapsed_ms"))

        # Evaluate untouched test set with winning fusion mode + full missing-modality stress matrix
        full_test_res = fuse_multimodal_classify(train_modalities, train_labels, test_modalities, test_labels, fusion=chosen_fusion)
        full_f1 = float(full_test_res.metrics["f1_macro"])
        stress: dict[str, Any] = {"full_test_f1_macro": round(full_f1, 6), "drop_one_modality": {}}
        for drop_m in mod_names:
            masked_test = {m: ([None] * len(test_labels) if m == drop_m else list(test_modalities[m])) for m in mod_names}
            s_res = fuse_multimodal_classify(train_modalities, train_labels, masked_test, test_labels, fusion=chosen_fusion)
            sf1 = float(s_res.metrics["f1_macro"])
            stress["drop_one_modality"][drop_m] = {
                "f1_macro": round(sf1, 6),
                "accuracy": round(float(s_res.metrics["accuracy"]), 6),
                "retention_ratio": round(sf1 / max(1e-9, full_f1), 4),
            }

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(self.workspace_dir / "knowledge_atlas.sqlite3") as atlas,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "v8-multimodal", (n_tr, len(mod_names)), "float64", tuple(mod_names), ds_sha))
            store.record_experiment(f"{run_id}:{winner_id}", dataset_id, winner_id, "f1_macro", full_f1, seed, {"fusion": chosen_fusion, "modalities": mod_names})
            plan_doc = {"run_id": run_id, "mode": "multimodal", "modalities": mod_names, "nd_contracts_validated": len(nd_contracts), "dataset_sha256": ds_sha, "selected_strategy": winner_id}
            plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))
            atlas.upsert_node(f"dataset:{dataset_id}:{ds_sha[:12]}", "dataset", dataset_id, status="OBSERVED", metadata={"modalities": mod_names}, provenance={"run_id": run_id})
            # Independent fresh multimodal fusion replay
            mm_tol = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
            mm_spec = TaskReplaySpec(
                orchestrator_id="adaptive_discovery_engine",
                task_id=run_id,
                objective="multimodal_classification:f1_macro",
                adapter_id="adaptive_discovery_engine_multimodal",
                adapter_version="8.0.0",
                input_digest_sha256=ds_sha,
                preprocessing_spec={"kind": "l2_normalize_nearest_centroid", "modalities": mod_names},
                split_spec={"kind": "inner_val_mod4", "n_train": int(n_tr), "n_test": int(len(test_labels))},
                seed=int(seed),
                resource_budget={"max_threads": 1},
                search_space={"fusion": chosen_fusion, "winner_id": winner_id},
                constraints={"nd_contracts_validated": int(len(nd_contracts))},
                environment_fingerprint=default_environment_fingerprint(),
                output_contract={"metric_id": "f1_macro", "direction": "maximize"},
                tolerance_policy=mm_tol,
            )
            mm_cand_sha = canonical_digest_sha256({"winner_id": winner_id, "fusion": chosen_fusion, "modalities": mod_names})
            mm_receipt: VerificationReceipt | None = None
            mm_ver_status = TruthfulVerificationStatus.EVALUATED_UNVERIFIED
            try:
                mm_replay = fuse_multimodal_classify(train_modalities, train_labels, test_modalities, test_labels, fusion=chosen_fusion)
                rpl_f1 = float(mm_replay.metrics["f1_macro"])
                mm_ok, mm_diff = compare_metric_with_tolerance(full_f1, rpl_f1, mm_tol)
                mm_checks = [{"check": "multimodal_fusion_replay_match", "ok": mm_ok, "reported": full_f1, "replayed": rpl_f1, "abs_diff": mm_diff}]
                mm_receipt = make_verification_receipt(
                    receipt_id=f"ade-mm:{run_id}:{mm_spec.spec_sha256()[:12]}",
                    spec=mm_spec,
                    candidate_id=winner_id,
                    candidate_digest_sha256=mm_cand_sha,
                    artifact_digest_sha256=plan_sha,
                    verifier_id="adaptive-engine-independent-replay-v8",
                    verifier_version="1.0.0",
                    verdict="VERIFIED" if mm_ok else "REJECTED",
                    reported_metric=full_f1,
                    replayed_metric=rpl_f1,
                    abs_diff=mm_diff,
                    within_tolerance=mm_ok,
                    checks=mm_checks,
                    reason="verified" if mm_ok else "multimodal_replay_mismatch",
                    source_role="VERIFIER",
                    isolated_replay=False,
                )
                mm_ver_status, _ = resolve_truthful_status(
                    eval_ok=True,
                    receipt=mm_receipt,
                    expected_spec=mm_spec,
                    expected_candidate_digest=mm_cand_sha,
                    expected_artifact_digest=plan_sha,
                )
            except Exception:
                mm_ver_status = TruthfulVerificationStatus.ERROR
            mm_receipt_dict = None if mm_receipt is None else mm_receipt.to_dict()

            atlas.upsert_node(
                f"exp:{run_id}",
                "experiment",
                f"{run_id}:{winner_id}",
                status=mm_ver_status.value,
                metadata={
                    **full_test_res.metrics,
                    "independent_replay_verified": mm_ver_status == TruthfulVerificationStatus.VERIFIED,
                    "replay_spec_sha256": mm_spec.spec_sha256(),
                    "receipt_sha256": None if mm_receipt is None else mm_receipt.receipt_sha256,
                },
                provenance={"plan_artifact_sha256": plan_sha},
            )
            atlas.add_edge(f"exp:{run_id}", "EVALUATED_ON", f"dataset:{dataset_id}:{ds_sha[:12]}", evidence={"fusion": chosen_fusion})
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            report_doc = {
                "run_id": run_id,
                "mode": "multimodal",
                "task": "multimodal_classification",
                "status": "COMPLETED",
                "dataset_sha256": ds_sha,
                "selection_decision": winner_id,
                "selected_members": {m: round(1.0 / len(mod_names), 4) for m in mod_names},
                "data_quality_warnings": [],
                "calibration_decision": "NOT_APPLICABLE",
                "calibration_metrics": {"scores_calibrated": False},
                "cv_summary": all_val,
                "test_metrics": dict(full_test_res.metrics),
                "pareto_points": front,
                "halving_history": [],
                "drift_summary": {},
                "missing_modality_stress": stress,
                "resource_report": mem_rep,
                "plan_artifact_sha256": plan_sha,
                "replay_spec": mm_spec.to_dict(),
                "verification_status": mm_ver_status.value,
                "verification_receipt": mm_receipt_dict,
                "elapsed_ms": elapsed_ms,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(report_doc).encode("utf-8"))
            ledger.append(f"{run_id}:done", "MULTIMODAL_DISCOVERY_COMPLETED", {"report_sha256": rep_sha, "winner": winner_id, "verification_status": mm_ver_status.value}, actor="amde_v8.discovery_engine")
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return AdaptiveDiscoveryReport(
            run_id=run_id,
            mode="multimodal",
            task="multimodal_classification",
            status="COMPLETED",
            dataset_sha256=ds_sha,
            selection_decision=winner_id,
            selected_members={m: round(1.0 / len(mod_names), 4) for m in mod_names},
            data_quality_warnings=(),
            calibration_decision="NOT_APPLICABLE",
            calibration_metrics={"scores_calibrated": False},
            cv_summary=all_val,
            test_metrics=dict(full_test_res.metrics),
            pareto_points=tuple(front),
            halving_history=(),
            drift_summary={},
            missing_modality_stress=stress,
            resource_report=mem_rep,
            plan_artifact_sha256=plan_sha,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            elapsed_ms=elapsed_ms,
            verification_status=mm_ver_status.value,
            verification_receipt=mm_receipt_dict,
        )


__all__ = [
    "AdaptiveDiscoveryEngine",
    "AdaptiveDiscoveryReport",
    "verify_and_replay_bundle",
]
