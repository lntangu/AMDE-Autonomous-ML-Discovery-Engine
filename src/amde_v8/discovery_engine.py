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
from amde_v8.execution_profiles import (
    ExecutionProfileSpec,
    allocate_sequential_budgets,
    detect_process_resources,
    resolve_effective_threads,
    resolve_execution_profile,
)
from amde_v8.failure_frontier import FailureFrontierStore, seed_default_v8_frontier
from amde_v8.feature_evolution import (
    apply_feature_evolution,
    compute_train_medians,
    fit_feature_evolution,
)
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
from amde_v8.stacking import StackedEnsembleConfig, evaluate_crossfitted_stacking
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
    execution_profile: str = "governed_deterministic"
    determinism_class: str = "NUMERICALLY_EQUIVALENT"
    pruning_policy: str = "conservative"
    effective_n_jobs: int = 1
    phase_budgets_s: dict[str, float] | None = None
    phase_timings_ms: dict[str, float] | None = None
    feature_evolution_summary: dict[str, Any] | None = None
    stacking_summary: dict[str, Any] | None = None
    transfer_priors_summary: dict[str, Any] | None = None
    resource_budget_snapshot: dict[str, Any] | None = None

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
            "execution_profile": self.execution_profile,
            "determinism_class": self.determinism_class,
            "pruning_policy": self.pruning_policy,
            "effective_n_jobs": self.effective_n_jobs,
            "phase_budgets_s": self.phase_budgets_s,
            "phase_timings_ms": self.phase_timings_ms,
            "feature_evolution_summary": self.feature_evolution_summary,
            "stacking_summary": self.stacking_summary,
            "transfer_priors_summary": self.transfer_priors_summary,
            "resource_budget_snapshot": self.resource_budget_snapshot,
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


def _validate_categorical_metadata(
    n_feats: int,
    categorical_indices: Sequence[int] | None,
    categorical_kinds: Mapping[int, str] | None,
) -> tuple[tuple[int, ...], dict[int, str], tuple[int, ...]]:
    """Validate explicit categorical column metadata (`nominal` | `ordinal` | `binary`)."""
    valid_kinds = ("nominal", "ordinal", "binary")
    declared_set: set[int] = set()
    if categorical_indices is not None:
        if isinstance(categorical_indices, (str, bytes)):
            raise ValidationError("categorical_indices must be a sequence of column indices, not str/bytes")
        for raw_idx in categorical_indices:
            if isinstance(raw_idx, bool) or type(raw_idx).__name__ in ("bool", "bool_") and type(raw_idx).__module__ == "numpy":
                raise ValidationError(f"Boolean index rejected in categorical_indices: {raw_idx!r}")
            if not isinstance(raw_idx, int):
                raise ValidationError(f"Non-integer index rejected in categorical_indices: {raw_idx!r}")
            if raw_idx < 0 or raw_idx >= n_feats:
                raise ValidationError(f"categorical_indices entry {raw_idx} out of bounds for width {n_feats}")
            declared_set.add(raw_idx)
    kinds_map: dict[int, str] = {}
    if categorical_kinds is not None:
        if not isinstance(categorical_kinds, Mapping):
            raise ValidationError("categorical_kinds must be a mapping {col_index: 'nominal'|'ordinal'|'binary'}")
        for raw_idx, raw_k in categorical_kinds.items():
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0 or raw_idx >= n_feats:
                raise ValidationError(f"Invalid column index in categorical_kinds: {raw_idx!r}")
            k_norm = str(raw_k).lower().strip()
            if k_norm not in valid_kinds:
                raise ValidationError(f"Unsupported categorical kind {raw_k!r} at col {raw_idx}; allowed={valid_kinds}")
            kinds_map[raw_idx] = k_norm
            if k_norm in ("nominal", "binary"):
                declared_set.add(raw_idx)
    for j in sorted(declared_set):
        kinds_map.setdefault(j, "nominal")
    nominal_idxs = tuple(sorted(j for j, k in kinds_map.items() if k == "nominal"))
    cat_exclude_evo = tuple(sorted(j for j, k in kinds_map.items() if k in ("nominal", "binary")))
    return cat_exclude_evo, kinds_map, nominal_idxs


def _apply_nominal_onehot_fold(X_tr: Any, X_va: Any, nominal_idxs: Sequence[int]) -> tuple[Any, Any]:
    """Fold-local one-hot encoding for declared nominal columns (fit strictly on X_tr, zero collision)."""
    if not nominal_idxs:
        return X_tr, X_va
    import numpy as np
    from sklearn.preprocessing import OneHotEncoder

    nom_set = set(nominal_idxs)
    cont_idxs = [j for j in range(X_tr.shape[1]) if j not in nom_set]

    def _to_tagged_tokens(mat: Any) -> Any:
        rows = [
            ["__MISSING__" if not math.isfinite(float(v)) else f"v:{float(v)!r}" for v in row]
            for row in mat
        ]
        return np.asarray(rows, dtype=object)

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    oh_tr = enc.fit_transform(_to_tagged_tokens(X_tr[:, nominal_idxs]))
    oh_va = enc.transform(_to_tagged_tokens(X_va[:, nominal_idxs]))
    if cont_idxs:
        return np.hstack([X_tr[:, cont_idxs], oh_tr]), np.hstack([X_va[:, cont_idxs], oh_va])
    return oh_tr, oh_va


def _run_subprocess_process_group_hard_timeout(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    grace_s: float = 0.25,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> int:
    """Execute `cmd` in a dedicated POSIX process group with `SIGTERM -> SIGKILL` hard kill on timeout."""
    import os
    import signal
    import subprocess

    has_setsid = hasattr(os, "setsid") and hasattr(os, "killpg") and hasattr(signal, "SIGTERM")
    out_fh = stdout_path.open("wb") if stdout_path is not None else None
    err_fh = stderr_path.open("wb") if stderr_path is not None else None
    try:
        popen_kwargs: dict[str, Any] = {
            "stdout": out_fh if out_fh is not None else subprocess.DEVNULL,
            "stderr": err_fh if err_fh is not None else subprocess.DEVNULL,
            "cwd": str(cwd) if cwd is not None else None,
            "env": dict(env) if env is not None else None,
        }
        if has_setsid:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen([str(a) for a in cmd], **popen_kwargs)
        try:
            return int(proc.wait(timeout=float(timeout_s)))
        except subprocess.TimeoutExpired as exc:
            if has_setsid:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return int(proc.poll() or -15)
                try:
                    proc.wait(timeout=float(grace_s))
                except subprocess.TimeoutExpired:
                    ResourceControllerV2._terminate_process_group(proc)
                # Ensure no surviving grandchildren remain in the dedicated process group.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            raise TimeoutError(
                f"Subprocess exceeded hard timeout of {timeout_s}s; process group {proc.pid} terminated"
            ) from exc
    finally:
        if out_fh is not None:
            out_fh.close()
        if err_fh is not None:
            err_fh.close()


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
        include_optional_gbdt: bool | None = None,
        enable_multi_fidelity: bool = True,
        enable_calibration_gate: bool = True,
        caruana_max_steps: int = 20,
        n_jobs: int | None = None,
        execution_profile: ExecutionProfileSpec | str | None = None,
        pruning_policy: str | None = None,
        enable_feature_evolution: bool | None = None,
        enable_stacking: bool | None = None,
        knowledge_atlas_path: str | Path | None = None,
        categorical_indices: Sequence[int] | None = None,
        categorical_kinds: Mapping[int, str] | None = None,
        hard_timeout_subprocess: bool = False,
    ) -> AdaptiveDiscoveryReport:
        if not isinstance(hard_timeout_subprocess, bool):
            raise ValidationError(f"hard_timeout_subprocess must be a bool, got {hard_timeout_subprocess!r}")
        if task not in ("classification", "regression"):
            raise ValidationError(f"Unsupported task: {task!r}")
        if isinstance(time_budget_s, bool) or not math.isfinite(float(time_budget_s)) or float(time_budget_s) <= 0.0:
            raise ValidationError(f"time_budget_s must be finite and > 0, got {time_budget_s!r}")

        import os
        import signal

        has_setsid = hasattr(os, "setsid") and hasattr(os, "killpg") and hasattr(signal, "SIGTERM")
        if hard_timeout_subprocess and has_setsid:
            return self._run_discover_tabular_subprocess(
                X_train,
                y_train,
                X_test=X_test,
                y_test=y_test,
                feature_columns=feature_columns,
                task=task,
                run_id=run_id,
                dataset_id=dataset_id,
                time_budget_s=float(time_budget_s),
                seed=seed,
                include_optional_gbdt=include_optional_gbdt,
                enable_multi_fidelity=enable_multi_fidelity,
                enable_calibration_gate=enable_calibration_gate,
                caruana_max_steps=caruana_max_steps,
                n_jobs=n_jobs,
                execution_profile=execution_profile,
                pruning_policy=pruning_policy,
                enable_feature_evolution=enable_feature_evolution,
                enable_stacking=enable_stacking,
                knowledge_atlas_path=knowledge_atlas_path,
                categorical_indices=categorical_indices,
                categorical_kinds=categorical_kinds,
            )
        timeout_label = "COOPERATIVE_BOUNDARY_CHECKS"
        timeout_note: str | None = None
        if hard_timeout_subprocess and not has_setsid:
            timeout_note = "SUBPROCESS_PROCESS_GROUP_UNAVAILABLE_FALLBACK"
        return self._discover_tabular_core(
            X_train,
            y_train,
            X_test=X_test,
            y_test=y_test,
            feature_columns=feature_columns,
            task=task,
            run_id=run_id,
            dataset_id=dataset_id,
            time_budget_s=time_budget_s,
            seed=seed,
            include_optional_gbdt=include_optional_gbdt,
            enable_multi_fidelity=enable_multi_fidelity,
            enable_calibration_gate=enable_calibration_gate,
            caruana_max_steps=caruana_max_steps,
            n_jobs=n_jobs,
            execution_profile=execution_profile,
            pruning_policy=pruning_policy,
            enable_feature_evolution=enable_feature_evolution,
            enable_stacking=enable_stacking,
            knowledge_atlas_path=knowledge_atlas_path,
            categorical_indices=categorical_indices,
            categorical_kinds=categorical_kinds,
            timeout_enforcement_label=timeout_label,
            timeout_enforcement_note=timeout_note,
        )

    def _run_discover_tabular_subprocess(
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
        include_optional_gbdt: bool | None = None,
        enable_multi_fidelity: bool = True,
        enable_calibration_gate: bool = True,
        caruana_max_steps: int = 20,
        n_jobs: int | None = None,
        execution_profile: ExecutionProfileSpec | str | None = None,
        pruning_policy: str | None = None,
        enable_feature_evolution: bool | None = None,
        enable_stacking: bool | None = None,
        knowledge_atlas_path: str | Path | None = None,
        categorical_indices: Sequence[int] | None = None,
        categorical_kinds: Mapping[int, str] | None = None,
    ) -> AdaptiveDiscoveryReport:
        import json
        import sys
        import tempfile
        import numpy as np

        Xtr = np.asarray(X_train, dtype=np.float64)
        ytr = np.asarray(y_train)
        has_test = X_test is not None and y_test is not None
        Xte = np.asarray(X_test, dtype=np.float64) if has_test else None
        yte = np.asarray(y_test) if has_test else None
        prof_arg: Any = None
        if isinstance(execution_profile, ExecutionProfileSpec):
            prof_arg = execution_profile.name
        elif execution_profile is not None:
            prof_arg = str(execution_profile)
        with tempfile.TemporaryDirectory(prefix="amde_hard_timeout_") as tmp_dir:
            td = Path(tmp_dir)
            np.save(td / "X_train.npy", Xtr, allow_pickle=False)
            if Xte is not None:
                np.save(td / "X_test.npy", Xte, allow_pickle=False)
            cfg = {
                "workspace_dir": str(self.workspace_dir.resolve()),
                "resource_profile": {
                    "requested_memory_mb": self.resources.profile.requested_memory_mb,
                    "configured_limit_mb": self.resources.profile.configured_limit_mb,
                    "max_threads": self.resources.profile.max_threads,
                    "require_hard_limit": self.resources.profile.require_hard_limit,
                },
                "y_train": ytr.tolist(),
                "y_test": yte.tolist() if yte is not None else None,
                "has_test": bool(has_test),
                "feature_columns": list(feature_columns) if feature_columns is not None else None,
                "task": task,
                "run_id": run_id,
                "dataset_id": dataset_id,
                "time_budget_s": float(time_budget_s),
                "seed": int(seed),
                "include_optional_gbdt": include_optional_gbdt,
                "enable_multi_fidelity": bool(enable_multi_fidelity),
                "enable_calibration_gate": bool(enable_calibration_gate),
                "caruana_max_steps": int(caruana_max_steps),
                "n_jobs": n_jobs,
                "execution_profile": prof_arg,
                "pruning_policy": pruning_policy,
                "enable_feature_evolution": enable_feature_evolution,
                "enable_stacking": enable_stacking,
                "knowledge_atlas_path": str(knowledge_atlas_path) if knowledge_atlas_path is not None else None,
                "categorical_indices": list(categorical_indices) if categorical_indices is not None else None,
                "categorical_kinds": {str(k): str(v) for k, v in categorical_kinds.items()} if categorical_kinds is not None else None,
            }
            cfg_path = td / "cfg.json"
            out_path = td / "report.json"
            err_path = td / "stderr.txt"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            src_root = str(Path(__file__).resolve().parents[1])
            child_code = (
                "import json, sys\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from amde_v75.resources import ResourceProfile\n"
                "from amde_v8.discovery_engine import AdaptiveDiscoveryEngine\n"
                "td = Path(sys.argv[2])\n"
                "cfg = json.loads((td / 'cfg.json').read_text(encoding='utf-8'))\n"
                "Xtr = np.load(td / 'X_train.npy', allow_pickle=False)\n"
                "Xte = np.load(td / 'X_test.npy', allow_pickle=False) if cfg['has_test'] else None\n"
                "rp_d = cfg['resource_profile']\n"
                "rp = ResourceProfile(\n"
                "    requested_memory_mb=rp_d['requested_memory_mb'],\n"
                "    configured_limit_mb=rp_d['configured_limit_mb'],\n"
                "    max_threads=rp_d['max_threads'],\n"
                "    require_hard_limit=rp_d['require_hard_limit'],\n"
                ")\n"
                "ck = None if cfg['categorical_kinds'] is None else {int(k): v for k, v in cfg['categorical_kinds'].items()}\n"
                "eng = AdaptiveDiscoveryEngine(cfg['workspace_dir'], resource_profile=rp)\n"
                "rep = eng._discover_tabular_core(\n"
                "    Xtr,\n"
                "    cfg['y_train'],\n"
                "    X_test=Xte,\n"
                "    y_test=cfg['y_test'],\n"
                "    feature_columns=cfg['feature_columns'],\n"
                "    task=cfg['task'],\n"
                "    run_id=cfg['run_id'],\n"
                "    dataset_id=cfg['dataset_id'],\n"
                "    time_budget_s=cfg['time_budget_s'],\n"
                "    seed=cfg['seed'],\n"
                "    include_optional_gbdt=cfg['include_optional_gbdt'],\n"
                "    enable_multi_fidelity=cfg['enable_multi_fidelity'],\n"
                "    enable_calibration_gate=cfg['enable_calibration_gate'],\n"
                "    caruana_max_steps=cfg['caruana_max_steps'],\n"
                "    n_jobs=cfg['n_jobs'],\n"
                "    execution_profile=cfg['execution_profile'],\n"
                "    pruning_policy=cfg['pruning_policy'],\n"
                "    enable_feature_evolution=cfg['enable_feature_evolution'],\n"
                "    enable_stacking=cfg['enable_stacking'],\n"
                "    knowledge_atlas_path=cfg['knowledge_atlas_path'],\n"
                "    categorical_indices=cfg['categorical_indices'],\n"
                "    categorical_kinds=ck,\n"
                "    timeout_enforcement_label='SUBPROCESS_PROCESS_GROUP_HARD_KILL',\n"
                ")\n"
                "(td / 'report.json').write_text(json.dumps(rep.to_dict()), encoding='utf-8')\n"
            )
            rc = _run_subprocess_process_group_hard_timeout(
                [sys.executable, "-c", child_code, src_root, str(td)],
                timeout_s=float(time_budget_s),
                grace_s=0.25,
                stderr_path=err_path,
            )
            if rc != 0 or not out_path.is_file():
                err_tail = err_path.read_text(encoding="utf-8", errors="replace")[-1500:] if err_path.is_file() else ""
                raise RuntimeError(f"Hard-timeout subprocess exited with rc={rc}: {err_tail}")
            raw_rep = json.loads(out_path.read_text(encoding="utf-8"))
        return AdaptiveDiscoveryReport(
            run_id=raw_rep["run_id"],
            mode=raw_rep["mode"],
            task=raw_rep["task"],
            status=raw_rep["status"],
            dataset_sha256=raw_rep["dataset_sha256"],
            selection_decision=raw_rep["selection_decision"],
            selected_members=raw_rep["selected_members"],
            data_quality_warnings=tuple(raw_rep["data_quality_warnings"]),
            calibration_decision=raw_rep["calibration_decision"],
            calibration_metrics=raw_rep["calibration_metrics"],
            cv_summary=raw_rep["cv_summary"],
            test_metrics=raw_rep["test_metrics"],
            pareto_points=tuple(raw_rep["pareto_points"]),
            halving_history=tuple(raw_rep["halving_history"]),
            drift_summary=raw_rep["drift_summary"],
            missing_modality_stress=raw_rep["missing_modality_stress"],
            resource_report=raw_rep["resource_report"],
            plan_artifact_sha256=raw_rep["plan_artifact_sha256"],
            report_artifact_sha256=raw_rep["report_artifact_sha256"],
            ledger_head_seq=int(raw_rep["ledger_head_seq"]),
            elapsed_ms=float(raw_rep["elapsed_ms"]),
            verification_status=raw_rep["verification_status"],
            verification_receipt=raw_rep["verification_receipt"],
            execution_profile=raw_rep["execution_profile"],
            determinism_class=raw_rep["determinism_class"],
            pruning_policy=raw_rep["pruning_policy"],
            effective_n_jobs=int(raw_rep["effective_n_jobs"]),
            phase_budgets_s=raw_rep["phase_budgets_s"],
            phase_timings_ms=raw_rep["phase_timings_ms"],
            feature_evolution_summary=raw_rep["feature_evolution_summary"],
            stacking_summary=raw_rep["stacking_summary"],
            transfer_priors_summary=raw_rep["transfer_priors_summary"],
            resource_budget_snapshot=raw_rep["resource_budget_snapshot"],
        )

    def _discover_tabular_core(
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
        include_optional_gbdt: bool | None = None,
        enable_multi_fidelity: bool = True,
        enable_calibration_gate: bool = True,
        caruana_max_steps: int = 20,
        n_jobs: int | None = None,
        execution_profile: ExecutionProfileSpec | str | None = None,
        pruning_policy: str | None = None,
        enable_feature_evolution: bool | None = None,
        enable_stacking: bool | None = None,
        knowledge_atlas_path: str | Path | None = None,
        categorical_indices: Sequence[int] | None = None,
        categorical_kinds: Mapping[int, str] | None = None,
        timeout_enforcement_label: str = "COOPERATIVE_BOUNDARY_CHECKS",
        timeout_enforcement_note: str | None = None,
    ) -> AdaptiveDiscoveryReport:
        from contextlib import ExitStack, nullcontext
        import tempfile
        import numpy as np
        from sklearn.base import clone
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score

        t0 = time.perf_counter()
        if task not in ("classification", "regression"):
            raise ValidationError(f"Unsupported task: {task!r}")
        if isinstance(time_budget_s, bool) or not math.isfinite(float(time_budget_s)) or float(time_budget_s) <= 0.0:
            raise ValidationError(f"time_budget_s must be finite and > 0, got {time_budget_s!r}")
        prof = resolve_execution_profile(execution_profile, pruning_policy=pruning_policy)
        use_gbdt = prof.include_optional_gbdt if include_optional_gbdt is None else bool(include_optional_gbdt)
        use_fe_evo = prof.enable_feature_evolution if enable_feature_evolution is None else bool(enable_feature_evolution)
        use_stacking = prof.enable_multi_layer_stacking if enable_stacking is None else bool(enable_stacking)
        eff_pruning = prof.pruning_policy if enable_multi_fidelity else "disabled"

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
        cat_exclude_evo, cat_kinds_map, nominal_idxs = _validate_categorical_metadata(
            n_feats, categorical_indices, categorical_kinds
        )

        # 1. Data & Task Intelligence (leak-free: inspects training split ONLY)
        res_snap = detect_process_resources(
            requested_memory_mb=self.resources.profile.requested_memory_mb,
            configured_limit_mb=self.resources.profile.configured_limit_mb,
            allow_gpu=prof.allow_gpu,
            max_threads_cap=self.resources.profile.max_threads,
        )
        eff_n_jobs = min(
            self.resources.profile.max_threads,
            resolve_effective_threads(
                prof,
                requested_n_jobs=n_jobs,
                n_rows=n_rows,
                n_feats=n_feats,
                resources=res_snap,
            ),
        )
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
            n_candidates=8 if use_gbdt else 5,
        )
        cplan = plan_adaptive_compute(
            configured_limit_mb=self.resources.profile.configured_limit_mb,
            max_threads=eff_n_jobs,
            allow_gpu=prof.allow_gpu,
        )
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        mem_rep["timeout_enforcement"] = timeout_enforcement_label
        if timeout_enforcement_note is not None:
            mem_rep["timeout_enforcement_note"] = timeout_enforcement_note
        # Sequential non-overlapping phase budgets summing <= time_budget_s,
        # capped globally by monotonic run_deadline so total budget cannot silently overshoot.
        run_deadline = time.monotonic() + float(time_budget_s)
        phase_budgets_s = allocate_sequential_budgets(float(time_budget_s), prof)
        phase_timings_ms: dict[str, float] = {}

        def _phase_token(phase_key: str) -> CancellationToken:
            rem = max(0.01, run_deadline - time.monotonic())
            alloc = float(phase_budgets_s.get(phase_key) or 0.0)
            return CancellationToken(deadline_s=min(alloc if alloc > 0.0 else rem, rem))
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

        missing_rate = float(np.mean(~np.isfinite(Xtr))) if Xtr.size > 0 else 0.0
        ds_fp = KnowledgeAtlas.compute_dataset_fingerprint(
            task=task,
            n_rows=n_rows,
            n_feats=n_feats,
            missing_rate=missing_rate,
            n_classes=len(classes) if task == "classification" else None,
            modality="tabular",
        )
        atlas_db = Path(knowledge_atlas_path) if knowledge_atlas_path is not None else (self.workspace_dir / "knowledge_atlas.sqlite3")
        transfer_priors: dict[str, Any] = {"advisory_only": True, "enabled": bool(prof.enable_knowledge_transfer), "suggested_members": []}

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
            KnowledgeAtlas(atlas_db) as atlas,
            tempfile.TemporaryDirectory(prefix="amde_disc_") as td,
            ExitStack() as omp_stack,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "v8-adaptive", (n_rows, n_feats), "float64", cols, ds_sha))
            if prof.enable_knowledge_transfer:
                transfer_priors = atlas.retrieve_transfer_priors(fingerprint=ds_fp, exclude_dataset_sha256=ds_sha)
                transfer_priors["enabled"] = True
            atlas.upsert_node(
                f"dataset:{dataset_id}:{ds_sha[:12]}",
                "dataset",
                dataset_id,
                status="OBSERVED",
                metadata={"shape": [n_rows, n_feats], "warnings": list(dq.warnings), "dataset_sha256": ds_sha, "fingerprint": ds_fp},
                provenance={"run_id": run_id},
            )
            plan_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "mode": "tabular",
                "task": task,
                "dataset_id": dataset_id,
                "dataset_sha256": ds_sha,
                "execution_profile": prof.to_dict(),
                "phase_budgets_s": phase_budgets_s,
                "pruning_policy": eff_pruning,
                "effective_n_jobs": eff_n_jobs,
                "budget_policy": budget_policy,
                "compute_plan": cplan.to_dict(),
                "data_quality": dq.to_dict(),
                "classic_capabilities_count": len(reg_summary),
                "failure_frontier_count": len(ff.entries),
                "include_optional_gbdt": use_gbdt,
                "enable_multi_fidelity": eff_pruning != "disabled",
                "enable_feature_evolution": use_fe_evo,
                "enable_stacking": use_stacking,
                "transfer_priors": transfer_priors,
                "seed": seed,
            }
            plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))
            ledger.append(f"{run_id}:plan", "ADAPTIVE_PLAN_CREATED", {"plan_sha256": plan_sha, "regime": budget_policy["regime"], "execution_profile": prof.name, "pruning_policy": eff_pruning}, actor="amde_v8.discovery_engine")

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

            # 3. Adaptive Multi-Fidelity Successive Halving screening (sequential budget + pruning policy)
            # Hoist single OpenMP thread cap once when eff_n_jobs==1 to avoid ~300ms thread-barrier spin on small data.
            if eff_n_jobs == 1:
                try:
                    import threadpoolctl

                    omp_stack.enter_context(threadpoolctl.threadpool_limits(limits=1, user_api="openmp"))
                except ImportError:
                    omp_stack.enter_context(nullcontext())
            full_n_est = int(budget_policy["max_estimators"])
            low_n_est = max(12, full_n_est // 2)
            full_pool = _build_candidate_pool(task, seed=seed, n_estimators=full_n_est, include_optional_gbdt=use_gbdt, n_jobs=eff_n_jobs, temp_dir=td)
            cand_names = [name for name, _ in full_pool]
            # Advisory ordering from verified cross-domain KnowledgeAtlas priors (never skips evaluation).
            prior_suggested = set(transfer_priors.get("suggested_members") or ())
            if prior_suggested:
                cand_names.sort(key=lambda cid: (0 if cid in prior_suggested else 1, cand_names.index(cid)))
            est_map = dict(full_pool)
            halving_history: list[dict[str, Any]] = []
            screened_names = list(cand_names)
            screen_t0 = time.perf_counter()
            if eff_pruning != "disabled" and len(cand_names) >= 4 and n_rows >= 80:
                screen_token = _phase_token("screen")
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

                low_rmap = dict(_build_candidate_pool(task, seed=seed, n_estimators=low_n_est, include_optional_gbdt=use_gbdt, n_jobs=eff_n_jobs, temp_dir=td))
                eval_timings_ms: dict[str, float] = {}
                Xs_tr_enc, Xs_va_enc = _apply_nominal_onehot_fold(Xs[s_tr], Xs[s_va], nominal_idxs)

                def _eval_rung(cid: str, res_level: int) -> float:
                    if screen_token.is_cancelled():
                        return -1e9
                    st0 = time.perf_counter()
                    rmap = low_rmap if res_level == 1 else est_map
                    est = clone(rmap[cid])
                    est.fit(Xs_tr_enc, ys[s_tr])
                    if task == "classification":
                        p_va = np.asarray(est.predict_proba(Xs_va_enc), dtype=np.float64)
                        val = -_multiclass_log_loss(p_va.tolist(), ys[s_va].tolist())
                    else:
                        pr = np.asarray(est.predict(Xs_va_enc), dtype=np.float64)
                        val = -math.sqrt(float(mean_squared_error(ys[s_va], pr)))
                    eval_timings_ms[cid] = (time.perf_counter() - st0) * 1000.0
                    return val

                # `conservative` uses 1 fast screening rung; `delayed` runs multi-rung halving (eta=2).
                halving_eta = 2 if eff_pruning == "delayed" else len(cand_names)
                hist = successive_halving(cand_names, _eval_rung, min_resource=1, eta=halving_eta, maximize=True)
                halving_history = hist
                first_res = [r for r in hist[0]["results"] if r["score"] > -1e8]
                if not first_res:
                    screened_names = list(cand_names)
                else:
                    if eff_pruning == "delayed":
                        keep_k = max(min(6, len(cand_names)), (len(first_res) * 3 + 3) // 4)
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
                ledger.append(f"{run_id}:halving", "MULTI_FIDELITY_SCREENED", {"pruning_policy": eff_pruning, "eta": halving_eta, "input": cand_names, "survivors": screened_names, "screen_timings_ms": {k: round(v, 2) for k, v in eval_timings_ms.items()}}, actor="amde_v8.discovery_engine")
            phase_timings_ms["screen"] = round((time.perf_counter() - screen_t0) * 1000.0, 2)

            # 4. Full-fidelity OOF evaluation (sequential budget, per-fold cancellation, optional fold-local evolution)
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

            # Optional fold-local evolutionary/symbolic feature synthesis (zero leakage!).
            fe_summary: dict[str, Any] | None = None
            fe_truncated = False
            fold_xy_cache: list[tuple[Any, Any]] | None = None
            fe_task = "multiclass" if (task == "classification" and len(classes) > 2) else ("binary" if task == "classification" else "regression")
            fe_t0 = time.perf_counter()
            if use_fe_evo and n_feats >= 2:
                fe_token = _phase_token("feature_evo")
                fold_xy_cache = []
                fold_recipes: list[dict[str, Any]] = []
                total_evals = 0
                total_added = 0
                for f_idx, (tr_i, va_i) in enumerate(oof_splits):
                    if fe_token.is_cancelled():
                        fe_truncated = True
                        break
                    evo_res = fit_feature_evolution(
                        X_oof[tr_i],
                        y_oof[tr_i].astype(np.float64),
                        task=fe_task,
                        allow_symbolic_mutation=prof.enable_symbolic_mutation,
                        categorical_indices=cat_exclude_evo,
                        seed=seed + f_idx,
                        deadline_token=fe_token,
                    )
                    if fe_token.is_cancelled():
                        fe_truncated = True
                        break
                    tr_meds = compute_train_medians(X_oof[tr_i])
                    if nominal_idxs:
                        X_tr_enc, X_va_enc = _apply_nominal_onehot_fold(X_oof[tr_i], X_oof[va_i], nominal_idxs)
                        X_tr_evo_all = apply_feature_evolution(X_oof[tr_i], evo_res, medians=tr_meds)
                        X_va_evo_all = apply_feature_evolution(X_oof[va_i], evo_res, medians=tr_meds)
                        n_evo_cols = len(evo_res.selected)
                        if n_evo_cols > 0:
                            X_tr_aug = np.hstack([X_tr_enc, X_tr_evo_all[:, -n_evo_cols:]])
                            X_va_aug = np.hstack([X_va_enc, X_va_evo_all[:, -n_evo_cols:]])
                        else:
                            X_tr_aug, X_va_aug = X_tr_enc, X_va_enc
                    else:
                        X_tr_aug = apply_feature_evolution(X_oof[tr_i], evo_res, medians=tr_meds)
                        X_va_aug = apply_feature_evolution(X_oof[va_i], evo_res, medians=tr_meds)
                    fold_xy_cache.append((X_tr_aug, X_va_aug))
                    total_evals += evo_res.candidates_evaluated
                    total_added += len(evo_res.selected)
                    fold_recipes.append({"fold": f_idx, "added": len(evo_res.selected), "recipe_sha256": evo_res.recipe_sha256, "formulas": [s.formula for s in evo_res.selected]})
                if fe_truncated:
                    fold_xy_cache = None
                fe_summary = {
                    "enabled": True,
                    "fold_local": True,
                    "truncated_by_budget": fe_truncated,
                    "folds": len(fold_recipes),
                    "candidates_evaluated_total": total_evals,
                    "features_added_total": total_added,
                    "recipes": fold_recipes,
                    "recipes_digest_sha256": canonical_digest_sha256(fold_recipes),
                }
            elif nominal_idxs:
                fold_xy_cache = [
                    _apply_nominal_onehot_fold(X_oof[tr_i], X_oof[va_i], nominal_idxs)
                    for tr_i, va_i in oof_splits
                ]
            phase_timings_ms["feature_evo"] = round((time.perf_counter() - fe_t0) * 1000.0, 2)

            oof_t0 = time.perf_counter()
            oof_token = _phase_token("oof")
            budget_exhausted = bool(fe_truncated)
            reserve_threads = max(1, min(eff_n_jobs, self.resources.profile.max_threads))
            with self.resources.reserve_threads("v8_adaptive_oof", reserve_threads):
                for cid in screened_names:
                    if oof_scores_by_member and oof_token.is_cancelled():
                        budget_exhausted = True
                        break
                    mt0 = time.perf_counter()
                    cand_cancelled = False
                    if task == "classification":
                        oof_p = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                        for f_idx, (tr_i, va_i) in enumerate(oof_splits):
                            if oof_scores_by_member and oof_token.is_cancelled():
                                cand_cancelled = True
                                budget_exhausted = True
                                break
                            X_tr_f, X_va_f = fold_xy_cache[f_idx] if fold_xy_cache is not None else (X_oof[tr_i], X_oof[va_i])
                            est = clone(est_map[cid])
                            est.fit(X_tr_f, y_oof[tr_i])
                            pr = np.asarray(est.predict_proba(X_va_f), dtype=np.float64)
                            if pr.shape[1] == len(classes):
                                oof_p[va_i] = pr
                            else:
                                for col_i, cls_label in enumerate(est.classes_):
                                    oof_p[va_i, int(cls_label)] = pr[:, col_i]
                        if cand_cancelled:
                            break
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
                        for f_idx, (tr_i, va_i) in enumerate(oof_splits):
                            if oof_scores_by_member and oof_token.is_cancelled():
                                cand_cancelled = True
                                budget_exhausted = True
                                break
                            X_tr_f, X_va_f = fold_xy_cache[f_idx] if fold_xy_cache is not None else (X_oof[tr_i], X_oof[va_i])
                            est = clone(est_map[cid])
                            est.fit(X_tr_f, y_oof[tr_i])
                            oof_r[va_i] = np.asarray(est.predict(X_va_f), dtype=np.float64)
                        if cand_cancelled:
                            break
                        el_ms = round((time.perf_counter() - mt0) * 1000.0, 2)
                        rmse = math.sqrt(float(mean_squared_error(y_oof, oof_r)))
                        r2 = float(r2_score(y_oof, oof_r))
                        oof_preds_reg[cid] = oof_r.tolist()
                        raw_oof_metric_by_member[cid] = rmse
                        oof_scores_by_member[cid] = {"rmse": round(rmse, 6), "r2": round(r2, 6), "elapsed_ms": el_ms}
                        pareto_inputs.append({"id": cid, "loss": round(rmse, 6), "elapsed_ms": el_ms})
                        store.record_experiment(f"{run_id}:{cid}", dataset_id, cid, "rmse", rmse, seed, {"r2": r2, "elapsed_ms": el_ms})
            phase_timings_ms["oof"] = round((time.perf_counter() - oof_t0) * 1000.0, 2)

            front = pareto_frontier(pareto_inputs, keys_minimize=("loss", "elapsed_ms"))

            # 5. Leak-free OOF Caruana Ensemble Selection + optional Multi-Layer Cross-Fitted Stacking
            stack_summary: dict[str, Any] | None = None
            stack_res: dict[str, Any] | None = None
            stack_members: list[str] = []
            stack_t0 = time.perf_counter()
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
                    selected_exact_oof = ens_ll
                else:
                    selection_decision = "SELECTED_SINGLE"
                    selected_weights = {best_single: 1.0}
                    selected_oof_p = oof_probas_clf[best_single]
                    selected_exact_oof = best_ll
                if use_stacking and not budget_exhausted and len(oof_probas_clf) >= 2:
                    stack_token = _phase_token("stack")
                    stack_members = sorted(oof_probas_clf.keys())
                    stack_res = evaluate_crossfitted_stacking(
                        task="classification",
                        members=stack_members,
                        oof_by_member=oof_probas_clf,
                        y_true=y_oof,
                        splits=oof_splits,
                        n_classes=len(classes),
                        config=StackedEnsembleConfig(max_layers=prof.max_stack_layers),
                        best_single_score=best_ll,
                        caruana_score=ens_ll,
                        deadline_token=stack_token,
                    )
                    stack_summary = {k: v for k, v in stack_res.items() if k not in ("oof_preds", "fit_l1", "fit_l2", "predict_test_fn")}
                    stack_summary["members"] = list(stack_members)
                    if stack_res["accepted"] and not stack_token.is_cancelled():
                        selection_decision = "SELECTED_STACKED_ENSEMBLE"
                        selected_weights = {m: 0.0 for m in stack_members}
                        selected_oof_p = stack_res["oof_preds"]
                        selected_exact_oof = float(stack_res["best_stack_score_raw"])
                cv_summary = {
                    "oof_rows": int(len(y_oof)),
                    "members": oof_scores_by_member,
                    "best_single": best_single,
                    "best_single_log_loss": round(best_ll, 6),
                    "ensemble_oof_log_loss": round(ens_ll, 6),
                    "selected_oof_log_loss": round(selected_exact_oof, 6),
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
                    selected_exact_oof = ens_rmse
                else:
                    selection_decision = "SELECTED_SINGLE"
                    selected_weights = {best_single: 1.0}
                    selected_exact_oof = best_rmse
                if use_stacking and not budget_exhausted and len(oof_preds_reg) >= 2:
                    stack_token = _phase_token("stack")
                    stack_members = sorted(oof_preds_reg.keys())
                    stack_res = evaluate_crossfitted_stacking(
                        task="regression",
                        members=stack_members,
                        oof_by_member=oof_preds_reg,
                        y_true=y_oof,
                        splits=oof_splits,
                        config=StackedEnsembleConfig(max_layers=prof.max_stack_layers),
                        best_single_score=best_rmse,
                        caruana_score=ens_rmse,
                        deadline_token=stack_token,
                    )
                    stack_summary = {k: v for k, v in stack_res.items() if k not in ("oof_preds", "fit_l1", "fit_l2", "predict_test_fn")}
                    stack_summary["members"] = list(stack_members)
                    if stack_res["accepted"] and not stack_token.is_cancelled():
                        selection_decision = "SELECTED_STACKED_ENSEMBLE"
                        selected_weights = {m: 0.0 for m in stack_members}
                        selected_exact_oof = float(stack_res["best_stack_score_raw"])
                cv_summary = {
                    "oof_rows": int(len(y_oof)),
                    "members": oof_scores_by_member,
                    "best_single": best_single,
                    "best_single_rmse": round(best_rmse, 6),
                    "ensemble_oof_rmse": round(ens_rmse, 6),
                    "selected_oof_rmse": round(selected_exact_oof, 6),
                }
            phase_timings_ms["stack"] = round((time.perf_counter() - stack_t0) * 1000.0, 2)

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
            refit_t0 = time.perf_counter()
            test_metrics: dict[str, Any] = {}
            drift_summary: dict[str, Any] = {}
            if has_test:
                drift_summary = _sample_feature_drift(Xtr, Xte, cols)
                Xtr_fit, Xte_fit = Xtr, Xte
                if use_fe_evo and n_feats >= 2 and not fe_truncated:
                    refit_token = _phase_token("refit_reserve")
                    full_evo = fit_feature_evolution(
                        Xtr,
                        ytr_work.astype(np.float64),
                        task=fe_task,
                        allow_symbolic_mutation=prof.enable_symbolic_mutation,
                        categorical_indices=cat_exclude_evo,
                        seed=seed,
                        deadline_token=refit_token,
                    )
                    full_meds = compute_train_medians(Xtr)
                    if nominal_idxs:
                        Xtr_enc, Xte_enc = _apply_nominal_onehot_fold(Xtr, Xte, nominal_idxs)
                        Xtr_evo_all = apply_feature_evolution(Xtr, full_evo, medians=full_meds)
                        Xte_evo_all = apply_feature_evolution(Xte, full_evo, medians=full_meds)
                        n_evo_cols = len(full_evo.selected)
                        if n_evo_cols > 0:
                            Xtr_fit = np.hstack([Xtr_enc, Xtr_evo_all[:, -n_evo_cols:]])
                            Xte_fit = np.hstack([Xte_enc, Xte_evo_all[:, -n_evo_cols:]])
                        else:
                            Xtr_fit, Xte_fit = Xtr_enc, Xte_enc
                    else:
                        Xtr_fit = apply_feature_evolution(Xtr, full_evo, medians=full_meds)
                        Xte_fit = apply_feature_evolution(Xte, full_evo, medians=full_meds)
                    if fe_summary is not None:
                        fe_summary["full_train_added"] = len(full_evo.selected)
                        fe_summary["full_train_recipe_sha256"] = full_evo.recipe_sha256
                elif nominal_idxs and not fe_truncated:
                    Xtr_fit, Xte_fit = _apply_nominal_onehot_fold(Xtr, Xte, nominal_idxs)
                if task == "classification":
                    if selection_decision == "SELECTED_STACKED_ENSEMBLE" and stack_res is not None and stack_res["predict_test_fn"] is not None:
                        test_by_member: dict[str, Any] = {}
                        for cid in stack_members:
                            est = clone(est_map[cid])
                            est.fit(Xtr_fit, ytr_work)
                            pr = np.asarray(est.predict_proba(Xte_fit), dtype=np.float64)
                            if pr.shape[1] == len(classes):
                                test_by_member[cid] = pr
                            else:
                                aligned = np.zeros((len(yte_work), len(classes)), dtype=np.float64)
                                for col_i, cls_label in enumerate(est.classes_):
                                    aligned[:, int(cls_label)] = pr[:, col_i]
                                test_by_member[cid] = aligned
                        test_p = np.asarray(stack_res["predict_test_fn"](test_by_member), dtype=np.float64)
                    else:
                        test_p = np.zeros((len(yte_work), len(classes)), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            est = clone(est_map[cid])
                            est.fit(Xtr_fit, ytr_work)
                            pr = np.asarray(est.predict_proba(Xte_fit), dtype=np.float64)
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
                    y_true_v = yte_work[valid_mask]
                    p_v = test_p[valid_mask]
                    test_metrics = {
                        "accuracy": round(float(accuracy_score(y_true_v, y_pred[valid_mask])), 6),
                        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_v, y_pred[valid_mask])), 6),
                        "f1_macro": round(float(f1_score(y_true_v, y_pred[valid_mask], average="macro")), 6),
                        "log_loss": round(_multiclass_log_loss(p_v.tolist(), y_true_v.tolist()), 6),
                    }
                    # Post-selection test-only ROC-AUC; never fabricated when classes are missing.
                    present_cls = sorted(set(int(v) for v in y_true_v.tolist()))
                    auc_val: float | None = None
                    if p_v.size > 0 and bool(np.all(np.isfinite(p_v))):
                        if len(classes) == 2 and len(present_cls) == 2 and p_v.shape[1] == 2:
                            auc_val = round(float(roc_auc_score(y_true_v, p_v[:, 1])), 6)
                        elif len(classes) > 2 and len(present_cls) == len(classes) and p_v.shape[1] == len(classes):
                            rsums = p_v.sum(axis=1, keepdims=True)
                            p_norm = np.where(rsums > 0.0, p_v / rsums, 1.0 / len(classes))
                            auc_val = round(
                                float(
                                    roc_auc_score(
                                        y_true_v,
                                        p_norm,
                                        multi_class="ovr",
                                        average="macro",
                                        labels=list(range(len(classes))),
                                    )
                                ),
                                6,
                            )
                    test_metrics["roc_auc"] = auc_val
                    if len(classes) == 2:
                        test_metrics["brier"] = round(brier_score(p_v[:, 1].tolist(), [int(v) for v in y_true_v.tolist()]), 6)
                        test_metrics["ece"] = round(expected_calibration_error(p_v[:, 1].tolist(), [int(v) for v in y_true_v.tolist()], n_bins=8), 6)
                else:
                    if selection_decision == "SELECTED_STACKED_ENSEMBLE" and stack_res is not None and stack_res["predict_test_fn"] is not None:
                        test_by_m_reg: dict[str, Any] = {}
                        for cid in stack_members:
                            est = clone(est_map[cid])
                            est.fit(Xtr_fit, ytr_work)
                            test_by_m_reg[cid] = np.asarray(est.predict(Xte_fit), dtype=np.float64)
                        pred_r = np.asarray(stack_res["predict_test_fn"](test_by_m_reg), dtype=np.float64)
                    else:
                        pred_r = np.zeros(len(yte_work), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            est = clone(est_map[cid])
                            est.fit(Xtr_fit, ytr_work)
                            pred_r += w * np.asarray(est.predict(Xte_fit), dtype=np.float64)
                    test_metrics = {
                        "rmse": round(math.sqrt(float(mean_squared_error(yte_work, pred_r))), 6),
                        "mae": round(float(mean_absolute_error(yte_work, pred_r)), 6),
                        "r2": round(float(r2_score(yte_work, pred_r)), 6),
                    }
            phase_timings_ms["refit_test"] = round((time.perf_counter() - refit_t0) * 1000.0, 2)

            status = "PARTIAL_BUDGET_EXHAUSTED" if budget_exhausted else "COMPLETED"

            # 8. Independent Replay Verification (zero shared cache/fitted estimators with selection step!)
            replay_t0 = time.perf_counter()
            metric_id = "log_loss" if task == "classification" else "rmse"
            exact_reported_oof = float(selected_exact_oof)
            reported_oof_metric = round(exact_reported_oof, 6)
            tol_policy = (
                TolerancePolicy(
                    mode="nondeterministic_bounded",
                    abs_tol=1e-4,
                    rel_tol=1e-4,
                    max_nondet_tol=1e-4,
                    justification="nondeterministic_backend_or_gpu_profile",
                )
                if prof.determinism_class.value == "NONDETERMINISTIC"
                else TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
            )
            replay_spec = TaskReplaySpec(
                orchestrator_id="adaptive_discovery_engine",
                task_id=run_id,
                objective=f"{task}:{metric_id}",
                adapter_id="adaptive_discovery_engine",
                adapter_version="8.1.0",
                input_digest_sha256=ds_sha,
                preprocessing_spec={
                    "kind": "SimpleImputer(median)+StandardScaler(linear)" + ("+FoldOneHot(nominal)" if nominal_idxs else ""),
                    "feature_columns": list(cols),
                    "categorical_indices": list(cat_exclude_evo),
                    "categorical_kinds": {str(k): v for k, v in sorted(cat_kinds_map.items())},
                    "nominal_onehot_applied": bool(nominal_idxs),
                    "feature_evolution_enabled": use_fe_evo,
                    "feature_evolution_digest": fe_summary["recipes_digest_sha256"] if fe_summary else None,
                },
                split_spec={"method": "StratifiedGroupKFold_or_GroupKFold", "n_splits": int(n_splits), "oof_rows": int(len(y_oof))},
                seed=int(seed),
                resource_budget={"time_budget_s": float(max(1e-3, time_budget_s)), "max_threads": int(eff_n_jobs)},
                search_space={"members": sorted(selected_weights.keys()), "include_optional_gbdt": use_gbdt, "execution_profile": prof.name},
                constraints={
                    "caruana_max_steps": int(caruana_max_steps),
                    "enable_multi_fidelity": eff_pruning != "disabled",
                    "pruning_policy": eff_pruning,
                    "determinism_class": prof.determinism_class.value,
                    "stacking_topology_sha256": stack_summary["topology_sha256"] if stack_summary else None,
                },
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
                    fresh_fold_xy: list[tuple[Any, Any]] | None = None
                    if use_fe_evo and n_feats >= 2 and not fe_truncated:
                        fresh_fold_xy = []
                        for f_idx, (tr_i, va_i) in enumerate(fresh_splits):
                            evo_r = fit_feature_evolution(
                                X_oof[tr_i],
                                y_oof[tr_i].astype(np.float64),
                                task=fe_task,
                                allow_symbolic_mutation=prof.enable_symbolic_mutation,
                                categorical_indices=cat_exclude_evo,
                                seed=seed + f_idx,
                            )
                            tm = compute_train_medians(X_oof[tr_i])
                            if nominal_idxs:
                                xtr_e, xva_e = _apply_nominal_onehot_fold(X_oof[tr_i], X_oof[va_i], nominal_idxs)
                                xtr_ev = apply_feature_evolution(X_oof[tr_i], evo_r, medians=tm)
                                xva_ev = apply_feature_evolution(X_oof[va_i], evo_r, medians=tm)
                                ne = len(evo_r.selected)
                                fresh_fold_xy.append(
                                    (np.hstack([xtr_e, xtr_ev[:, -ne:]]), np.hstack([xva_e, xva_ev[:, -ne:]]))
                                    if ne > 0
                                    else (xtr_e, xva_e)
                                )
                            else:
                                fresh_fold_xy.append(
                                    (apply_feature_evolution(X_oof[tr_i], evo_r, medians=tm), apply_feature_evolution(X_oof[va_i], evo_r, medians=tm))
                                )
                    elif nominal_idxs:
                        fresh_fold_xy = [
                            _apply_nominal_onehot_fold(X_oof[tr_i], X_oof[va_i], nominal_idxs)
                            for tr_i, va_i in fresh_splits
                        ]
                    cand_digest = canonical_digest_sha256(
                        {
                            "members": selected_weights,
                            "selection_decision": selection_decision,
                            "stacking_topology_sha256": stack_summary["topology_sha256"] if stack_summary else None,
                            "fe_digest": fe_summary["recipes_digest_sha256"] if fe_summary else None,
                        }
                    )
                    stack_replay_ok = True
                    if selection_decision == "SELECTED_STACKED_ENSEMBLE" and stack_res is not None:
                        rpl_l0: dict[str, Any] = {}
                        for cid in stack_members:
                            if task == "classification":
                                rp = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                                for f_idx, (tr_i, va_i) in enumerate(fresh_splits):
                                    xf_tr, xf_va = fresh_fold_xy[f_idx] if fresh_fold_xy is not None else (X_oof[tr_i], X_oof[va_i])
                                    est = clone(est_map[cid])
                                    est.fit(xf_tr, y_oof[tr_i])
                                    pr = np.asarray(est.predict_proba(xf_va), dtype=np.float64)
                                    if pr.shape[1] == len(classes):
                                        rp[va_i] = pr
                                    else:
                                        for col_i, cls_label in enumerate(est.classes_):
                                            rp[va_i, int(cls_label)] = pr[:, col_i]
                                rpl_l0[cid] = rp
                            else:
                                rr = np.zeros(len(y_oof), dtype=np.float64)
                                for f_idx, (tr_i, va_i) in enumerate(fresh_splits):
                                    xf_tr, xf_va = fresh_fold_xy[f_idx] if fresh_fold_xy is not None else (X_oof[tr_i], X_oof[va_i])
                                    est = clone(est_map[cid])
                                    est.fit(xf_tr, y_oof[tr_i])
                                    rr[va_i] = np.asarray(est.predict(xf_va), dtype=np.float64)
                                rpl_l0[cid] = rr
                        exact_bs = float(best_ll if task == "classification" else best_rmse)
                        exact_cs = float(ens_ll if task == "classification" else ens_rmse)
                        rpl_stack = evaluate_crossfitted_stacking(
                            task=task,
                            members=stack_members,
                            oof_by_member=rpl_l0,
                            y_true=y_oof,
                            splits=fresh_splits,
                            n_classes=len(classes) if task == "classification" else None,
                            config=StackedEnsembleConfig(max_layers=prof.max_stack_layers),
                            best_single_score=exact_bs,
                            caruana_score=exact_cs,
                        )
                        stack_replay_ok = bool(rpl_stack["accepted"]) and (
                            rpl_stack["selected_layers"] == stack_summary["selected_layers"]
                        )
                        replayed_metric = float(rpl_stack["best_stack_score_raw"])
                    elif task == "classification":
                        rpl_p = np.zeros((len(y_oof), len(classes)), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            for f_idx, (tr_i, va_i) in enumerate(fresh_splits):
                                xf_tr, xf_va = fresh_fold_xy[f_idx] if fresh_fold_xy is not None else (X_oof[tr_i], X_oof[va_i])
                                est = clone(est_map[cid])
                                est.fit(xf_tr, y_oof[tr_i])
                                pr = np.asarray(est.predict_proba(xf_va), dtype=np.float64)
                                if pr.shape[1] == len(classes):
                                    rpl_p[va_i] += w * pr
                                else:
                                    for col_i, cls_label in enumerate(est.classes_):
                                        rpl_p[va_i, int(cls_label)] += w * pr[:, col_i]
                        replayed_metric = _multiclass_log_loss(rpl_p.tolist(), y_oof.tolist())
                    else:
                        rpl_r = np.zeros(len(y_oof), dtype=np.float64)
                        for cid, w in selected_weights.items():
                            for f_idx, (tr_i, va_i) in enumerate(fresh_splits):
                                xf_tr, xf_va = fresh_fold_xy[f_idx] if fresh_fold_xy is not None else (X_oof[tr_i], X_oof[va_i])
                                est = clone(est_map[cid])
                                est.fit(xf_tr, y_oof[tr_i])
                                rpl_r[va_i] += w * np.asarray(est.predict(xf_va), dtype=np.float64)
                        replayed_metric = math.sqrt(float(mean_squared_error(y_oof, rpl_r)))
                    within_tol, abs_diff = compare_metric_with_tolerance(exact_reported_oof, replayed_metric, tol_policy)
                    r_checks = [
                        {"check": "fresh_oof_replay_match", "ok": within_tol, "reported": exact_reported_oof, "replayed": replayed_metric, "abs_diff": abs_diff},
                        {"check": "reported_summary_rounded_consistency", "ok": abs(round(exact_reported_oof, 6) - reported_oof_metric) <= 1e-6},
                        {"check": "stack_replay_topology_match", "ok": bool(stack_replay_ok)},
                    ]
                    ver_receipt = make_verification_receipt(
                        receipt_id=f"ade:{run_id}:{replay_spec.spec_sha256()[:12]}",
                        spec=replay_spec,
                        candidate_id=selection_decision,
                        candidate_digest_sha256=cand_digest,
                        artifact_digest_sha256=plan_sha,
                        verifier_id="adaptive-engine-independent-replay-v8",
                        verifier_version="1.1.0",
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
            phase_timings_ms["replay_verify"] = round((time.perf_counter() - replay_t0) * 1000.0, 2)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            ver_receipt_dict = None if ver_receipt is None else ver_receipt.to_dict()
            exp_node_id = f"exp:{run_id}:{ds_sha[:12]}"
            atlas.upsert_node(
                exp_node_id,
                "experiment",
                f"{run_id}:{selection_decision}",
                status=ver_status.value,
                metadata={
                    "members": selected_weights,
                    "member_role": "stack_l0_member" if selection_decision == "SELECTED_STACKED_ENSEMBLE" else "blend_weight",
                    "calibration_decision": cal_decision,
                    "test_metrics": test_metrics,
                    "execution_profile": prof.name,
                    "independent_replay_verified": ver_status == TruthfulVerificationStatus.VERIFIED,
                    "verification_reason": ver_reason,
                    "replay_spec_sha256": replay_spec.spec_sha256(),
                    "receipt_sha256": None if ver_receipt is None else ver_receipt.receipt_sha256,
                },
                provenance={"plan_artifact_sha256": plan_sha},
            )
            atlas.add_edge(exp_node_id, "EVALUATED_ON", f"dataset:{dataset_id}:{ds_sha[:12]}", evidence={"task": task})
            if ver_status == TruthfulVerificationStatus.VERIFIED:
                atlas.record_run_prior(
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_sha256=ds_sha,
                    fingerprint=ds_fp,
                    selected_members=selected_weights,
                    verification_status=ver_status.value,
                    metric_name=metric_id,
                    metric_value=exact_reported_oof,
                    exp_node_id=exp_node_id,
                    member_role="stack_l0_member" if selection_decision == "SELECTED_STACKED_ENSEMBLE" else "blend_weight",
                )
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
                "resource_budget_snapshot": res_snap.to_dict(),
                "execution_profile": prof.name,
                "determinism_class": prof.determinism_class.value,
                "pruning_policy": eff_pruning,
                "effective_n_jobs": eff_n_jobs,
                "phase_budgets_s": phase_budgets_s,
                "phase_timings_ms": phase_timings_ms,
                "feature_evolution_summary": fe_summary,
                "stacking_summary": stack_summary,
                "transfer_priors_summary": transfer_priors,
                "plan_artifact_sha256": plan_sha,
                "replay_spec": replay_spec.to_dict(),
                "verification_status": ver_status.value,
                "verification_receipt": ver_receipt_dict,
                "elapsed_ms": elapsed_ms,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(report_doc).encode("utf-8"))
            ledger.append(f"{run_id}:done", "ADAPTIVE_DISCOVERY_COMPLETED", {"report_sha256": rep_sha, "selection": selection_decision, "status": status, "verification_status": ver_status.value, "execution_profile": prof.name}, actor="amde_v8.discovery_engine")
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
            execution_profile=prof.name,
            determinism_class=prof.determinism_class.value,
            pruning_policy=eff_pruning,
            effective_n_jobs=eff_n_jobs,
            phase_budgets_s=phase_budgets_s,
            phase_timings_ms=phase_timings_ms,
            feature_evolution_summary=fe_summary,
            stacking_summary=stack_summary,
            transfer_priors_summary=transfer_priors,
            resource_budget_snapshot=res_snap.to_dict(),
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
        mem_rep["timeout_enforcement"] = "COOPERATIVE_BOUNDARY_CHECKS"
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
