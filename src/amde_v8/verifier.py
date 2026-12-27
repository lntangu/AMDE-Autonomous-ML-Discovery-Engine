"""Independent verification & adversarial challenger components (implement V7.5 protocols).

Enforces separation of duties: candidate generators (`DiscoveryStrategy`) never self-approve.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from amde_v75.classic import assert_zero_duplicate_leakage, validate_schema_columns
from amde_v75.core import ValidationError, strict_json_dumps
from amde_v75.data import ArtifactRegistry, sha256_bytes
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
)


def _derive_replay_spec(
    *,
    contract: Mapping[str, Any],
    X_rows: Sequence[Sequence[float]],
    y_rows: Sequence[Any],
    cols: Sequence[str],
    candidate_spec: Mapping[str, Any],
    cv_folds: int,
    seed: int,
    task: str,
    metric_id: str,
    tol_policy: TolerancePolicy,
) -> TaskReplaySpec:
    supplied = contract.get("replay_spec")
    if supplied is not None:
        if isinstance(supplied, TaskReplaySpec):
            supplied.validate()
            return supplied
        if isinstance(supplied, Mapping):
            return TaskReplaySpec.from_dict(supplied)
        raise ValidationError("contract['replay_spec'] must be a TaskReplaySpec or mapping")
    input_sha = sha256_bytes(
        strict_json_dumps({"X": [list(r) for r in X_rows], "y": list(y_rows), "cols": list(cols)}).encode("utf-8")
    )
    family = str(candidate_spec.get("family", ""))
    prep_kind = "StandardScaler" if family in ("logistic_regression", "ridge") else "none"
    return TaskReplaySpec(
        orchestrator_id=str(contract.get("orchestrator_id", "discovery_pipeline")),
        task_id=str(contract.get("task_id", f"{task}:{metric_id}")),
        objective=f"{task}:{metric_id}",
        adapter_id=str(contract.get("adapter_id", "discovery_pipeline")),
        adapter_version=str(contract.get("adapter_version", "8.0.0")),
        input_digest_sha256=input_sha,
        preprocessing_spec={"kind": prep_kind, "feature_columns": list(cols)},
        split_spec={"method": "GroupKFold", "cv_folds": int(cv_folds)},
        seed=int(seed),
        resource_budget={"max_threads": int(contract.get("max_threads", 1))},
        search_space={"family": family, "params": dict(candidate_spec.get("params", {}))},
        constraints={"zero_duplicate_leakage": True},
        environment_fingerprint=default_environment_fingerprint(),
        output_contract={"metric_id": metric_id, "direction": "maximize" if metric_id in ("accuracy", "r2", "f1_macro", "balanced_accuracy") else "minimize"},
        tolerance_policy=tol_policy,
    )


class ReplayIndependentVerifier:
    """Implements `amde_v75.extensions.IndependentVerifier` via independent CAS check + deterministic replay."""

    name = "replay-independent-verifier-v8"
    version = "1.1.0"

    def __init__(self, registry: ArtifactRegistry) -> None:
        self.registry = registry

    def verify(self, artifact_digest: str, contract: Mapping[str, Any]) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        raw = self.registry.get_bytes(artifact_digest)
        cas_ok = sha256_bytes(raw) == artifact_digest
        checks.append({"check": "cas_sha256_integrity", "ok": cas_ok})

        import json

        cas_payload = json.loads(raw.decode("utf-8"))
        supplied_payload = contract.get("payload")
        if supplied_payload is not None and strict_json_dumps(supplied_payload) != strict_json_dumps(cas_payload):
            checks.append({"check": "cas_payload_exact_match", "ok": False})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "caller_payload_mismatch_vs_cas", "checks": checks, "receipt": None}
        payload = cas_payload

        # Check duplicate-group leakage independently against raw dataset split if supplied
        X_rows: Sequence[Sequence[float]] | None = contract.get("X_rows")
        y_rows: Sequence[Any] | None = contract.get("y")
        cols: Sequence[str] | None = contract.get("feature_columns")
        raw_cv_folds = contract.get("cv_folds", 3)
        raw_seed = contract.get("seed", 42)
        if isinstance(raw_cv_folds, bool) or not isinstance(raw_cv_folds, int) or raw_cv_folds < 2:
            checks.append({"check": "valid_cv_folds", "ok": False})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "invalid_cv_folds", "checks": checks, "receipt": None}
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            checks.append({"check": "valid_seed", "ok": False})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "invalid_seed_bool_or_non_int", "checks": checks, "receipt": None}
        cv_folds = int(raw_cv_folds)
        seed = int(raw_seed)
        task = str(contract.get("task", "classification"))
        metric_id = str(contract.get("metric_id", "accuracy" if task == "classification" else "r2"))
        import math

        raw_cv_score = payload.get("cv_score")
        if isinstance(raw_cv_score, bool) or not isinstance(raw_cv_score, (int, float)) or not math.isfinite(float(raw_cv_score)):
            checks.append({"check": "valid_reported_cv_score", "ok": False})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "invalid_reported_cv_score", "checks": checks, "receipt": None}
        reported_score = float(raw_cv_score)
        candidate_spec = dict(payload["candidate"])
        cand_id = str(candidate_spec.get("candidate_id") or candidate_spec.get("family") or "candidate")
        cand_digest = canonical_digest_sha256(candidate_spec)

        if X_rows is None or y_rows is None or cols is None:
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "missing_raw_dataset_for_replay", "checks": checks, "receipt": None}

        if "tolerance_policy" in contract and contract["tolerance_policy"] is not None:
            raw_tp = contract["tolerance_policy"]
            tol_policy = raw_tp if isinstance(raw_tp, TolerancePolicy) else TolerancePolicy.from_dict(raw_tp)
        else:
            replay_tol = float(contract.get("replay_tol", 1e-12))
            if replay_tol == 0.0:
                tol_policy = TolerancePolicy(mode="exact", abs_tol=0.0, rel_tol=0.0)
            elif replay_tol <= 1e-5:
                tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=replay_tol, rel_tol=0.0)
            else:
                tol_policy = TolerancePolicy(
                    mode="nondeterministic_bounded",
                    abs_tol=replay_tol,
                    rel_tol=0.0,
                    max_nondet_tol=replay_tol,
                    justification="explicit_contract_replay_tol",
                )

        try:
            replay_spec = _derive_replay_spec(
                contract=contract,
                X_rows=X_rows,
                y_rows=y_rows,
                cols=cols,
                candidate_spec=candidate_spec,
                cv_folds=cv_folds,
                seed=seed,
                task=task,
                metric_id=metric_id,
                tol_policy=tol_policy,
            )
        except ValidationError as exc:
            checks.append({"check": "replay_spec_valid", "ok": False, "error": str(exc)})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": f"invalid_replay_spec:{exc}", "checks": checks, "receipt": None}

        expected_spec_sha = contract.get("expected_spec_sha256")
        if expected_spec_sha is not None and replay_spec.spec_sha256() != expected_spec_sha:
            checks.append({"check": "replay_spec_sha256_match", "ok": False})
            receipt = make_verification_receipt(
                receipt_id=f"riv:{artifact_digest[:12]}:{cand_id}",
                spec=replay_spec,
                candidate_id=cand_id,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=artifact_digest,
                verifier_id=self.name,
                verifier_version=self.version,
                verdict="REJECTED",
                reported_metric=reported_score,
                replayed_metric=None,
                abs_diff=None,
                within_tolerance=False,
                checks=checks,
                reason="replay_spec_sha256_mismatch",
                source_role="VERIFIER",
                isolated_replay=False,
            )
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "replay_spec_sha256_mismatch", "checks": checks, "receipt": receipt.to_dict()}

        # Verify actual dataset input digest matches replay_spec (blocks stale/modified input attacks!).
        actual_input_sha = sha256_bytes(
            strict_json_dumps({"X": [list(r) for r in X_rows], "y": list(y_rows), "cols": list(cols)}).encode("utf-8")
        )
        if actual_input_sha != replay_spec.input_digest_sha256:
            checks.append({"check": "input_digest_match", "ok": False})
            receipt = make_verification_receipt(
                receipt_id=f"riv:{artifact_digest[:12]}:{cand_id}",
                spec=replay_spec,
                candidate_id=cand_id,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=artifact_digest,
                verifier_id=self.name,
                verifier_version=self.version,
                verdict="REJECTED",
                reported_metric=reported_score,
                replayed_metric=None,
                abs_diff=None,
                within_tolerance=False,
                checks=checks,
                reason="input_digest_mismatch",
                source_role="VERIFIER",
                isolated_replay=False,
            )
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "input_digest_mismatch", "checks": checks, "receipt": receipt.to_dict()}
        checks.append({"check": "input_digest_match", "ok": True})

        # Strict schema check (PR-013)
        expected_cols = tuple(payload["feature_columns"])
        validate_schema_columns(expected_cols, cols)
        checks.append({"check": "schema_columns_exact", "ok": True})

        # Require AND verify every bound field in replay_spec against actual execution parameters (E#3 / R2).
        family = str(candidate_spec["family"])
        params = dict(candidate_spec.get("params", {}))
        expected_prep = "StandardScaler" if family in ("logistic_regression", "ridge") else "none"
        expected_dir = "maximize" if metric_id in ("accuracy", "r2", "f1_macro", "balanced_accuracy") else "minimize"
        env_now = default_environment_fingerprint()
        mismatch_reason: str | None = None
        if replay_spec.seed != seed:
            checks.append({"check": "seed_match", "ok": False})
            mismatch_reason = "seed_mismatch_vs_replay_spec"
        elif replay_spec.split_spec.get("cv_folds") != cv_folds or isinstance(replay_spec.split_spec.get("cv_folds"), bool):
            checks.append({"check": "split_cv_folds_match", "ok": False})
            mismatch_reason = "split_cv_folds_mismatch_vs_replay_spec"
        elif replay_spec.split_spec.get("method") != "GroupKFold":
            checks.append({"check": "split_method_match", "ok": False})
            mismatch_reason = "split_method_mismatch_vs_replay_spec"
        elif replay_spec.preprocessing_spec.get("kind") != expected_prep:
            checks.append({"check": "preprocessing_match", "ok": False})
            mismatch_reason = "preprocessing_mismatch_vs_replay_spec"
        elif replay_spec.search_space.get("family") != family:
            checks.append({"check": "search_space_family_match", "ok": False})
            mismatch_reason = "search_space_family_mismatch_vs_replay_spec"
        elif not isinstance(replay_spec.search_space.get("params"), Mapping) or canonical_digest_sha256(dict(replay_spec.search_space["params"])) != canonical_digest_sha256(params):
            checks.append({"check": "search_space_params_match", "ok": False})
            mismatch_reason = "search_space_params_mismatch_vs_replay_spec"
        elif replay_spec.output_contract.get("metric_id") != metric_id:
            checks.append({"check": "output_metric_match", "ok": False})
            mismatch_reason = "output_metric_mismatch_vs_replay_spec"
        elif replay_spec.output_contract.get("direction") != expected_dir:
            checks.append({"check": "output_direction_match", "ok": False})
            mismatch_reason = "output_direction_mismatch_vs_replay_spec"
        elif replay_spec.adapter_version != str(contract.get("adapter_version", "8.0.0")):
            checks.append({"check": "adapter_version_match", "ok": False})
            mismatch_reason = "adapter_version_mismatch_vs_replay_spec"
        elif replay_spec.environment_fingerprint.get("python_version") != env_now["python_version"]:
            checks.append({"check": "environment_python_match", "ok": False})
            mismatch_reason = "environment_python_mismatch_vs_replay_spec"
        elif replay_spec.environment_fingerprint.get("platform") != env_now["platform"]:
            checks.append({"check": "environment_platform_match", "ok": False})
            mismatch_reason = "environment_platform_mismatch_vs_replay_spec"
        if mismatch_reason is not None:
            receipt = make_verification_receipt(
                receipt_id=f"riv:{artifact_digest[:12]}:{cand_id}",
                spec=replay_spec,
                candidate_id=cand_id,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=artifact_digest,
                verifier_id=self.name,
                verifier_version=self.version,
                verdict="REJECTED",
                reported_metric=reported_score,
                replayed_metric=None,
                abs_diff=None,
                within_tolerance=False,
                checks=checks,
                reason=mismatch_reason,
                source_role="VERIFIER",
                isolated_replay=False,
            )
            return {"verifier": self.name, "verdict": "REJECTED", "reason": mismatch_reason, "checks": checks, "receipt": receipt.to_dict()}

        # Independent replay using fresh estimator (zero shared cache with generator/executor!)
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import Ridge
        from sklearn.model_selection import GroupKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from amde_v8.compat import build_logistic_regression

        row_groups: dict[str, int] = {}
        groups = []
        for r in X_rows:
            k = sha256_bytes(strict_json_dumps(list(r)).encode("utf-8"))[:16]
            if k not in row_groups:
                row_groups[k] = len(row_groups)
            groups.append(row_groups[k])
        X = np.asarray(X_rows, dtype=np.float64)
        y = np.asarray(y_rows)
        g_arr = np.asarray(groups, dtype=np.int64)
        splitter = GroupKFold(n_splits=cv_folds)
        splits = list(splitter.split(X, y, g_arr))
        for tr, va in splits:
            assert_zero_duplicate_leakage([X_rows[i] for i in tr], [X_rows[i] for i in va])
        checks.append({"check": "zero_duplicate_leakage", "ok": True})
        if task == "classification":
            if family == "logistic_regression":
                est = make_pipeline(
                    StandardScaler(),
                    build_logistic_regression(
                        c_value=float(params.get("C", 1.0)),
                        max_iter=500,
                        random_state=seed,
                    ),
                )
            elif family == "random_forest":
                est = RandomForestClassifier(
                    n_estimators=int(params.get("n_estimators", 32)),
                    max_depth=params.get("max_depth"),
                    random_state=seed,
                )
            else:
                return {"verifier": self.name, "verdict": "REJECTED", "reason": f"unknown_family:{family}", "checks": checks, "receipt": None}
        else:
            if family == "ridge":
                est = make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("alpha", 1.0))))
            elif family == "random_forest":
                est = RandomForestRegressor(
                    n_estimators=int(params.get("n_estimators", 32)),
                    max_depth=params.get("max_depth"),
                    random_state=seed,
                )
            else:
                return {"verifier": self.name, "verdict": "REJECTED", "reason": f"unknown_family:{family}", "checks": checks, "receipt": None}

        scores = cross_val_score(est, X, y, cv=splits, scoring=metric_id)
        replayed = float(np.mean(scores))
        replay_ok, delta = compare_metric_with_tolerance(reported_score, replayed, tol_policy)
        checks.append({"check": "deterministic_replay_match", "ok": replay_ok, "reported": reported_score, "replayed": replayed, "abs_diff": delta})
        verdict = "VERIFIED" if all(c["ok"] for c in checks) else "REJECTED"
        receipt = make_verification_receipt(
            receipt_id=f"riv:{artifact_digest[:12]}:{cand_id}",
            spec=replay_spec,
            candidate_id=cand_id,
            candidate_digest_sha256=cand_digest,
            artifact_digest_sha256=artifact_digest,
            verifier_id=self.name,
            verifier_version=self.version,
            verdict=verdict,
            reported_metric=reported_score,
            replayed_metric=replayed,
            abs_diff=delta,
            within_tolerance=replay_ok,
            checks=checks,
            reason="verified" if verdict == "VERIFIED" else "replay_mismatch_or_check_failed",
            source_role="VERIFIER",
            isolated_replay=False,
        )
        return {
            "verifier": self.name,
            "verdict": verdict,
            "replayed_score": replayed,
            "abs_diff": delta,
            "checks": checks,
            "replay_spec_sha256": replay_spec.spec_sha256(),
            "receipt": receipt.to_dict(),
        }


class BaselineMarginChallenger:
    """Implements `amde_v75.extensions.Challenger` by comparing against trivial Dummy baseline & stability floor."""

    name = "baseline-margin-challenger-v8"

    def challenge(self, claim: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.model_selection import GroupKFold, cross_val_score

        task = str(claim["task"])
        metric_id = str(claim["metric_id"])
        cand_score = float(claim["cv_score"])
        cand_std = float(claim.get("cv_std", 0.0))
        min_margin = float(evidence.get("min_margin_over_dummy", 0.05))
        max_std = float(evidence.get("max_cv_std", 0.30))

        X_rows = evidence["X_rows"]
        y_rows = evidence["y"]
        cv_folds = int(evidence.get("cv_folds", 3))

        row_groups: dict[str, int] = {}
        groups = []
        for r in X_rows:
            k = sha256_bytes(strict_json_dumps(list(r)).encode("utf-8"))[:16]
            if k not in row_groups:
                row_groups[k] = len(row_groups)
            groups.append(row_groups[k])
        X = np.asarray(X_rows, dtype=np.float64)
        y = np.asarray(y_rows)
        splits = list(GroupKFold(n_splits=cv_folds).split(X, y, np.asarray(groups, dtype=np.int64)))

        dummy = DummyClassifier(strategy="most_frequent") if task == "classification" else DummyRegressor(strategy="mean")
        dummy_score = float(np.mean(cross_val_score(dummy, X, y, cv=splits, scoring=metric_id)))
        margin = cand_score - dummy_score
        issues: list[str] = []
        if margin < min_margin:
            issues.append(f"insufficient_margin_over_dummy:{margin:.4f}<{min_margin:.4f}")
        if cand_std > max_std:
            issues.append(f"excessive_fold_variance:{cand_std:.4f}>{max_std:.4f}")
        if evidence.get("refuted_blocklist_hit"):
            issues.append(f"refuted_claim_hit:{evidence['refuted_blocklist_hit']}")
        return {
            "challenger": self.name,
            "verdict": "PASSED" if not issues else "CHALLENGED",
            "dummy_baseline_score": round(dummy_score, 6),
            "margin_over_dummy": round(margin, 6),
            "cv_std": round(cand_std, 6),
            "issues": issues,
        }
