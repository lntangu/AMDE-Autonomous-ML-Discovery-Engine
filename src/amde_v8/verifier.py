"""Independent verification & adversarial challenger components (implement V7.5 protocols).

Enforces separation of duties: candidate generators (`DiscoveryStrategy`) never self-approve.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from amde_v75.classic import assert_zero_duplicate_leakage, validate_schema_columns
from amde_v75.core import strict_json_dumps
from amde_v75.data import ArtifactRegistry, sha256_bytes


class ReplayIndependentVerifier:
    """Implements `amde_v75.extensions.IndependentVerifier` via independent CAS check + deterministic replay."""

    name = "replay-independent-verifier-v8"

    def __init__(self, registry: ArtifactRegistry) -> None:
        self.registry = registry

    def verify(self, artifact_digest: str, contract: Mapping[str, Any]) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        raw = self.registry.get_bytes(artifact_digest)
        checks.append({"check": "cas_sha256_integrity", "ok": sha256_bytes(raw) == artifact_digest})

        import json

        cas_payload = json.loads(raw.decode("utf-8"))
        supplied_payload = contract.get("payload")
        if supplied_payload is not None and strict_json_dumps(supplied_payload) != strict_json_dumps(cas_payload):
            checks.append({"check": "cas_payload_exact_match", "ok": False})
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "caller_payload_mismatch_vs_cas", "checks": checks}
        payload = cas_payload

        # Check duplicate-group leakage independently against raw dataset split if supplied
        X_rows: Sequence[Sequence[float]] | None = contract.get("X_rows")
        y_rows: Sequence[Any] | None = contract.get("y")
        cols: Sequence[str] | None = contract.get("feature_columns")
        cv_folds = int(contract.get("cv_folds", 3))
        seed = int(contract.get("seed", 42))
        task = str(contract.get("task", "classification"))
        metric_id = str(contract.get("metric_id", "accuracy" if task == "classification" else "r2"))
        reported_score = float(payload["cv_score"])
        candidate_spec = dict(payload["candidate"])

        if X_rows is None or y_rows is None or cols is None:
            return {"verifier": self.name, "verdict": "REJECTED", "reason": "missing_raw_dataset_for_replay", "checks": checks}

        # Strict schema check (PR-013)
        expected_cols = tuple(payload["feature_columns"])
        validate_schema_columns(expected_cols, cols)
        checks.append({"check": "schema_columns_exact", "ok": True})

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

        family = str(candidate_spec["family"])
        params = dict(candidate_spec.get("params", {}))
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
                return {"verifier": self.name, "verdict": "REJECTED", "reason": f"unknown_family:{family}", "checks": checks}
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
                return {"verifier": self.name, "verdict": "REJECTED", "reason": f"unknown_family:{family}", "checks": checks}

        scores = cross_val_score(est, X, y, cv=splits, scoring=metric_id)
        replayed = float(np.mean(scores))
        delta = abs(replayed - reported_score)
        tol = float(contract.get("replay_tol", 1e-12))
        replay_ok = delta <= tol
        checks.append({"check": "deterministic_replay_match", "ok": replay_ok, "reported": reported_score, "replayed": replayed, "abs_diff": delta})
        verdict = "VERIFIED" if all(c["ok"] for c in checks) else "REJECTED"
        return {"verifier": self.name, "verdict": verdict, "replayed_score": replayed, "abs_diff": delta, "checks": checks}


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
