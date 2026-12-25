"""Working Classic AutoML & Discovery Foundation (lazy sklearn/numpy per `PR-010`).

Enforces AGKTI rules:
- `PR-003`: Duplicate/group-row leakage guard across train/val splits.
- `PR-004`: Evaluation cache keys bind `(dataset_sha256, metric_id, candidate_id, seed)`.
- `PR-010`: Zero eager `numpy`/`sklearn` imports at module import time.
- `PR-013`: Strict schema-column validation (extra/missing/reordered rejected) at predict time.
- `PR-026`: Safe JSON metadata persistence (zero `pickle.load`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Sequence

from amde_v75.core import ValidationError, strict_json_dumps
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger


@dataclass(frozen=True)
class ClassicResult:
    task: str
    metric_id: str
    best_model: str
    cv_score: float
    candidates_evaluated: list[dict[str, Any]]
    cache_hits: int
    feature_columns: tuple[str, ...]
    artifact_sha256: str
    run_id: str


def _row_hash(row: Sequence[Any]) -> str:
    return hashlib.sha256(strict_json_dumps(list(row)).encode("utf-8")).hexdigest()[:16]


def validate_schema_columns(expected: tuple[str, ...], actual: Sequence[str]) -> None:
    act = tuple(actual)
    if act != expected:
        missing = sorted(set(expected) - set(act))
        extra = sorted(set(act) - set(expected))
        raise ValidationError(
            f"Schema column mismatch (PR-013): expected={list(expected)} actual={list(act)} missing={missing} extra={extra}"
        )


def assert_zero_duplicate_leakage(train_rows: Sequence[Sequence[Any]], val_rows: Sequence[Sequence[Any]]) -> None:
    train_hashes = {_row_hash(r) for r in train_rows}
    overlap = sum(1 for r in val_rows if _row_hash(r) in train_hashes)
    if overlap > 0:
        raise ValidationError(f"Duplicate-row leakage detected across split (PR-003): {overlap} overlapping rows")


class ClassicAutoMLPipeline:
    """Resource-aware, deterministic tabular AutoML pipeline for classification & regression."""

    def __init__(self, *, task: str, metric_id: str | None = None, cv_folds: int = 3, seed: int = 42) -> None:
        if task not in ("classification", "regression"):
            raise ValidationError(f"Unsupported task: {task!r}")
        if cv_folds < 2 or cv_folds > 10:
            raise ValidationError("cv_folds must be in [2, 10]")
        self.task = task
        self.metric_id = metric_id or ("accuracy" if task == "classification" else "r2")
        self.cv_folds = cv_folds
        self.seed = seed
        self._eval_cache: dict[tuple[str, str, str, int], float] = {}
        self._feature_columns: tuple[str, ...] | None = None
        self._fitted_estimator: Any = None
        self._best_model_name: str = ""

    def fit_and_select(
        self,
        X_rows: Sequence[Sequence[float]],
        y: Sequence[Any],
        feature_columns: Sequence[str],
        *,
        registry: ArtifactRegistry | None = None,
        store: ExperimentStore | None = None,
        ledger: WalEventLedger | None = None,
        dataset_id: str = "inline_tabular",
    ) -> ClassicResult:
        # Lazy ML imports (PR-010)
        import numpy as np
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import GroupKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        cols = tuple(feature_columns)
        if not X_rows or len(X_rows) != len(y):
            raise ValidationError("X_rows and y must be non-empty and equal length")
        if any(len(r) != len(cols) for r in X_rows):
            raise ValidationError("Every row must match feature_columns length")

        X = np.asarray(X_rows, dtype=np.float64)
        y_arr = np.asarray(y)
        if not np.all(np.isfinite(X)):
            raise ValidationError("Non-finite feature values rejected")

        # Duplicate-group-aware CV prevents identical rows crossing train/val folds (PR-003)!
        group_ids: dict[str, int] = {}
        groups = []
        for row in X_rows:
            rh = _row_hash(row)
            if rh not in group_ids:
                group_ids[rh] = len(group_ids)
            groups.append(group_ids[rh])
        groups_arr = np.asarray(groups, dtype=np.int64)
        n_groups = len(group_ids)
        if n_groups < self.cv_folds:
            raise ValidationError(f"Insufficient distinct feature groups ({n_groups}) for {self.cv_folds} folds")

        ds_sha = sha256_bytes(strict_json_dumps({"X": X_rows, "y": y_arr.tolist(), "cols": list(cols)}).encode("utf-8"))
        splitter = GroupKFold(n_splits=self.cv_folds)
        splits = list(splitter.split(X, y_arr, groups_arr))
        for tr_idx, va_idx in splits:
            assert_zero_duplicate_leakage([X_rows[i] for i in tr_idx], [X_rows[i] for i in va_idx])

        if self.task == "classification":
            scoring = "accuracy" if self.metric_id == "accuracy" else "f1_macro"
            candidates: list[tuple[str, Any]] = [
                ("logreg_l2", make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=self.seed))),
                ("rf_small", RandomForestClassifier(n_estimators=40, max_depth=6, random_state=self.seed, n_jobs=1)),
            ]
        else:
            scoring = "r2" if self.metric_id == "r2" else "neg_mean_squared_error"
            candidates = [
                ("ridge_std", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                ("rf_reg_small", RandomForestRegressor(n_estimators=40, max_depth=6, random_state=self.seed, n_jobs=1)),
            ]

        evaluated: list[dict[str, Any]] = []
        cache_hits = 0
        best_score = float("-inf")
        best_name = ""
        best_est: Any = None
        for cname, est in candidates:
            key = (ds_sha, self.metric_id, cname, self.seed)
            if key in self._eval_cache:
                score = self._eval_cache[key]
                cache_hits += 1
            else:
                scores = cross_val_score(est, X, y_arr, cv=splits, scoring=scoring, n_jobs=1)
                score = float(np.mean(scores))
                self._eval_cache[key] = score
            evaluated.append({"candidate": cname, "metric_id": self.metric_id, "cv_score": round(score, 6)})
            if score > best_score:
                best_score = score
                best_name = cname
                best_est = est

        best_est.fit(X, y_arr)
        self._feature_columns = cols
        self._fitted_estimator = best_est
        self._best_model_name = best_name

        # Safe JSON metadata artifact (zero pickle serialization — PR-026)
        meta_bytes = strict_json_dumps(
            {
                "dataset_id": dataset_id,
                "dataset_sha256": ds_sha,
                "task": self.task,
                "metric_id": self.metric_id,
                "best_model": best_name,
                "cv_score": best_score,
                "seed": self.seed,
                "cv_folds": self.cv_folds,
                "feature_columns": list(cols),
                "candidates": evaluated,
            },
            sort_keys=True,
        ).encode("utf-8")
        art_sha = registry.put_bytes(meta_bytes) if registry is not None else sha256_bytes(meta_bytes)
        run_id = f"classic:{dataset_id}:{self.metric_id}:{ds_sha[:12]}:{self.seed}"
        if store is not None:
            store.register_dataset(
                DatasetSpec(dataset_id=dataset_id, version="v1", shape=tuple(int(d) for d in X.shape), dtype="float64", columns=cols, content_sha256=ds_sha)
            )
            store.record_experiment(
                run_id, dataset_id, f"classic:{self.task}", self.metric_id, best_score, self.seed,
                {"best_model": best_name, "candidates": evaluated, "cache_hits": cache_hits},
                artifact_sha256=art_sha,
            )
        if ledger is not None:
            ledger.append(
                event_id=run_id,
                event_type="CLASSIC_AUTOML_RUN",
                payload={"dataset_sha256": ds_sha, "metric_id": self.metric_id, "best_model": best_name, "cv_score": round(best_score, 6), "artifact_sha256": art_sha},
            )
        return ClassicResult(
            task=self.task,
            metric_id=self.metric_id,
            best_model=best_name,
            cv_score=best_score,
            candidates_evaluated=evaluated,
            cache_hits=cache_hits,
            feature_columns=cols,
            artifact_sha256=art_sha,
            run_id=run_id,
        )

    def predict(self, X_rows: Sequence[Sequence[float]], feature_columns: Sequence[str]) -> list[Any]:
        if self._fitted_estimator is None or self._feature_columns is None:
            raise ValidationError("Pipeline not fitted")
        validate_schema_columns(self._feature_columns, feature_columns)
        import numpy as np
        X = np.asarray(X_rows, dtype=np.float64)
        if not np.all(np.isfinite(X)):
            raise ValidationError("Non-finite prediction input rejected")
        return self._fitted_estimator.predict(X).tolist()


def evaluate_cache_summary(pipeline: ClassicAutoMLPipeline) -> list[dict[str, Any]]:
    return [
        {"dataset_sha256": k[0], "metric_id": k[1], "candidate": k[2], "seed": k[3], "score": v}
        for k, v in sorted(pipeline._eval_cache.items())
    ]


def build_synthetic_classification_fixture(n_samples: int = 90, seed: int = 42) -> tuple[list[list[float]], list[int], list[str]]:
    import random
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []
    for i in range(n_samples):
        cls = i % 2
        center = -1.5 if cls == 0 else 1.5
        X.append([round(center + rng.gauss(0.0, 0.8), 6), round(center * 0.5 + rng.gauss(0.0, 0.7), 6), round(rng.gauss(0.0, 1.0), 6)])
        y.append(cls)
    return X, y, ["f0", "f1", "f2"]
