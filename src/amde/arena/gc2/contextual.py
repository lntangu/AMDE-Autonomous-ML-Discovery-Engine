"""Contextual dataset intelligence and deterministic stratified scheduling for AMDE GC2 One-Day."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


class LeakageViolationError(RuntimeError):
    """Raised fail-closed when test/confirmatory inputs or outcomes leak into context extraction."""


_FORBIDDEN_KWARG_TOKENS: tuple[str, ...] = (
    "test",
    "outcome",
    "confirm",
    "score",
    "record",
    "holdout",
    "truth",
    "pred",
    "leak",
    "stage_b",
    "stage_c",
    "stage_d",
    "replay",
    "val_",
    "y_val",
    "x_val",
)

_FORBIDDEN_STAGE_TOKENS: tuple[str, ...] = (
    "stage_b",
    "confirmatory",
    "confirm",
    "stage_c",
    "robustness",
    "stage_d",
    "replay",
    "test",
    "holdout",
    "phase_2",
    "phase2",
)

_FORBIDDEN_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "x_test",
        "y_test",
        "x_val",
        "y_val",
        "test_outcomes",
        "confirmation_scores",
        "confirmatory_scores",
        "stage_b_confirmatory",
        "skill_score",
        "outcome_kind",
        "y_pred",
        "y_true",
    }
)

_TIER_ORDER: dict[str, int] = {"small": 0, "medium": 1, "large": 2}


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    if isinstance(val, (int, np.integer)):
        return False
    # Handle pandas NA / NaT cleanly without importing pandas eagerly
    if type(val).__name__ in ("NAType", "NaTType"):
        return True
    try:
        if val != val:  # NaN check
            return True
    except Exception:
        pass
    return False


def _is_numeric_scalar(val: Any) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, (bool, np.bool_))


def _check_for_leaked_records(obj: Any, *, label: str) -> None:
    if isinstance(obj, Mapping):
        lowered = {str(k).strip().lower(): v for k, v in obj.items()}
        bad_keys = sorted(k for k in lowered if k in _FORBIDDEN_RECORD_KEYS)
        if bad_keys:
            raise LeakageViolationError(f"Leakage violation in {label}: forbidden keys {bad_keys}")
        stage_val = str(lowered.get("stage", "")).strip().lower()
        if any(tok in stage_val for tok in _FORBIDDEN_STAGE_TOKENS):
            raise LeakageViolationError(f"Leakage violation in {label}: forbidden stage {stage_val!r}")
        raise LeakageViolationError(f"Leakage violation: mapping record passed as {label}")

    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], Mapping):
        for item in obj[:16]:
            if isinstance(item, Mapping):
                lowered = {str(k).strip().lower(): v for k, v in item.items()}
                bad_keys = sorted(k for k in lowered if k in _FORBIDDEN_RECORD_KEYS)
                if bad_keys:
                    raise LeakageViolationError(f"Leakage violation in {label} records: forbidden keys {bad_keys}")
                stage_val = str(lowered.get("stage", "")).strip().lower()
                if any(tok in stage_val for tok in _FORBIDDEN_STAGE_TOKENS):
                    raise LeakageViolationError(f"Leakage violation in {label} records: forbidden stage {stage_val!r}")
        raise LeakageViolationError(f"Leakage violation: sequence of mapping records passed as {label}")


def _extract_columns(X_train: Any) -> tuple[int, list[tuple[bool, list[Any]]]]:
    """Normalize X_train (DataFrame, ndarray, or sequence) into (n_rows, [(is_numeric, values), ...])."""
    if X_train is None:
        raise ValueError("X_train must not be None")

    # Pandas DataFrame duck-typing (zero top-level pandas import)
    if hasattr(X_train, "dtypes") and hasattr(X_train, "iloc") and hasattr(X_train, "columns"):
        import pandas as pd  # lazy import only when a pandas object is supplied

        n_rows = int(len(X_train))
        cols: list[tuple[bool, list[Any]]] = []
        for col_name in X_train.columns:
            ser = X_train[col_name]
            is_num = bool(pd.api.types.is_numeric_dtype(ser.dtype) and not pd.api.types.is_bool_dtype(ser.dtype))
            raw_vals = ser.astype("object").where(ser.notna(), None).tolist()
            cols.append((is_num, raw_vals))
        return n_rows, cols

    if isinstance(X_train, np.ndarray):
        arr = X_train
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        elif arr.ndim != 2:
            raise ValueError(f"X_train ndarray must be 1D or 2D, got ndim={arr.ndim}")
        n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
        kind = arr.dtype.kind
        cols = []
        for j in range(n_cols):
            col_list = arr[:, j].tolist()
            if kind in ("i", "u", "f"):
                cols.append((True, col_list))
            elif kind in ("b", "S", "U"):
                cols.append((False, col_list))
            else:
                non_missing = [v for v in col_list if not _is_missing_scalar(v)]
                is_num = bool(non_missing) and all(_is_numeric_scalar(v) for v in non_missing)
                cols.append((is_num, col_list))
        return n_rows, cols

    if isinstance(X_train, Sequence) and not isinstance(X_train, (str, bytes, bytearray)):
        rows = list(X_train)
        n_rows = len(rows)
        if n_rows == 0:
            return 0, []
        first = rows[0]
        if isinstance(first, Sequence) and not isinstance(first, (str, bytes, bytearray)):
            n_cols = len(first)
            cols = []
            for j in range(n_cols):
                col_list = [row[j] if j < len(row) else None for row in rows]
                non_missing = [v for v in col_list if not _is_missing_scalar(v)]
                is_num = bool(non_missing) and all(_is_numeric_scalar(v) for v in non_missing)
                cols.append((is_num, col_list))
            return n_rows, cols
        non_missing = [v for v in rows if not _is_missing_scalar(v)]
        is_num = bool(non_missing) and all(_is_numeric_scalar(v) for v in non_missing)
        return n_rows, [(is_num, rows)]

    raise TypeError(f"Unsupported X_train type: {type(X_train).__name__}")


def _extract_target(y_train: Any) -> list[Any]:
    if y_train is None:
        raise ValueError("y_train must not be None")
    if hasattr(y_train, "iloc") and hasattr(y_train, "notna"):
        if hasattr(y_train, "columns") and len(getattr(y_train, "columns", [])) == 1:
            ser = y_train.iloc[:, 0]
        else:
            ser = y_train
        return ser.astype("object").where(ser.notna(), None).tolist()
    if isinstance(y_train, np.ndarray):
        arr = np.asarray(y_train)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.reshape(-1)
        elif arr.ndim != 1:
            raise ValueError(f"y_train ndarray must be 1D (or shape (n, 1)), got shape={arr.shape}")
        return arr.tolist()
    if isinstance(y_train, Sequence) and not isinstance(y_train, (str, bytes, bytearray)):
        return list(y_train)
    raise TypeError(f"Unsupported y_train type: {type(y_train).__name__}")


def _safe_abs_pearson(x_vals: np.ndarray, y_vals: np.ndarray) -> float:
    mask = np.isfinite(x_vals) & np.isfinite(y_vals)
    if int(np.sum(mask)) < 3:
        return 0.0
    xv = x_vals[mask]
    yv = y_vals[mask]
    dx = xv - float(np.mean(xv))
    dy = yv - float(np.mean(yv))
    sx = float(np.sum(dx * dx))
    sy = float(np.sum(dy * dy))
    if sx <= 1e-18 or sy <= 1e-18:
        return 0.0
    corr = abs(float(np.sum(dx * dy)) / math.sqrt(sx * sy))
    if not math.isfinite(corr):
        return 0.0
    return float(min(1.0, max(0.0, corr)))


def extract_training_context(
    X_train: Any,
    y_train: Any,
    *,
    dataset_id: str,
    task_type: str,
    category: str,
    budget_tier: str,
    stage: str | None = None,
    **forbidden_check: Any,
) -> dict[str, Any]:
    """Extract structural & statistical dataset context strictly from (X_train, y_train).

    Fail-closed guard: raises LeakageViolationError if X_test, y_test, confirmation-stage
    metadata/records, or outcome/score kwargs are supplied.
    """
    if forbidden_check:
        keys = sorted(str(k) for k in forbidden_check)
        raise LeakageViolationError(
            f"Forbidden argument(s) supplied to extract_training_context (fail-closed leakage guard): {keys}"
        )

    if stage is not None:
        st_norm = str(stage).strip().lower()
        if any(tok in st_norm for tok in _FORBIDDEN_STAGE_TOKENS):
            raise LeakageViolationError(
                f"Cannot extract Phase-1 training context for restricted stage {stage!r}"
            )

    _check_for_leaked_records(X_train, label="X_train")
    _check_for_leaked_records(y_train, label="y_train")

    n_rows, cols = _extract_columns(X_train)
    y_list = _extract_target(y_train)
    if n_rows <= 0:
        raise ValueError("X_train must contain at least 1 row")
    if len(y_list) != n_rows:
        raise ValueError(f"Row count mismatch between X_train ({n_rows}) and y_train ({len(y_list)})")

    n_features = len(cols)
    log10_cells = round(math.log10(max(1, n_rows * max(1, n_features))), 6)

    n_num = sum(1 for is_num, _ in cols if is_num)
    numeric_ratio = round(float(n_num / n_features), 6) if n_features > 0 else 0.0
    categorical_ratio = round(float(1.0 - numeric_ratio), 6) if n_features > 0 else 0.0

    total_cells = max(1, n_rows * max(1, n_features))
    missing_cells = 0
    for _, vals in cols:
        missing_cells += sum(1 for v in vals if _is_missing_scalar(v))
    missing_rate = round(float(missing_cells / total_cells), 6) if n_features > 0 else 0.0

    # Row duplicate rate computed strictly on X_train
    if n_features == 0:
        train_duplicate_rate = 0.0
    else:
        row_hashes: set[str] = set()
        for i in range(n_rows):
            tokens = []
            for _, vals in cols:
                v = vals[i]
                tokens.append("__GC2_NA__" if _is_missing_scalar(v) else repr(v))
            row_hashes.add(_sha256_hex("\x1f".join(tokens)))
        train_duplicate_rate = round(float((n_rows - len(row_hashes)) / n_rows), 6)

    task_norm = str(task_type).strip().lower()
    is_classification = task_norm in {"binary", "multiclass", "classification"}

    n_classes: int | None = None
    class_imbalance_ratio: float | None = None
    target_dispersion: float = 0.0

    if is_classification:
        non_missing_y = [str(v) for v in y_list if not _is_missing_scalar(v)]
        counts = Counter(non_missing_y)
        n_classes = int(len(counts))
        if n_classes >= 2:
            c_vals = list(counts.values())
            class_imbalance_ratio = round(float(max(c_vals) / min(c_vals)), 6)
            total_y = float(sum(c_vals))
            entropy = -sum((c / total_y) * math.log(c / total_y) for c in c_vals if c > 0)
            max_ent = math.log(float(n_classes))
            target_dispersion = round(float(entropy / max_ent) if max_ent > 1e-12 else 0.0, 6)
        elif n_classes == 1:
            class_imbalance_ratio = 1.0
            target_dispersion = 0.0

        # Encode classes as floats for feature-target correlation
        class_map = {cls: float(idx) for idx, cls in enumerate(sorted(counts.keys()))}
        y_num = np.array(
            [np.nan if _is_missing_scalar(v) else class_map[str(v)] for v in y_list],
            dtype=np.float64,
        )
    else:
        y_floats: list[float] = []
        for v in y_list:
            if _is_missing_scalar(v):
                y_floats.append(np.nan)
            else:
                try:
                    fv = float(v)
                    y_floats.append(fv if math.isfinite(fv) else np.nan)
                except (TypeError, ValueError):
                    y_floats.append(np.nan)
        y_num = np.asarray(y_floats, dtype=np.float64)
        y_fin = y_num[np.isfinite(y_num)]
        if len(y_fin) >= 2:
            std_y = float(np.std(y_fin))
            mean_abs = abs(float(np.mean(y_fin)))
            target_dispersion = round(float(std_y / (mean_abs + 1.0)), 6)
        else:
            target_dispersion = 0.0

    max_corr = 0.0
    for is_num, vals in cols:
        if not is_num:
            continue
        arr_vals = np.array(
            [np.nan if _is_missing_scalar(v) else float(v) for v in vals],
            dtype=np.float64,
        )
        corr = _safe_abs_pearson(arr_vals, y_num)
        if corr > max_corr:
            max_corr = corr
    max_corr = round(float(max_corr), 6)

    # Structural difficulty score in [0, 1] strictly from training-only features
    size_term = min(1.0, log10_cells / 6.0)
    missing_term = min(1.0, missing_rate * 2.0)
    if is_classification:
        imb = max(0.0, float(class_imbalance_ratio or 1.0) - 1.0)
        class_term = min(1.0, 0.6 * (math.log1p(imb) / 4.0) + 0.4 * min(1.0, max(0, (n_classes or 2) - 2) / 10.0))
    else:
        class_term = min(1.0, target_dispersion / (1.0 + target_dispersion))
    signal_gap_term = 1.0 - max_corr
    difficulty = (
        0.20 * size_term
        + 0.20 * missing_term
        + 0.15 * categorical_ratio
        + 0.25 * class_term
        + 0.20 * signal_gap_term
    )
    context_difficulty_score = round(float(min(1.0, max(0.0, difficulty))), 6)

    tier_norm = str(budget_tier).strip().lower()
    cat_norm = str(category).strip()
    return {
        "dataset_id": str(dataset_id),
        "task_type": task_norm,
        "category": cat_norm,
        "budget_tier": tier_norm,
        "stage": str(stage) if stage is not None else "stage_a_screening",
        "context_bucket": f"{cat_norm}:{tier_norm}",
        "n_train_rows": int(n_rows),
        "n_features": int(n_features),
        "log10_cells": float(log10_cells),
        "numeric_ratio": float(numeric_ratio),
        "categorical_ratio": float(categorical_ratio),
        "missing_rate": float(missing_rate),
        "n_classes": n_classes,
        "class_imbalance_ratio": class_imbalance_ratio,
        "target_dispersion": float(target_dispersion),
        "train_duplicate_rate": float(train_duplicate_rate),
        "max_train_feature_target_corr": float(max_corr),
        "context_difficulty_score": float(context_difficulty_score),
    }


@dataclass
class RuntimeStats:
    """Bounded wall-clock telemetry tracker for (entrant_id, context_bucket)."""

    entrant_id: str
    context_bucket: str
    n_runs: int = 0
    n_success: int = 0
    n_failures: int = 0
    total_wall_s: float = 0.0
    min_wall_s: float = float("inf")
    max_wall_s: float = 0.0
    _m2: float = 0.0
    _mean: float = 0.0
    _recent_samples: deque[float] = field(default_factory=lambda: deque(maxlen=256))

    def observe(self, wall_time_s: float, *, success: bool = True) -> None:
        wt = max(0.0, float(wall_time_s))
        if not math.isfinite(wt):
            raise ValueError(f"wall_time_s must be finite, got {wall_time_s!r}")
        self.n_runs += 1
        if success:
            self.n_success += 1
        else:
            self.n_failures += 1
        self.total_wall_s += wt
        if wt < self.min_wall_s:
            self.min_wall_s = wt
        if wt > self.max_wall_s:
            self.max_wall_s = wt
        delta = wt - self._mean
        self._mean += delta / self.n_runs
        self._m2 += delta * (wt - self._mean)
        self._recent_samples.append(wt)

    @property
    def mean_wall_s(self) -> float:
        return float(self._mean) if self.n_runs > 0 else 0.0

    @property
    def std_wall_s(self) -> float:
        if self.n_runs < 2:
            return 0.0
        return math.sqrt(max(0.0, self._m2 / (self.n_runs - 1)))

    @property
    def success_rate(self) -> float:
        return float(self.n_success / self.n_runs) if self.n_runs > 0 else 1.0

    def quantile_wall_s(self, q: float) -> float:
        if not self._recent_samples:
            return 0.0
        return float(np.quantile(np.asarray(list(self._recent_samples), dtype=np.float64), q))

    def to_dict(self) -> dict[str, Any]:
        return {
            "entrant_id": self.entrant_id,
            "context_bucket": self.context_bucket,
            "n_runs": self.n_runs,
            "n_success": self.n_success,
            "n_failures": self.n_failures,
            "mean_wall_s": round(self.mean_wall_s, 4),
            "std_wall_s": round(self.std_wall_s, 4),
            "min_wall_s": round(self.min_wall_s, 4) if self.n_runs > 0 else 0.0,
            "max_wall_s": round(self.max_wall_s, 4),
            "p90_wall_s": round(self.quantile_wall_s(0.90), 4),
            "success_rate": round(self.success_rate, 4),
        }


class ContextualDatasetScheduler:
    """Non-outcome-adaptive stratified dataset scheduler and wall-clock ETA tracker."""

    def __init__(self, *, campaign_id: str = "gc2-one-day") -> None:
        self.campaign_id = str(campaign_id)
        self._runtime_stats: dict[tuple[str, str], RuntimeStats] = {}

    @staticmethod
    def context_bucket_for(dataset: Mapping[str, Any]) -> str:
        category = str(dataset.get("category", "iid_classification")).strip()
        tier = str(dataset.get("budget_tier") or dataset.get("tier") or "medium").strip().lower()
        return f"{category}:{tier}"

    def plan_stratified_order(
        self,
        datasets: Sequence[Mapping[str, Any]],
        *,
        campaign_id: str | None = None,
        stage: str = "stage_a_screening",
    ) -> list[dict[str, Any]]:
        """Order datasets via deterministic stratified-balanced round-robin across (category, budget_tier).

        Balances BOTH task category AND size tier (small, medium, large) proportionally in
        every prefix using SHA-256 tie-breaking, never inspecting entrant outcomes.
        """
        if not datasets:
            return []

        cid = str(campaign_id) if campaign_id is not None else self.campaign_id
        st = str(stage)

        # Group items by (category, tier) and sort deterministically within each cell
        cells: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        cat_totals: Counter[str] = Counter()
        tier_totals: Counter[str] = Counter()

        for raw_ds in datasets:
            ds = dict(raw_ds)
            ds_id = str(ds["dataset_id"])
            cat = str(ds.get("category", "iid_classification")).strip()
            tier = str(ds.get("budget_tier") or ds.get("tier") or "medium").strip().lower()
            if tier not in _TIER_ORDER:
                tier = "medium"
            tie_hash = _sha256_hex(f"{cid}:{st}:{cat}:{tier}:{ds_id}")
            cells.setdefault((cat, tier), []).append((tie_hash, ds))
            cat_totals[cat] += 1
            tier_totals[tier] += 1

        for key in cells:
            cells[key].sort(key=lambda pair: (pair[0], str(pair[1]["dataset_id"])))

        total_n = len(datasets)
        cat_picked: Counter[str] = Counter()
        tier_picked: Counter[str] = Counter()
        ordered: list[dict[str, Any]] = []

        # Deficit-minimizing 2D stratified round-robin across (category, budget_tier)
        for step in range(total_n):
            t_next = float(step + 1)
            best_key: tuple[str, str] | None = None
            best_priority: tuple[float, float, float, str] | None = None

            for (cat, tier), queue in cells.items():
                if not queue:
                    continue
                cat_deficit = (t_next * float(cat_totals[cat]) / float(total_n)) - float(cat_picked[cat])
                tier_deficit = (t_next * float(tier_totals[tier]) / float(total_n)) - float(tier_picked[tier])
                combined = round(cat_deficit + tier_deficit, 12)
                head_hash = queue[0][0]
                # Higher deficit first; break ties deterministically via reverse SHA-256 hash order
                # Convert hex to negative int for min/max consistency using max key
                candidate_priority = (combined, round(cat_deficit, 12), round(tier_deficit, 12), head_hash)
                if best_priority is None or candidate_priority > best_priority:
                    best_priority = candidate_priority
                    best_key = (cat, tier)

            assert best_key is not None
            _, chosen_ds = cells[best_key].pop(0)
            cat_picked[best_key[0]] += 1
            tier_picked[best_key[1]] += 1
            ordered.append(chosen_ds)

        return ordered

    def record_runtime(
        self,
        *,
        entrant_id: str,
        context_bucket: str,
        wall_time_s: float,
        success: bool = True,
    ) -> RuntimeStats:
        key = (str(entrant_id), str(context_bucket))
        stats = self._runtime_stats.get(key)
        if stats is None:
            stats = RuntimeStats(entrant_id=key[0], context_bucket=key[1])
            self._runtime_stats[key] = stats
        stats.observe(wall_time_s, success=success)
        return stats

    def get_runtime_stats(self, entrant_id: str, context_bucket: str) -> RuntimeStats | None:
        return self._runtime_stats.get((str(entrant_id), str(context_bucket)))

    def estimate_eta_s(
        self,
        *,
        entrant_id: str,
        context_bucket: str,
        default_budget_s: float = 60.0,
    ) -> float:
        eid = str(entrant_id)
        bucket = str(context_bucket)
        exact = self._runtime_stats.get((eid, bucket))
        if exact is not None and exact.n_runs > 0:
            return exact.mean_wall_s

        entrant_runs = [st for (e, _), st in self._runtime_stats.items() if e == eid and st.n_runs > 0]
        if entrant_runs:
            total_w = sum(st.total_wall_s for st in entrant_runs)
            total_n = sum(st.n_runs for st in entrant_runs)
            if total_n > 0:
                return float(total_w / total_n)

        return float(default_budget_s)

    def prioritize_for_calibration(
        self,
        entrants: Sequence[str],
        *,
        context_bucket: str,
        default_budget_s: float = 60.0,
    ) -> list[str]:
        """Prioritize entrant ordering for low/medium ETA calibration (never alters high-fidelity fairness)."""
        return sorted(
            [str(e) for e in entrants],
            key=lambda eid: (
                round(self.estimate_eta_s(entrant_id=eid, context_bucket=context_bucket, default_budget_s=default_budget_s), 6),
                _sha256_hex(f"{self.campaign_id}:{context_bucket}:{eid}"),
            ),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "tracked_buckets": len(self._runtime_stats),
            "stats": [st.to_dict() for st in self._runtime_stats.values()],
        }


__all__ = [
    "ContextualDatasetScheduler",
    "LeakageViolationError",
    "RuntimeStats",
    "extract_training_context",
]
