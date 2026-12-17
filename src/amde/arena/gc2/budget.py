"""Campaign budget arithmetic validator and hard 1,367-execution attempt enforcer."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .protocol import ALLOWED_CONTINGENCY_FAILURE_CLASSES, CampaignStage, FailureClass, MAX_CAMPAIGN_EXECUTIONS


class BudgetValidationError(ValueError):
    """Raised when a GC2 campaign specification violates budget, parity, or disjointness rules."""


class BudgetExceededError(RuntimeError):
    """Raised when attempting to schedule or execute beyond the hard campaign budget cap."""


def compute_fair_budget_allocation(n_entrants: int, cap: int = MAX_CAMPAIGN_EXECUTIONS) -> dict[str, int]:
    """Recalculate equal per-entrant stage counts if entrant count differs from 10.

    Preserves Stage C (8 conditions) and Stage D (3 replay cases) per entrant, reserves
    at least 1% contingency (min 10), and splits remaining equal pairs across Stage A/B.
    """
    k = int(n_entrants)
    if k < 2:
        raise BudgetValidationError(f"At least 2 entrants required, got {k}")
    if cap < 50:
        raise BudgetValidationError(f"Campaign cap too small: {cap}")

    per_entrant_cd = 8 + 3
    min_reserve = max(10, min(17, cap - k * per_entrant_cd))
    if k * per_entrant_cd + min_reserve > cap:
        raise BudgetValidationError(f"Cap {cap} cannot accommodate {k} entrants for Stage C+D")

    avail = cap - min_reserve - k * per_entrant_cd
    # Each dataset with 2 seeds across k entrants costs 2 * k executions.
    step = 2 * k
    total_datasets = avail // step
    if total_datasets < 4:
        raise BudgetValidationError(f"Insufficient budget for Stage A and Stage B datasets (k={k}, cap={cap})")

    n_stage_b = min(30, total_datasets // 2)
    n_stage_a = min(32, total_datasets - n_stage_b)

    stage_a_exec = k * n_stage_a * 2
    stage_b_exec = k * n_stage_b * 2
    stage_c_exec = k * 8
    stage_d_exec = k * 3
    scheduled = stage_a_exec + stage_b_exec + stage_c_exec + stage_d_exec
    contingency = cap - scheduled
    return {
        "n_entrants": k,
        "stage_a_datasets": n_stage_a,
        "stage_a_seeds": 2,
        "stage_a_executions": stage_a_exec,
        "stage_b_datasets": n_stage_b,
        "stage_b_seeds": 2,
        "stage_b_executions": stage_b_exec,
        "stage_c_conditions": 8,
        "stage_c_executions": stage_c_exec,
        "stage_d_cases": 3,
        "stage_d_executions": stage_d_exec,
        "scheduled_executions": scheduled,
        "contingency_reserve": contingency,
        "max_total_executions": cap,
    }


def validate_campaign_budget_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate campaign YAML/JSON arithmetic, stratification, and Stage A/B disjointness."""
    cap_cfg = spec.get("budget_cap") or {}
    max_cap = int(cap_cfg.get("max_total_executions", 0))
    declared_sched = int(cap_cfg.get("scheduled_executions", 0))
    declared_cont = int(cap_cfg.get("contingency_reserve", 0))
    n_entrants_decl = int(cap_cfg.get("n_entrants", 0))

    entrants = list(spec.get("entrants_main_track") or [])
    if len(set(entrants)) != len(entrants):
        raise BudgetValidationError("Duplicate entrant IDs in entrants_main_track.")
    if n_entrants_decl != len(entrants) or n_entrants_decl < 2:
        raise BudgetValidationError(
            f"n_entrants ({n_entrants_decl}) must match unique entrants_main_track count ({len(entrants)}) >= 2."
        )
    if max_cap <= 0 or max_cap > MAX_CAMPAIGN_EXECUTIONS:
        raise BudgetValidationError(f"max_total_executions ({max_cap}) exceeds hard cap {MAX_CAMPAIGN_EXECUTIONS}.")

    stages = spec.get("stages") or {}
    sa = stages.get("stage_a_screening") or {}
    sb = stages.get("stage_b_confirmatory") or {}
    sc = stages.get("stage_c_robustness") or {}
    sd = stages.get("stage_d_independent_replay") or {}

    sa_datasets = list(sa.get("datasets") or [])
    sb_datasets = list(sb.get("datasets") or [])
    sa_ids = [str(d["dataset_id"]) for d in sa_datasets]
    sb_ids = [str(d["dataset_id"]) for d in sb_datasets]

    if len(set(sa_ids)) != len(sa_ids):
        raise BudgetValidationError("Duplicate dataset_id detected inside Stage A.")
    if len(set(sb_ids)) != len(sb_ids):
        raise BudgetValidationError("Duplicate dataset_id detected inside Stage B.")
    overlap = sorted(set(sa_ids) & set(sb_ids))
    if overlap:
        raise BudgetValidationError(f"Stage A and Stage B must be strictly disjoint; overlap={overlap}")

    sa_ext = {str(d.get("external_id", "")) for d in sa_datasets if d.get("external_id")}
    sb_ext = {str(d.get("external_id", "")) for d in sb_datasets if d.get("external_id")}
    ext_overlap = sorted(sa_ext & sb_ext)
    if ext_overlap:
        raise BudgetValidationError(f"Stage A and Stage B share external_id: {ext_overlap}")

    sa_data_ids = [str(d["openml_data_id"]) for d in sa_datasets if d.get("openml_data_id") is not None]
    sb_data_ids = [str(d["openml_data_id"]) for d in sb_datasets if d.get("openml_data_id") is not None]
    if len(set(sa_data_ids)) != len(sa_data_ids):
        raise BudgetValidationError("Duplicate openml_data_id detected inside Stage A.")
    if len(set(sb_data_ids)) != len(sb_data_ids):
        raise BudgetValidationError("Duplicate openml_data_id detected inside Stage B.")
    data_overlap = sorted(set(sa_data_ids) & set(sb_data_ids))
    if data_overlap:
        raise BudgetValidationError(f"Stage A and Stage B share openml_data_id: {data_overlap}")

    sa_families = [str(d["dataset_family_key"]) for d in sa_datasets if d.get("dataset_family_key")]
    sb_families = [str(d["dataset_family_key"]) for d in sb_datasets if d.get("dataset_family_key")]
    if len(set(sa_families)) != len(sa_families):
        raise BudgetValidationError("Duplicate dataset_family_key detected inside Stage A.")
    if len(set(sb_families)) != len(sb_families):
        raise BudgetValidationError("Duplicate dataset_family_key detected inside Stage B.")
    family_overlap = sorted(set(sa_families) & set(sb_families))
    if family_overlap:
        raise BudgetValidationError(f"Stage A and Stage B share dataset_family_key: {family_overlap}")

    if len(sa_datasets) != int(sa.get("n_datasets", -1)):
        raise BudgetValidationError(f"Stage A dataset count {len(sa_datasets)} != n_datasets {sa.get('n_datasets')}")
    if len(sb_datasets) != int(sb.get("n_datasets", -1)):
        raise BudgetValidationError(f"Stage B dataset count {len(sb_datasets)} != n_datasets {sb.get('n_datasets')}")

    sa_seeds = list(sa.get("seeds") or [])
    sb_seeds = list(sb.get("seeds") or [])
    if len(sa_seeds) < 2 or len(sb_seeds) < 2:
        raise BudgetValidationError("Stage A and Stage B each require at least 2 seeds.")
    if len(set(sa_seeds)) != len(sa_seeds) or len(set(sb_seeds)) != len(sb_seeds):
        raise BudgetValidationError("Duplicate seeds forbidden.")
    if set(sa_seeds) & set(sb_seeds):
        raise BudgetValidationError(f"Stage A and Stage B seeds must be disjoint; overlap={sorted(set(sa_seeds) & set(sb_seeds))}")

    # Verify stratification counts match dataset records
    for stage_label, st_obj, ds_list in (("Stage A", sa, sa_datasets), ("Stage B", sb, sb_datasets)):
        strat = st_obj.get("stratification") or {}
        if strat:
            expected_sum = sum(int(v) for v in strat.values())
            if expected_sum != len(ds_list):
                raise BudgetValidationError(f"{stage_label} stratification sum ({expected_sum}) != {len(ds_list)}")
            for cat_name, cat_count in strat.items():
                actual = sum(1 for d in ds_list if d.get("category") == cat_name)
                if actual != int(cat_count):
                    raise BudgetValidationError(f"{stage_label} category {cat_name!r}: expected {cat_count}, got {actual}")

    sc_conds = list(sc.get("conditions") or [])
    if len(sc_conds) != int(sc.get("n_conditions", -1)) or len(sc_conds) != 8:
        raise BudgetValidationError(f"Stage C requires exactly 8 conditions, got {len(sc_conds)}")

    sd_cases = list(sd.get("cases") or [])
    if len(sd_cases) != int(sd.get("n_cases_per_entrant", -1)) or len(sd_cases) < 1:
        raise BudgetValidationError("Stage D cases count mismatch.")

    exec_a = n_entrants_decl * len(sa_datasets) * len(sa_seeds)
    exec_b = n_entrants_decl * len(sb_datasets) * len(sb_seeds)
    exec_c = n_entrants_decl * len(sc_conds)
    exec_d = n_entrants_decl * len(sd_cases)
    if exec_a != int(sa.get("expected_executions", -1)):
        raise BudgetValidationError(f"Stage A arithmetic mismatch: {exec_a} != {sa.get('expected_executions')}")
    if exec_b != int(sb.get("expected_executions", -1)):
        raise BudgetValidationError(f"Stage B arithmetic mismatch: {exec_b} != {sb.get('expected_executions')}")
    if exec_c != int(sc.get("expected_executions", -1)):
        raise BudgetValidationError(f"Stage C arithmetic mismatch: {exec_c} != {sc.get('expected_executions')}")
    if exec_d != int(sd.get("expected_executions", -1)):
        raise BudgetValidationError(f"Stage D arithmetic mismatch: {exec_d} != {sd.get('expected_executions')}")

    computed_sched = exec_a + exec_b + exec_c + exec_d
    if computed_sched != declared_sched:
        raise BudgetValidationError(f"Scheduled total {computed_sched} != declared {declared_sched}")
    if computed_sched + declared_cont != max_cap:
        raise BudgetValidationError(f"Scheduled ({computed_sched}) + contingency ({declared_cont}) != max_cap ({max_cap})")
    if declared_cont < 0:
        raise BudgetValidationError("Contingency reserve cannot be negative.")

    cont_policy = spec.get("contingency_policy") or {}
    if cont_policy.get("auto_consume", False) is not False:
        raise BudgetValidationError("contingency_policy.auto_consume must be false.")
    allowed_classes = {str(x) for x in cont_policy.get("allowed_failure_classes", ())}
    valid_contingency_names = {c.value for c in ALLOWED_CONTINGENCY_FAILURE_CLASSES}
    unknown_allowed = sorted(allowed_classes - valid_contingency_names)
    if unknown_allowed:
        raise BudgetValidationError(f"Unrecognized or forbidden contingency failure classes allowed: {unknown_allowed}")
    for bad in ("MODEL_FAILURE", "TIMEOUT", "BUDGET_OVERRUN", "SELECTIVE_RERUN"):
        if bad in allowed_classes:
            raise BudgetValidationError(f"Forbidden contingency failure class allowed: {bad}")

    return {
        "valid": True,
        "n_entrants": n_entrants_decl,
        "stage_a_executions": exec_a,
        "stage_b_executions": exec_b,
        "stage_c_executions": exec_c,
        "stage_d_executions": exec_d,
        "scheduled_executions": computed_sched,
        "contingency_reserve": declared_cont,
        "max_total_executions": max_cap,
        "stage_a_datasets": len(sa_datasets),
        "stage_b_datasets": len(sb_datasets),
    }


@dataclass
class AttemptAuthorization:
    attempt_index: int
    is_contingency: bool
    remaining_total: int
    remaining_contingency: int


class CampaignBudgetEnforcer:
    """Deterministic hard-cap tracker ensuring total attempts never exceed 1,367."""

    def __init__(
        self,
        *,
        max_total_executions: int = MAX_CAMPAIGN_EXECUTIONS,
        scheduled_cap: int = 1350,
        contingency_reserve: int = 17,
    ) -> None:
        if scheduled_cap + contingency_reserve > max_total_executions:
            raise BudgetValidationError("scheduled_cap + contingency_reserve exceeds max_total_executions")
        self.max_total_executions = int(max_total_executions)
        self.scheduled_cap = int(scheduled_cap)
        self.contingency_reserve = int(contingency_reserve)
        self.scheduled_attempts = 0
        self.contingency_attempts = 0
        self.seen_primary_keys: set[tuple[str, str, str, int]] = set()
        self.audit_log: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    @property
    def total_attempts(self) -> int:
        return self.scheduled_attempts + self.contingency_attempts

    def authorize_attempt(
        self,
        *,
        stage: CampaignStage | str,
        entrant_id: str,
        dataset_id: str,
        seed: int,
        is_retry: bool = False,
        retry_reason: FailureClass | str | None = None,
    ) -> AttemptAuthorization:
        """Authorize a single execution attempt, enforcing hard total & contingency caps."""
        st = CampaignStage(stage)
        with self._lock:
            if self.total_attempts + 1 > self.max_total_executions:
                raise BudgetExceededError(
                    f"Campaign hard budget cap ({self.max_total_executions}) exhausted; attempt rejected."
                )

            key = (st.value, entrant_id, dataset_id, int(seed))
            if not is_retry:
                if key in self.seen_primary_keys:
                    raise BudgetValidationError(
                        f"Duplicate primary execution key {key} requires explicit contingency retry flag."
                    )
                if self.scheduled_attempts + 1 > self.scheduled_cap:
                    raise BudgetExceededError(
                        f"Scheduled execution cap ({self.scheduled_cap}) reached; cannot schedule extra primary runs."
                    )
                self.seen_primary_keys.add(key)
                self.scheduled_attempts += 1
            else:
                if key not in self.seen_primary_keys:
                    raise BudgetValidationError(
                        f"Cannot authorize contingency retry for unattempted primary key {key}."
                    )
                if retry_reason is None:
                    raise BudgetValidationError("Contingency retry requires explicit FailureClass reason.")
                fc = FailureClass(retry_reason)
                if fc not in ALLOWED_CONTINGENCY_FAILURE_CLASSES:
                    raise BudgetValidationError(
                        f"FailureClass {fc.value!r} is NOT eligible for contingency retry; "
                        f"allowed={sorted(c.value for c in ALLOWED_CONTINGENCY_FAILURE_CLASSES)}"
                    )
                if self.contingency_attempts + 1 > self.contingency_reserve:
                    raise BudgetExceededError(
                        f"Contingency reserve ({self.contingency_reserve}) exhausted; retry rejected."
                    )
                self.contingency_attempts += 1

            entry = {
                "attempt_index": self.total_attempts,
                "stage": st.value,
                "entrant_id": entrant_id,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "is_retry": bool(is_retry),
                "retry_reason": FailureClass(retry_reason).value if retry_reason else None,
            }
            self.audit_log.append(entry)
            return AttemptAuthorization(
                attempt_index=self.total_attempts,
                is_contingency=bool(is_retry),
                remaining_total=self.max_total_executions - self.total_attempts,
                remaining_contingency=self.contingency_reserve - self.contingency_attempts,
            )

    def restore_from_records(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Reconstruct durable attempt counts and primary keys from persisted ObservatoryStore runs."""
        with self._lock:
            self.scheduled_attempts = 0
            self.contingency_attempts = 0
            self.seen_primary_keys.clear()
            self.audit_log.clear()
            ordered = sorted(records, key=lambda r: (int(r.get("attempt_number", 1)), str(r.get("run_id", ""))))
            for rec in ordered:
                st = CampaignStage(str(rec["stage"]))
                key = (st.value, str(rec["entrant_id"]), str(rec["dataset_id"]), int(rec["seed"]))
                is_retry = bool(rec.get("is_contingency_retry")) or (key in self.seen_primary_keys)
                if is_retry:
                    self.contingency_attempts += 1
                else:
                    self.seen_primary_keys.add(key)
                    self.scheduled_attempts += 1
                self.audit_log.append(
                    {
                        "attempt_index": self.total_attempts,
                        "stage": st.value,
                        "entrant_id": key[1],
                        "dataset_id": key[2],
                        "seed": key[3],
                        "is_retry": is_retry,
                        "retry_reason": rec.get("error_class"),
                    }
                )
            return {
                "total_attempts": self.total_attempts,
                "scheduled_attempts": self.scheduled_attempts,
                "contingency_attempts": self.contingency_attempts,
                "seen_primary_keys": len(self.seen_primary_keys),
            }
